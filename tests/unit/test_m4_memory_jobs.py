from datetime import UTC, datetime
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from human.core.clock import TZ
from human.llm.embedder import FakeEmbedder
from human.llm.service import LLM
from human.memory.models import (
    AudiencePolicy,
    ConsolidateOutput,
    EpisodeDraft,
    MemoryJob,
    SourceScene,
    VisibilityScope,
)
from human.memory.privacy import SELF_AUDIENCE
from human.runtime.memory_jobs import _ConsolidateReply, _DigestReply, run_memory_job
from human.social import DIGEST_ALLOWED_SIGNAL_KINDS, SignalKind
from human.store import memory_jobs
from human.store.chat import ChatTransaction


def test_digest_message_renders_utc_source_in_beijing_time() -> None:
    peer = uuid4()
    policy = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (peer,))
    message = memory_jobs._DigestMessage(
        1, uuid4(), "inbound", "我搬家了", datetime(2026, 12, 3, 2, 10, tzinfo=UTC), peer, policy
    )

    assert message.prompt()["sent_world_time"] == "2026-12-03T10:10:00+08:00"


@pytest.mark.asyncio
@pytest.mark.parametrize("scene", [SourceScene.PRIVATE, SourceScene.GROUP])
async def test_outbound_only_digest_facts_resolve_private_peer_only(
    scene: SourceScene, monkeypatch: pytest.MonkeyPatch
) -> None:
    peer = uuid4()
    members = (peer,) if scene == SourceScene.PRIVATE else (peer, uuid4())
    policy = AudiencePolicy(VisibilityScope.AUDIENCE, scene, members)
    now = datetime(2026, 12, 3, 10, 10, tzinfo=TZ)
    conn = SimpleNamespace(
        execute=AsyncMock(return_value=SimpleNamespace(fetchall=AsyncMock(return_value=[])))
    )
    tx = cast(ChatTransaction, SimpleNamespace(conn=conn, character_id=uuid4(), now=now))
    revise = AsyncMock()
    monkeypatch.setattr(memory_jobs, "revise_fact_timeline", revise)

    await memory_jobs._apply_digest_products(
        tx,
        uuid4(),
        "digest:test",
        {
            "messages": [
                {
                    "message_id": str(uuid4()),
                    "direction": "outbound",
                    "sender_person_id": None,
                    "text": "原来你搬去拱墅了",
                }
            ],
            "commitment_handles": {},
        },
        {
            "output": {
                "facts": [
                    {
                        "subject": "对方",
                        "fact_key": "residence",
                        "value": "拱墅",
                        "valid_from": now.isoformat(),
                    }
                ]
            },
            "vectors": None,
            "fingerprint": None,
        },
        policy,
    )

    revise.assert_awaited_once()
    [(fact, _)] = revise.await_args.args[1]
    if scene == SourceScene.PRIVATE:
        assert (fact.subject, fact.subject_person_id) == (str(peer), peer)
    else:
        assert (fact.subject, fact.subject_person_id) == ("对方", None)


@pytest.mark.asyncio
async def test_consolidate_filters_copied_episodes_before_embedding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 12, 3, 22, tzinfo=TZ)
    source = "晚饭后去了咖啡店"
    reflection = EpisodeDraft(text="晚饭后散步去喝杯咖啡挺放松", occurred_at=now)
    llm = Mock(spec=LLM)
    llm.has_fake_script.return_value = True
    llm.call.return_value = SimpleNamespace(
        output=ConsolidateOutput(
            episodes=(EpisodeDraft(text=f"{source}\n", occurred_at=now), reflection),
            self_notes=("有空可以多散步",),
        )
    )
    work = memory_jobs.MemoryWork(
        MemoryJob(uuid4(), "consolidate", "consolidate:test", now),
        {
            "wake_day": "2026-12-04",
            "buckets": [
                {
                    "audience": memory_jobs.audience_payload(SELF_AUDIENCE),
                    "episodes": [{"text": f" {source}", "occurred_at": now.isoformat()}],
                }
            ],
        },
        "固定角色前缀",
    )
    embedder = FakeEmbedder()
    expected_vectors = await embedder.embed_documents([reflection.text])
    embed = AsyncMock(wraps=embedder.embed_documents)
    monkeypatch.setattr(embedder, "embed_documents", embed)

    result = await run_memory_job(llm, embedder, work)

    [product] = result["products"]
    assert product["output"]["episodes"] == [reflection.model_dump(mode="json")]
    assert product["output"]["self_notes"] == ["有空可以多散步"]
    assert product["vectors"] == expected_vectors
    embed.assert_awaited_once_with([reflection.text])


def test_memory_job_reply_examples_validate_and_show_nested_schemas() -> None:
    digest_example = _DigestReply.model_config["json_schema_extra"]["example"]  # type: ignore[index]
    consolidate_example = _ConsolidateReply.model_config["json_schema_extra"]["example"]  # type: ignore[index]
    digest = _DigestReply.model_validate(digest_example)
    consolidated = _ConsolidateReply.model_validate(consolidate_example)

    assert digest.episodes and digest.facts and digest.terms and digest.person_mentions
    assert digest.commitments and digest.commitment_updates
    assert consolidated.episodes and consolidated.impressions


@pytest.mark.asyncio
async def test_digest_model_receives_the_admitted_relationship_signal_vocabulary() -> None:
    now = datetime(2026, 12, 3, 10, 10, tzinfo=TZ)
    llm = Mock(spec=LLM)
    llm.has_fake_script.return_value = True
    llm.call.return_value = SimpleNamespace(output=_DigestReply(relationship_signals=()))
    work = memory_jobs.MemoryWork(
        MemoryJob(uuid4(), "digest", "digest:test", now, conversation_id=uuid4()),
        {
            "audience": memory_jobs.audience_payload(SELF_AUDIENCE),
            "messages": [],
            "commitment_handles": {},
        },
        "固定角色前缀",
    )

    await run_memory_job(llm, None, work)

    llm.call.assert_awaited_once()
    request = llm.call.await_args.kwargs
    assert request["route"] == request["purpose"] == "digest"
    text = request["messages"][0]["content"]
    assert all(f"{kind.value}（" in text for kind in DIGEST_ALLOWED_SIGNAL_KINDS)
    assert all(kind.value not in text for kind in set(SignalKind) - DIGEST_ALLOWED_SIGNAL_KINDS)
    assert "busy_until" in text and "busy_mode" in text
    digest_example = request["output"].model_config["json_schema_extra"]["example"]
    [signal] = request["output"].model_validate(digest_example).relationship_signals
    assert signal.kind == SignalKind.BUSY_NOTICE and signal.busy_until is not None
