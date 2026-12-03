from datetime import UTC, datetime, timedelta
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID

import pytest
from pydantic import ValidationError

from human.config import SocialConfig
from human.memory.consistency import BlankFactConflict, InboundDisclosureTrigger
from human.memory.models import AudiencePolicy, SourceScene, VisibilityScope
from human.memory.privacy import SELF_AUDIENCE
from human.mind.chat import (
    ChatOutput,
    NewDetail,
    PromiseSnapshot,
    build_chat_prompt,
    chat_output_for,
    supports_m4,
)
from human.persona import load_character
from human.promises.dates import PromiseDateRules
from human.social import CHAT_ALLOWED_SIGNAL_KINDS, DIGEST_ALLOWED_SIGNAL_KINDS, SignalKind
from human.social.models import MoodState, RelationshipCard, RelationshipImprint, RelationshipStage
from human.social.prompt import render_social_context
from human.store import memory_guards

_NOW = datetime(2026, 12, 3, 9, tzinfo=UTC)
_PEER = UUID(int=1)
_OTHER = UUID(int=2)
_FIXED_PREFIX_SHA256 = "7411bf04c02cdf19eea20572b6e353f6adf8f646b8e7e76387c3805c32a36892"


def test_m5_chat_output_accepts_m4_commitments_and_bound_dissatisfaction() -> None:
    snapshot = PromiseSnapshot(
        due_promises=[],
        validation_basis=_NOW,
        date_rules=PromiseDateRules(),
        prompt_version="m5-chat",
    )
    source = UUID(int=3)
    output = chat_output_for(snapshot).model_validate(
        {
            "reply": "now",
            "inner_thought": "想知道你怎么回事",
            "messages": ["你刚说的那句话让我很难受", "明天问你面试结果"],
            "dissatisfaction_message_key": "m1",
            "promises": [{"message_key": "m2", "topic": "面试", "when_text": "明天"}],
            "relationship_signals": [{"source_id": source, "kind": "boundary_push"}],
            "romantic_tone": False,
            "romantic_intent": "decline",
        }
    )
    assert supports_m4(snapshot.prompt_version)
    assert output.relationship_signals[0].source_id == source
    assert output.promises[0].message_key == "m2"
    assert output.dissatisfaction_message_key == "m1"


@pytest.mark.parametrize(
    ("text", "key", "reply"),
    [
        ("你说这话让我很难受", "m2", "now"),
        ("难" * 41, "m1", "now"),
        ("你说这话让我很难受", "m1", "seen_no_reply"),
    ],
)
def test_dissatisfaction_requires_an_actual_short_reply(text: str, key: str, reply: str) -> None:
    with pytest.raises(ValidationError, match="表达不满须绑定"):
        ChatOutput.model_validate(
            {
                "reply": reply,
                "inner_thought": "我想告诉对方",
                "messages": [text],
                "dissatisfaction_message_key": key,
            }
        )


def test_m5_social_prompt_changes_user_context_and_keeps_fixed_prefix_across_days() -> None:
    voice = load_character("jiang-haiyi").voice
    reason = "室友突然收到手术通知"
    mood = MoodState(
        valence=-0.8,
        calmness=-0.6,
        energy=-0.7,
        updated_at=_NOW,
        audience=AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (_OTHER,)),
        reason=reason,
    )
    card = RelationshipCard(_PEER, stage=RelationshipStage.FRIEND)
    social_context = render_social_context(
        card,
        mood,
        now=_NOW,
        target_scene="private",
        target_members=frozenset({_PEER}),
        config=SocialConfig(),
        romantic_partner_id=_OTHER,
        exclusivity_retry=True,
    )
    m4 = build_chat_prompt(_NOW, "空闲", "小陈", [], read_watermark_seq=0, voice=voice, m4=True)
    for at in (_NOW, _NOW + timedelta(days=1)):
        system, user = build_chat_prompt(
            at,
            "空闲",
            "小陈",
            [],
            read_watermark_seq=0,
            voice=voice,
            m4=True,
            social_context=social_context,
            proactive=True,
        )
        assert system == m4[0]
        assert system["content"].startswith(voice.fixed_system_prefix + "\n\n")
        prefix_bytes = system["content"][: len(voice.fixed_system_prefix)].encode()
        assert sha256(prefix_bytes).hexdigest() == _FIXED_PREFIX_SHA256
        assert "有点低落" in user["content"] and reason not in user["content"]
        assert "别发暧昧的话" in user["content"] and "内疚" in user["content"]
        assert "dissatisfaction_message_key" in user["content"] and "cares" in user["content"]


def test_model_signal_vocabularies_exclude_offense_and_system_settlements() -> None:
    excluded = {
        SignalKind.MINOR_OFFENSE,
        SignalKind.SEVERE_ABUSE,
        SignalKind.NEGLECT,
        SignalKind.AFFECTION_DECAY,
        SignalKind.TRUST_RECOVERY,
    }
    assert CHAT_ALLOWED_SIGNAL_KINDS == DIGEST_ALLOWED_SIGNAL_KINDS == set(SignalKind) - excluded


def test_social_context_freezes_only_the_restricted_text_it_actually_renders() -> None:
    peer_policy = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (_PEER,))
    other_policy = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (_OTHER,))
    mood = MoodState(updated_at=_NOW, audience=peer_policy, reason="今天\n吵了一架")
    expiry = _NOW + timedelta(hours=1)
    imprints = (
        RelationshipImprint("只有甲知道的  感受", peer_policy, _NOW, expiry),
        RelationshipImprint("大家都知道的事", SELF_AUDIENCE, _NOW, expiry),
        RelationshipImprint("只有乙知道的感受", other_policy, _NOW, expiry),
    )

    restricted: list[tuple[str, AudiencePolicy]] = []
    rendered = render_social_context(
        RelationshipCard(_PEER),
        mood,
        now=_NOW,
        target_scene="private",
        target_members=frozenset({_PEER}),
        config=SocialConfig(),
        imprints=imprints,
        restricted=restricted,
    )

    assert restricted == [("今天 吵了一架", peer_policy), ("只有甲知道的 感受", peer_policy)]
    assert all(text in rendered for text, _ in restricted)
    assert "大家都知道的事" in rendered
    assert "只有乙知道的感受" not in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt_version", ["m4-chat", "m5-chat"])
async def test_legacy_source_snapshot_can_only_ground_a_new_fact_before_m5(
    prompt_version: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    room = UUID(int=3)
    trigger = InboundDisclosureTrigger(UUID(int=4), room, _PEER, "你小学最好的朋友叫什么？", _NOW)
    output = ChatOutput(
        reply="now",
        inner_thought="回忆小时候",
        messages=["叫林珂"],
        new_details=[
            NewDetail(
                message_key="m1",
                text="小学最好的朋友叫林珂",
                fact_slot="childhood_best_friend",
                fact_value="林珂",
            )
        ],
    )
    tx = SimpleNamespace(
        character_id=UUID(int=5),
        now=_NOW,
        config=SimpleNamespace(character_pack=load_character("jiang-haiyi")),
        conn=SimpleNamespace(
            execute=AsyncMock(return_value=SimpleNamespace(fetchall=AsyncMock(return_value=[])))
        ),
    )
    thought = SimpleNamespace(
        input_snapshot={
            "prompt_version": prompt_version,
            "restricted_sources": [],
            "restricted_sources_version": 1,
        }
    )
    monkeypatch.setattr(memory_guards.memory, "facts_at", AsyncMock(return_value=()))

    if prompt_version == "m4-chat":
        await memory_guards._validate_blank_facts(tx, thought, output, (trigger,))
    else:
        with pytest.raises(BlankFactConflict, match="缺少完整的来源快照"):
            await memory_guards._validate_blank_facts(tx, thought, output, (trigger,))
