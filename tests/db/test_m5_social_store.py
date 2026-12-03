from dataclasses import dataclass
from datetime import datetime, timedelta
from importlib.resources import files
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from human.channels.base import Receipt
from human.config import Config
from human.core.clock import RealClock
from human.core.rng import Rng
from human.memory.models import RelationshipSignalDraft
from human.memory.privacy import SELF_AUDIENCE
from human.mind.chat import ChatOutput, MessageDraft, PromiseSnapshot
from human.runtime.social_jobs import screen_offense, take_offense_job
from human.social import ProactiveCandidate, ProactiveSource, RelationshipStage, SignalKind
from human.social.offense import OffenseCategory, resolve_offense_verdict
from human.store import social, world
from human.store.chat import (
    ChatStore,
    ChatTransaction,
    Inbound,
    complete_thought,
    load_thought,
    room_audience,
    save_inbound,
)
from human.store.chat_outbox import begin_send, confirm_sent, process_thought_done
from human.store.db import connect
from human.store.memory_jobs import _apply_digest_products
from human.store.migrate import migrate, migration_status
from human.world.director import WorldEvent, WorldRelationshipSignal

pytestmark = pytest.mark.asyncio


@dataclass(frozen=True, slots=True)
class _PeerMessage:
    room_id: UUID
    person_id: UUID
    message_id: UUID


async def _store(config: Config) -> ChatStore:
    async with connect(config) as conn:
        [(character_id,)] = await (
            await conn.execute("SELECT id FROM public.characters")
        ).fetchall()
        await conn.execute(
            "UPDATE public.character_state SET mode = 'normal' WHERE character_id = %s",
            (character_id,),
        )
    return ChatStore(config, character_id)


async def _inbound(
    tx: ChatTransaction, peer: str, text: str, *, sent_at: datetime | None = None
) -> _PeerMessage:
    assert await save_inbound(
        tx,
        Inbound(
            peer_name=peer, content=text, channel_conversation_key=peer, sent_world_time=sent_at
        ),
        Rng(5).stream("read"),
    )
    row = await (
        await tx.conn.execute(
            """
            SELECT c.conversation_id, m.sender_person_id, m.message_id
            FROM public.conversations c JOIN public.messages m USING (character_id, conversation_id)
            WHERE c.character_id = %s AND c.channel_conversation_key = %s AND m.direction = 'inbound'
            ORDER BY m.ingest_seq DESC LIMIT 1
            """,
            (tx.character_id, peer),
        )
    ).fetchone()
    assert row is not None
    return _PeerMessage(*row)


async def _complete_reply(
    tx: ChatTransaction,
    incoming: _PeerMessage,
    output: ChatOutput,
    *,
    impulse_id: UUID | None = None,
) -> UUID:
    room = await tx.room(incoming.room_id)
    thought_id = uuid4()
    snapshot = PromiseSnapshot(
        due_promises=[],
        validation_basis=tx.now,
        date_rules=tx.config.runtime.promise_dates,
        prompt_version="m5-chat",
    ).model_dump(mode="json")
    snapshot.update(
        message_ids=[str(incoming.message_id)],
        trigger_inbound_message_ids=[str(incoming.message_id)] if impulse_id is None else [],
        required_visibility_scope="audience",
        required_source_scene="private",
        required_audience_ids=[str(incoming.person_id)],
    )
    await tx.conn.execute(
        """
        INSERT INTO public.thoughts (
            thought_id, character_id, conversation_id, trigger_kind, trigger_ref, based_on_version,
            read_watermark_seq, read_world_time, trace_id, status, proactive_impulse_id
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'social-test', 'running', %s)
        """,
        (
            thought_id,
            tx.character_id,
            room.id,
            "read" if impulse_id is None else "proactive",
            str(impulse_id or thought_id),
            room.version,
            room.read_watermark,
            tx.now,
            impulse_id,
        ),
    )
    await complete_thought(
        tx,
        await load_thought(tx, thought_id),
        {"output": output.model_dump(mode="json"), "call_ids": [], "model": "fake"},
        snapshot,
    )
    row = await (
        await tx.conn.execute(
            """
            SELECT mailbox_id FROM public.mailbox
            WHERE character_id = %s AND kind = 'thought_done' AND ref = %s
            """,
            (tx.character_id, str(thought_id)),
        )
    ).fetchone()
    assert row is not None
    await process_thought_done(tx, await tx.mail(row[0]), Rng(5))
    return thought_id


async def test_upgrade_0007_backfills_all_people_and_preserves_stages(
    empty_database: Config,
    tmp_path: Path,
) -> None:
    source = files("human").joinpath("store", "migrations")
    for resource in source.iterdir():
        if resource.name.endswith(".sql") and resource.name < "0008":
            (tmp_path / resource.name).write_bytes(resource.read_bytes())
    now = empty_database.character_pack.origin_at
    character_id = uuid4()
    async with connect(empty_database) as conn:
        assert await migrate(conn, directory=tmp_path) == tuple(range(1, 8))
        await conn.execute(
            "INSERT INTO public.characters (id, slug, display_name) VALUES (%s, 'm5', '测试')",
            (character_id,),
        )
        await conn.execute(
            """
            INSERT INTO public.character_state (character_id, life_progress_at, world_progress_at)
            VALUES (%s, %s, %s)
            """,
            (character_id, now, now),
        )
        await conn.execute(
            """
            INSERT INTO public.people (
                person_id, character_id, display_name, origin, entity_kind, relationship_tier, npc_key
            ) VALUES
                (gen_random_uuid(), %s, '旧好友', 'chat', 'user', 'friend', NULL),
                (gen_random_uuid(), %s, '已转正', 'mentioned', 'npc', 'close_friend', NULL),
                (gen_random_uuid(), %s, '未晋级', 'mentioned', 'npc', 'stranger', NULL),
                (gen_random_uuid(), %s, '琪琪', 'seed', 'npc', 'stranger', 'qiqi'),
                (gen_random_uuid(), %s, '妈妈', 'seed', 'npc', 'stranger', 'mom'),
                (gen_random_uuid(), %s, '周屹', 'seed', 'npc', 'stranger', 'zhou_yi')
            """,
            (character_id,) * 6,
        )
        assert await migrate(conn) == (8,)
        assert await migration_status(conn) == (8, 8)
        rows = await (
            await conn.execute(
                """
                SELECT display_name, relationship_tier, stage, familiarity, affection, trust,
                       trust_ceiling, eligible_for_romance
                FROM public.people JOIN public.relationships USING (character_id, person_id)
                WHERE character_id = %s
                """,
                (character_id,),
            )
        ).fetchall()
        assert {row[0]: row[1:] for row in rows} == {
            "旧好友": ("friend", "friend", 45, 32, 38, 100, True),
            "已转正": ("close_friend", "close_friend", 70, 60, 62, 100, True),
            "未晋级": ("stranger", "stranger", 0, 0, 15, 100, True),
            "琪琪": ("close_friend", "close_friend", 75, 68, 72, 100, True),
            "妈妈": ("close_friend", "close_friend", 85, 75, 80, 100, False),
            "周屹": ("stranger", "cold", 65, -25, 20, 45, True),
        }
        assert await (
            await conn.execute(
                """
                SELECT valence, calmness, energy, visibility_scope, source_scene
                FROM public.character_mood_states WHERE character_id = %s
                """,
                (character_id,),
            )
        ).fetchall() == [(0, 0, 0, "self", "self")]
        assert await migrate(conn) == ()


async def test_digest_and_chat_share_evidence_and_cannot_override_banter(
    sandbox_database: Config,
) -> None:
    store = await _store(sandbox_database)
    now = sandbox_database.character_pack.origin_at + timedelta(days=1)
    clock = RealClock(time_source=lambda: now)
    async with store.transaction(clock, "跨入口计分") as tx:
        first = await _inbound(tx, "甲", "你是猪吗")
        foreign = await _inbound(tx, "乙", "另外一间房的消息")
        await tx.conn.execute(
            """
            UPDATE public.relationships SET stage = 'friend', familiarity = 45, affection = 32,
                trust = 38 WHERE character_id = %s AND person_id = %s
            """,
            (tx.character_id, first.person_id),
        )
        drafts = [
            RelationshipSignalDraft(source_id=first.message_id, kind=SignalKind.SEVERE_ABUSE),
            RelationshipSignalDraft(source_id=first.message_id, kind=SignalKind.HUMOR_CLICK),
            RelationshipSignalDraft(source_id=foreign.message_id, kind=SignalKind.BETRAYAL),
        ]
        policy = room_audience("private", frozenset({first.person_id}))
        await _apply_digest_products(
            tx,
            first.room_id,
            "social-test",
            {
                "messages": [
                    {
                        "message_id": str(first.message_id),
                        "direction": "inbound",
                        "sender_person_id": str(first.person_id),
                    }
                ],
                "commitment_handles": {},
            },
            {
                "output": {
                    "relationship_signals": [draft.model_dump(mode="json") for draft in drafts]
                },
                "vectors": [],
                "fingerprint": None,
            },
            policy,
        )
        await _complete_reply(
            tx,
            first,
            ChatOutput(
                reply="seen_no_reply",
                inner_thought="她是在开玩笑",
                relationship_signals=[
                    RelationshipSignalDraft(
                        source_id=first.message_id, kind=SignalKind.MINOR_OFFENSE
                    ),
                    drafts[1],
                    drafts[2],
                ],
            ),
        )
        job = await take_offense_job(tx)
        assert job is not None and job.conversation_id == first.room_id
        verdict = resolve_offense_verdict(screen_offense(job, tx.config.runtime.social))
        assert verdict.category == OffenseCategory.BANTER
        await social.apply_offense_verdict(tx, job.id, verdict)
        await social.apply_offense_verdict(tx, job.id, verdict)

        ledger = await tx.conn.execute(
            """
            SELECT person_id, signal_kind, source_id, delta_affection, delta_trust, stage_after
            FROM public.memory_relationship_signals WHERE character_id = %s
                AND source_id = ANY(%s)
            """,
            (tx.character_id, [first.message_id, foreign.message_id]),
        )
        assert await ledger.fetchall() == [
            (first.person_id, "humor_click", first.message_id, 3, 1, "friend")
        ]
        row = await (
            await tx.conn.execute(
                """
                SELECT category, person_id FROM public.message_offense_verdicts
                WHERE character_id = %s AND message_id = %s
                """,
                (tx.character_id, first.message_id),
            )
        ).fetchone()
        assert row == ("banter", first.person_id)
        trace = await social.explain_relationship(tx, first.person_id)
        assert len(trace) == 1 and str(first.message_id) in trace[0] and "好感 +3.00" in trace[0]
    await clock.close()


async def test_digest_only_blocks_on_harm_sent_after_warning(sandbox_database: Config) -> None:
    store = await _store(sandbox_database)
    applied_at = sandbox_database.character_pack.origin_at + timedelta(days=1)
    warned_at = applied_at - timedelta(minutes=2)
    old_sent_at = warned_at - timedelta(minutes=1)
    new_sent_at = warned_at + timedelta(minutes=1)
    clock = RealClock(time_source=lambda: applied_at)
    async with store.transaction(clock, "结算预警前和预警后的 Digest 信号") as tx:
        # Simulate a channel delivering the backlog after the warning receipt was recorded.
        old = await _inbound(tx, "甲", "不用经过你同意", sent_at=old_sent_at)
        await tx.conn.execute(
            """
            UPDATE public.relationships
            SET stage = 'disgusted', familiarity = 45, affection = -65, trust = 38
            WHERE character_id = %s AND person_id = %s
            """,
            (tx.character_id, old.person_id),
        )
        await social.record_outbound(tx, old.person_id, warned_at, warns_dissatisfaction=True)
        new = await _inbound(tx, "甲", "下次我还是会这么做", sent_at=new_sent_at)
        policy = room_audience("private", frozenset({old.person_id}))
        for source, sent_at, expected_stage in (
            (old, old_sent_at, "disgusted"),
            (new, new_sent_at, "blocked"),
        ):
            await _apply_digest_products(
                tx,
                source.room_id,
                f"digest:{source.message_id}",
                {
                    "messages": [
                        {
                            "message_id": str(source.message_id),
                            "direction": "inbound",
                            "sender_person_id": str(source.person_id),
                        }
                    ],
                    "commitment_handles": {},
                },
                {
                    "output": {
                        "relationship_signals": [
                            {"source_id": str(source.message_id), "kind": "boundary_push"}
                        ]
                    },
                    "vectors": [],
                    "fingerprint": None,
                },
                policy,
            )
            result = await (
                await tx.conn.execute(
                    """
                    SELECT r.stage, r.dissatisfaction_warned_at, r.blocked_at,
                           s.observed_world_time, s.applied_world_time, s.delta_affection
                    FROM public.relationships r
                    JOIN public.memory_relationship_signals s USING (character_id, person_id)
                    WHERE r.character_id = %s AND s.source_id = %s
                    """,
                    (tx.character_id, source.message_id),
                )
            ).fetchone()
            assert result is not None
            assert result[:5] == (
                expected_stage,
                warned_at,
                applied_at if expected_stage == "blocked" else None,
                sent_at,
                applied_at,
            )
            assert result[5] < 0
    await clock.close()


async def _ready_romance(tx: ChatTransaction, person_id: UUID) -> None:
    await tx.conn.execute(
        """
        UPDATE public.relationships SET stage = 'close_friend', familiarity = 80, affection = 76,
            trust = 75, high_affection_since = %s
        WHERE character_id = %s AND person_id = %s
        """,
        (tx.now - timedelta(days=8), tx.character_id, person_id),
    )


async def test_exclusive_slot_serializes_two_users_and_npc_world_events(
    sandbox_database: Config,
) -> None:
    store = await _store(sandbox_database)
    now = sandbox_database.character_pack.origin_at + timedelta(days=10)
    clock = RealClock(time_source=lambda: now)
    async with store.transaction(clock, "准备感情关系") as tx:
        a = await _inbound(tx, "甲", "我喜欢你")
        b = await _inbound(tx, "乙", "我喜欢你")
        npc = await (
            await tx.conn.execute(
                "SELECT person_id FROM public.people WHERE character_id = %s AND npc_key = 'qiqi'",
                (tx.character_id,),
            )
        ).fetchone()
        assert npc is not None
        npc_id = npc[0]
        for person in (a.person_id, b.person_id, npc_id):
            await _ready_romance(tx, person)

    async def advance(peer: _PeerMessage) -> None:
        async with store.transaction(clock, "并行争用专一位置") as tx:
            assert await social.apply_message_signal(
                tx,
                peer.room_id,
                peer.message_id,
                SignalKind.MUTUAL_SPARK,
                {peer.message_id},
                romantic_intent="accept_ambiguous",
            )

    first = clock.spawn(advance(a), name="甲争用专一位置")
    second = clock.spawn(advance(b), name="乙争用专一位置")
    await first.join()
    await second.join()

    async with store.transaction(clock, "世界事件占位和释放") as tx:
        rows = await (
            await tx.conn.execute(
                """
                SELECT person_id FROM public.relationships WHERE character_id = %s
                  AND stage IN ('romantic_ambiguous', 'dating')
                """,
                (tx.character_id,),
            )
        ).fetchall()
        assert len(rows) == 1
        winner, other = (a, b) if rows == [(a.person_id,)] else (b, a)
        assert rows == [(winner.person_id,)]
        assert (
            "romantic_slot_occupied" in (await social.explain_relationship(tx, other.person_id))[-1]
        )
        winner_name = "甲" if winner == a else "乙"
        other_name = "甲" if other == a else "乙"
        winner_breakup = await _inbound(tx, winner_name, "我们分开吧")
        assert await social.apply_message_signal(
            tx,
            winner_breakup.room_id,
            winner_breakup.message_id,
            SignalKind.BREAKUP,
            {winner_breakup.message_id},
        )
        assert await social.romantic_partner(tx.conn, tx.character_id) is None

        event = WorldEvent(
            effect_key="db:npc:mutual",
            at=now,
            source="calendar",
            summary="确认了彼此的心意。",
            npc_key="qiqi",
            relationship_signal=WorldRelationshipSignal(
                kind=SignalKind.MUTUAL_SPARK,
                romantic_intent="accept_ambiguous",
            ),
        )
        await world.record_world_events(tx.conn, tx.character_id, (event, event), publish=True)
        assert await social.romantic_partner(tx.conn, tx.character_id) == npc_id
        trace = await social.explain_relationship(tx, npc_id)
        assert sum("mutual_spark" in line for line in trace) == 1

        blocked_advance = await _inbound(tx, other_name, "我想试试看")
        assert await social.apply_message_signal(
            tx,
            blocked_advance.room_id,
            blocked_advance.message_id,
            SignalKind.MUTUAL_SPARK,
            {blocked_advance.message_id},
            romantic_intent="accept_ambiguous",
        )
        assert await social.romantic_partner(tx.conn, tx.character_id) == npc_id
        assert (
            "romantic_slot_occupied" in (await social.explain_relationship(tx, other.person_id))[-1]
        )
        breakup = event.model_copy(
            update={
                "effect_key": "db:npc:breakup",
                "relationship_signal": WorldRelationshipSignal(kind=SignalKind.BREAKUP),
            }
        )
        await world.record_world_events(tx.conn, tx.character_id, (breakup,), publish=True)
        assert await social.romantic_partner(tx.conn, tx.character_id) is None
        npc_card = await social.current_relationship(tx, npc_id)
        assert npc_card is not None and npc_card.stage == RelationshipStage.COLD
        next_message = await _inbound(tx, other_name, "我们认真试试吧")
        assert await social.apply_message_signal(
            tx,
            next_message.room_id,
            next_message.message_id,
            SignalKind.MUTUAL_SPARK,
            {next_message.message_id},
            romantic_intent="accept_ambiguous",
        )
        assert await social.romantic_partner(tx.conn, tx.character_id) == other.person_id
    await clock.close()


async def test_proactive_first_send_atomically_claims_global_quota(
    sandbox_database: Config,
) -> None:
    runtime = sandbox_database.runtime
    policy = runtime.social.proactive.model_copy(update={"global_daily_limit": 1})
    config = sandbox_database.model_copy(
        update={
            "runtime": runtime.model_copy(
                update={
                    "social": runtime.social.model_copy(update={"proactive": policy}),
                }
            )
        }
    )
    store = await _store(config)
    async with connect(config) as conn:
        row = await (
            await conn.execute(
                """
                SELECT GREATEST(start_at, valid_from) FROM public.schedule_blocks
                WHERE character_id = %s AND NOT provisional AND superseded_at IS NULL
                  AND GREATEST(start_at, valid_from) < end_at
                  AND data->>'phone_availability' IN ('normal', 'free')
                ORDER BY start_at DESC LIMIT 1
                """,
                (store.character_id,),
            )
        ).fetchone()
        assert row is not None
        now = row[0]
    clock = RealClock(time_source=lambda: now)
    outbox: list[tuple[UUID, UUID]] = []
    async with store.transaction(clock, "准备并发首发") as tx:
        for name in ("甲", "乙"):
            source = await _inbound(tx, name, "早上好")
            await _ready_romance(tx, source.person_id)
            impulse_id = await social.queue_impulse(
                tx,
                source.room_id,
                source.person_id,
                ProactiveCandidate(
                    source.person_id, ProactiveSource.MISS_PEER, name, "问候", SELF_AUDIENCE
                ),
            )
            assert impulse_id is not None
            await _complete_reply(
                tx,
                source,
                ChatOutput(
                    reply="now",
                    inner_thought="问候",
                    messages=[MessageDraft(key="m1", text="嗨，最近怎么样")],
                ),
                impulse_id=impulse_id,
            )
            row = await (
                await tx.conn.execute(
                    "SELECT outbox_id FROM public.outbox WHERE proactive_impulse_id = %s",
                    (impulse_id,),
                )
            ).fetchone()
            assert row is not None
            outbox.append((row[0], source.person_id))

    async def compete(entry_id: UUID) -> bool:
        async with store.transaction(clock, "并发首发占额") as tx:
            return await begin_send(tx, entry_id) is not None

    first = clock.spawn(compete(outbox[0][0]), name="甲首发")
    second = clock.spawn(compete(outbox[1][0]), name="乙首发")
    outcomes = await first.join(), await second.join()
    assert sum(outcomes) == 1
    winner_id, winner_person = outbox[outcomes.index(True)]
    _, expired_person = outbox[outcomes.index(False)]
    async with store.transaction(clock, "确认首发并核对占额") as tx:
        assert await social.proactive_counts(tx, winner_person) == (1, 1)
        assert await social.proactive_counts(tx, expired_person) == (0, 1)
        receipt = Receipt("quota-test-confirmed", now)
        assert await confirm_sent(tx, winner_id, receipt) is not None
        assert await confirm_sent(tx, winner_id, receipt) is not None
        rows = await (
            await tx.conn.execute(
                """
                SELECT r.person_id, i.status, r.proactive_today_count, r.consecutive_unanswered
                FROM public.proactive_impulses i JOIN public.relationships r
                    USING (character_id, person_id)
                WHERE i.character_id = %s
                """,
                (tx.character_id,),
            )
        ).fetchall()
        assert {
            person_id: (status, count, unanswered) for person_id, status, count, unanswered in rows
        } == {
            winner_person: ("sent", 1, 1),
            expired_person: ("expired", 0, 0),
        }
    await clock.close()
