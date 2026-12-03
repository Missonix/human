from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timedelta
from functools import partial
from hashlib import sha256
from importlib.resources import files
from json import dumps
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from conftest import DatabaseFactory
from conftest import TestDatabase as ProvisionedDatabase
from psycopg import AsyncConnection
from psycopg.errors import ObjectNotInPrerequisiteState
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb
from rjieba import Jieba
from typer.testing import CliRunner, Result

import human.cli.main as cli
from human.config import Config, load_config
from human.core.clock import TZ, RealClock
from human.core.errors import ConfigError
from human.llm.embedder import FakeEmbedder, RecordedEmbedder
from human.memory.models import (
    AudiencePolicy,
    BitemporalFact,
    Episode,
    SourceScene,
    VisibilityScope,
)
from human.memory.privacy import PUBLIC_AUDIENCE, SELF_AUDIENCE, UNKNOWN_AUDIENCE
from human.memory.retrieval import MEMORY_CONTEXT_MAX_UTF8_BYTES
from human.memory.tokenizer import ChineseTokenizer
from human.store import memory
from human.store.chat import ChatStore, ChatTransaction
from human.store.db import connect
from human.store.memory_jobs import _apply_consolidation, audience_payload, record_episode_source
from human.store.migrate import migrate, migration_status

pytestmark = pytest.mark.asyncio


def _invoke(*args: str) -> Result:
    with ThreadPoolExecutor(max_workers=1) as worker:
        return worker.submit(CliRunner().invoke, cli.app, list(args)).result()


@pytest.fixture(autouse=True)
def _test_cli_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "load_config", partial(load_config, read_dotenv=False, for_test=True))


async def _legacy_character(config: Config, directory: Path, version: int) -> UUID:
    directory.mkdir()
    for resource in files("human").joinpath("store", "migrations").iterdir():
        if resource.name.endswith(".sql") and int(resource.name[:4]) <= version:
            (directory / resource.name).write_bytes(resource.read_bytes())
    character = uuid4()
    async with connect(config) as conn:
        assert await migrate(conn, directory=directory) == tuple(range(1, version + 1))
        await conn.execute(
            """INSERT INTO public.instance_identity (environment, clock_mode, created_by_version)
               VALUES ('sandbox', 'sim', 'm4-upgrade-test')"""
        )
        await conn.execute(
            "INSERT INTO public.characters (id, slug, display_name) VALUES (%s, %s, %s)",
            (character, config.character, config.character_pack.voice.display_name),
        )
        await conn.execute(
            "INSERT INTO public.character_state (character_id, life_progress_at) VALUES (%s, %s)",
            (character, config.character_pack.origin_at),
        )
    return character


async def _legacy_private_history(config: Config, character: UUID) -> tuple[UUID, UUID]:
    conversation = uuid4()
    peer = uuid4()
    now = config.character_pack.origin_at
    async with connect(config) as conn, conn.transaction():
        await conn.execute(
            """UPDATE public.character_state SET world_progress_at = life_progress_at,
                world_data_version = %s WHERE character_id = %s""",
            (config.character_pack.data_version, character),
        )
        async with conn.cursor() as cursor:
            await cursor.executemany(
                "INSERT INTO public.world_npcs (character_id, npc_key, data) VALUES (%s, %s, %s)",
                [
                    (character, npc.key, Jsonb(npc.model_dump(mode="json")))
                    for npc in config.character_pack.npcs
                ],
            )
        await conn.execute(
            "INSERT INTO public.people (person_id, character_id, display_name) VALUES (%s, %s, '甲')",
            (peer, character),
        )
        await conn.execute(
            """
            INSERT INTO public.conversations (
                character_id, conversation_id, channel, self_account, channel_conversation_key,
                kind, peer_person_id
            ) VALUES (%s, %s, 'cli_sim', 'self', 'private:legacy', 'private', %s)
            """,
            (character, conversation, peer),
        )
        await conn.execute(
            """
            INSERT INTO public.messages (
                character_id, conversation_id, message_id, direction, channel_seq, content,
                sent_world_time, received_world_time
            ) VALUES (%s, %s, gen_random_uuid(), 'inbound', 1, '私聊原文', %s, %s)
            """,
            (character, conversation, now, now),
        )
        thought, decision, batch = uuid4(), uuid4(), uuid4()
        await conn.execute(
            """
            INSERT INTO public.thoughts (
                character_id, conversation_id, thought_id, trigger_kind, trigger_ref,
                based_on_version, read_watermark_seq, read_world_time, trace_id, status, result
            ) VALUES (%s, %s, %s, 'read', 'legacy', 1, 1, %s, 'legacy', 'done', '{}')
            """,
            (character, conversation, thought, now),
        )
        await conn.execute(
            """
            INSERT INTO public.decision_records (
                decision_id, character_id, trace_id, world_time, trigger_kind, conversation_id,
                input_snapshot, decision, persona_version, prompt_version, params_version
            ) VALUES (%s, %s, 'legacy', %s, 'read', %s, '{}', '{}', 'legacy', 'm3b', 'legacy')
            """,
            (decision, character, now, conversation),
        )
        await conn.execute(
            """
            INSERT INTO public.batches (
                batch_id, character_id, conversation_id, thought_id, based_on_version, status
            ) VALUES (%s, %s, %s, %s, 1, 'planned')
            """,
            (batch, character, conversation, thought),
        )
        for offset, (promise_status, outbox_status) in enumerate(
            (("asking", "planned"), ("awaiting", "unverified"), ("fulfilled", "sent")), 1
        ):
            asking, promise = uuid4(), uuid4()
            await conn.execute(
                """
                INSERT INTO public.promises (
                    promise_id, character_id, conversation_id, person_id, topic, topic_key, when_text,
                    due_world_time, status, run_seq, asking_outbox_id,
                    dedupe_key
                ) VALUES (%s, %s, %s, %s, '复诊', '复诊', '明天', %s, %s, %s, %s, %s)
                """,
                (
                    promise,
                    character,
                    conversation,
                    peer,
                    now,
                    "awaiting" if promise_status == "fulfilled" else promise_status,
                    offset + 10,
                    asking,
                    f"legacy:{offset}",
                ),
            )
            await conn.execute(
                """
                INSERT INTO public.outbox (
                    outbox_id, character_id, batch_id, conversation_id, seq_in_batch,
                    source_message_key, channel, content, typing_seconds, status, planned_world_time,
                    send_started_world_time, sent_world_time, channel_receipt, decision_id,
                    fulfills_promise_id
                ) VALUES (%s, %s, %s, %s, %s, 'legacy', 'cli_sim', '复诊顺利吗？', 0, %s, %s,
                          %s, %s, %s, %s, %s)
                """,
                (
                    asking,
                    character,
                    batch,
                    conversation,
                    offset,
                    outbox_status,
                    now,
                    None if outbox_status == "planned" else now,
                    now if outbox_status == "sent" else None,
                    "legacy:delivered" if outbox_status == "sent" else None,
                    decision,
                    promise,
                ),
            )
            if promise_status == "fulfilled":
                await conn.execute(
                    """UPDATE public.promises SET status = 'fulfilled', fulfilled_by_outbox_id = %s
                       WHERE promise_id = %s""",
                    (asking, promise),
                )
        await conn.execute(
            """
            INSERT INTO public.messages (
                character_id, conversation_id, message_id, direction, outbox_id, content,
                sent_world_time, received_world_time
            )
            SELECT character_id, conversation_id, gen_random_uuid(), 'outbound', outbox_id,
                   content, sent_world_time, sent_world_time
            FROM public.outbox WHERE status = 'sent'
            """
        )
        await conn.execute(
            """
            WITH plan AS (
                INSERT INTO public.reservations
                    (reservation_id, character_id, batch_id, outbox_id, kind, payload, status)
                SELECT gen_random_uuid(), character_id, batch_id, outbox_id, 'plan', '{}', 'committed'
                FROM public.outbox WHERE status = 'sent'
                RETURNING character_id, reservation_id
            ), calendar AS (
                INSERT INTO public.world_days (character_id, wake_date)
                SELECT character_id, %s FROM plan
                RETURNING character_id, wake_date
            ), intention AS (
                INSERT INTO public.planned_intentions
                    (character_id, source_reservation_id, intention_key, target_date,
                     confirmed_at, status, data)
                SELECT p.character_id, p.reservation_id, 'legacy-plan', d.wake_date,
                       %s, 'scheduled', '{}'
                FROM plan p JOIN calendar d USING (character_id)
                RETURNING character_id, target_date
            )
            INSERT INTO public.schedule_blocks
                (block_id, character_id, block_key, wake_date, start_at, end_at, valid_from, data)
            SELECT gen_random_uuid(), character_id, 'intention:legacy-plan', target_date,
                   %s::timestamptz, %s::timestamptz + interval '1 hour', %s,
                   '{"kind":"intention", "intention_key":"legacy-plan"}'
            FROM intention
            """,
            (now.date(), now, now, now, now),
        )
    return conversation, peer


async def _assert_seed_values(conn: AsyncConnection[TupleRow], config: Config) -> None:
    pack = config.character_pack
    npcs = await (
        await conn.execute(
            """
            SELECT p.npc_key, a.display_name, a.visibility_scope, a.source_scene, a.audience_person_ids
            FROM public.people p JOIN public.person_scoped_profiles a USING (character_id, person_id)
            WHERE p.origin = 'seed' AND p.entity_kind = 'npc'
            """
        )
    ).fetchall()
    assert sorted(npcs) == sorted(
        (npc.key, npc.display_name, "self", "self", None) for npc in pack.npcs
    )
    terms = await (
        await conn.execute(
            """
            SELECT term, term_kind, meaning, scope_key, visibility_scope, source_scene,
                   status, audience_person_ids
            FROM public.learned_terms WHERE origin = 'seed'
            """
        )
    ).fetchall()
    assert sorted(terms) == sorted(
        (term, kind, meaning, "public:public:", "public", "public", "adopted", None)
        for term, kind, meaning in (
            *((term, "word", None) for term in pack.slang.common_words),
            *((term, "word", meaning) for term, meaning in pack.slang.regional_words.items()),
            *((term, "emoji", meaning) for term, meaning in pack.slang.emoji.items()),
        )
    )
    assert not any(term[0] == pack.slang.usage for term in terms)


async def _assert_preserves_runtime_state(db: ProvisionedDatabase) -> None:
    async with connect(db.config) as conn:
        await _assert_seed_values(conn, db.config)
        term = await (
            await conn.execute(
                """
                UPDATE public.learned_terms SET use_count = 6, example_text = '运行态'
                WHERE term = '嫑' RETURNING term_id, meaning
                """
            )
        ).fetchone()
        assert term is not None and term[1] == "不要"
        npc = await (
            await conn.execute(
                """
                UPDATE public.person_scoped_profiles s SET profile_summary = '运行态'
                FROM public.people p
                WHERE p.character_id = s.character_id AND p.person_id = s.person_id
                    AND p.npc_key = 'qiqi'
                RETURNING s.person_id
                """
            )
        ).fetchone()
        assert npc is not None
    for _ in range(2):
        result = _invoke("memory", "init", "--config", str(db.path))
        assert result.exit_code == 0, result.output
    async with connect(db.config) as conn:
        await _assert_seed_values(conn, db.config)
        assert await (
            await conn.execute(
                "SELECT term_id, use_count, example_text FROM public.learned_terms WHERE term = '嫑'"
            )
        ).fetchall() == [(term[0], 6, "运行态")]
        assert await (
            await conn.execute(
                """
                SELECT person_id, profile_summary FROM public.person_scoped_profiles
                WHERE person_id = %s
                """,
                npc,
            )
        ).fetchall() == [(npc[0], "运行态")]
        assert await (
            await conn.execute("SELECT world_data_version FROM public.character_state")
        ).fetchone() == (db.config.character_pack.data_version,)


async def test_new_database_seeds_npcs_and_slang_idempotently(
    database_factory: DatabaseFactory,
) -> None:
    db = await database_factory()
    async with connect(db.config) as conn:
        assert await migration_status(conn) == (8, 8)
    await _assert_preserves_runtime_state(db)


async def test_upgrade_0006_backfills_audiences_and_legacy_promise_rounds(
    database_factory: DatabaseFactory, tmp_path: Path
) -> None:
    db = await database_factory(initialize=False)
    character = await _legacy_character(db.config, tmp_path / "0006", 6)
    conversation, peer = await _legacy_private_history(db.config, character)
    blocked = _invoke("memory", "init", "--config", str(db.path))
    assert blocked.exit_code != 0
    assert "db migrate" in blocked.output
    upgraded = _invoke("db", "migrate", "--config", str(db.path))
    assert upgraded.exit_code == 0, upgraded.output
    assert "已执行 2 项迁移" in upgraded.output
    async with connect(db.config) as conn:
        assert await (
            await conn.execute("SELECT count(*) FROM public.learned_terms")
        ).fetchone() == (0,)
        rows = await (
            await conn.execute(
                """
                SELECT direction, sender_person_id, visibility_scope, source_scene,
                       audience_person_ids, ingest_seq
                FROM public.messages WHERE conversation_id = %s ORDER BY direction
                """,
                (conversation,),
            )
        ).fetchall()
        assert [row[:5] for row in rows] == [
            ("inbound", peer, "audience", "private", [peer]),
            ("outbound", None, "audience", "private", [peer]),
        ]
        assert len({row[5] for row in rows}) == 2
        assert await (
            await conn.execute(
                """
                SELECT p.status, p.kind, p.run_seq, p.asking_run_seq, o.fulfills_promise_run_seq,
                       o.required_visibility_scope, o.required_source_scene, o.required_audience_ids
                FROM public.promises p JOIN public.outbox o
                    ON (p.character_id, p.asking_outbox_id) = (o.character_id, o.outbox_id)
                ORDER BY p.run_seq
                """
            )
        ).fetchall() == [
            (status, "promise", seq, seq, seq, "audience", "private", [peer])
            for seq, status in enumerate(("asking", "awaiting", "fulfilled"), 11)
        ]
        assert (
            await (
                await conn.execute(
                    """
                SELECT visibility_scope, source_scene, audience_person_ids
                FROM public.planned_intentions
                UNION ALL
                SELECT visibility_scope, source_scene, audience_person_ids
                FROM public.schedule_blocks
                """
                )
            ).fetchall()
            == [("audience", "private", [peer])] * 2
        )
        assert await (
            await conn.execute(
                """
                SELECT person_id, joined_world_time, left_world_time
                FROM public.conversation_members WHERE conversation_id = %s
                """,
                (conversation,),
            )
        ).fetchall() == [(peer, db.config.character_pack.origin_at, None)]
        assert await (
            await conn.execute(
                "SELECT scope_key, display_name FROM public.person_scoped_profiles WHERE person_id = %s",
                (peer,),
            )
        ).fetchall() == [(f"audience:private:{peer}", "甲")]
        assert await (
            await conn.execute("SELECT count(*) FROM public.people WHERE origin = 'seed'")
        ).fetchone() == (len(db.config.character_pack.npcs),)
    initialized = _invoke("memory", "init", "--config", str(db.path))
    assert initialized.exit_code == 0, initialized.output
    await _assert_preserves_runtime_state(db)


async def test_upgrade_0005_then_world_init_seeds_both_layers(
    database_factory: DatabaseFactory, tmp_path: Path
) -> None:
    db = await database_factory(initialize=False)
    await _legacy_character(db.config, tmp_path / "0005", 5)
    upgraded = _invoke("db", "migrate", "--config", str(db.path))
    assert upgraded.exit_code == 0, upgraded.output
    assert "已执行 3 项迁移" in upgraded.output
    async with connect(db.config) as conn:
        assert await (
            await conn.execute(
                """
                SELECT world_progress_at, (SELECT count(*) FROM public.people),
                       (SELECT count(*) FROM public.learned_terms) FROM public.character_state
                """
            )
        ).fetchone() == (None, 0, 0)
    initialized = _invoke("world", "init", "--config", str(db.path))
    assert initialized.exit_code == 0, initialized.output
    assert "已初始化世界" in initialized.output
    await _assert_preserves_runtime_state(db)


async def test_upgrade_0006_removes_other_peers_anchor_from_private_intention_summary(
    database_factory: DatabaseFactory, tmp_path: Path
) -> None:
    from json import dumps

    from human.body import BodyState
    from human.config import DurationRange
    from human.core.clock import Clock, SimClock
    from human.llm.provider import FakeProvider, Response
    from human.runtime.life import start_runtime, switch_mode
    from human.store.chat import Inbound
    from human.store.world_commitments import render_block_anchors
    from human.world.schedule import ScheduleBlock

    db = await database_factory(initialize=False)
    character = await _legacy_character(db.config, tmp_path / "intention-0006", 6)
    _, first_peer = await _legacy_private_history(db.config, character)
    second_peer = uuid4()
    start = db.config.character_pack.origin_at
    sent_at = start + timedelta(minutes=30)
    ended_at = start + timedelta(hours=1)
    recovery_at = ended_at + timedelta(seconds=1)
    title, location = "陪甲取预约资料", "档案室"
    other_anchor = "77号实验楼"
    appointment = ScheduleBlock(
        key="intention:legacy-plan",
        wake_date=start.date(),
        start_at=start,
        end_at=ended_at,
        kind="intention",
        title=title,
        location=location,
        phone_availability="normal",
        intention_key="legacy-plan",
    )
    later_block = ScheduleBlock(
        key="legacy-after-appointment",
        wake_date=start.date(),
        start_at=ended_at,
        end_at=ended_at + timedelta(hours=1),
        kind="leisure",
        title="整理书桌",
        location="宿舍",
        phone_availability="normal",
    )
    async with connect(db.config) as conn:
        async with conn.transaction():
            await conn.execute(
                """
                UPDATE public.character_state SET world_progress_at = %s, life_progress_at = %s,
                    world_state_at = %s, world_committed_at = %s
                WHERE character_id = %s
                """,
                (recovery_at, recovery_at, recovery_at, recovery_at, character),
            )
            await conn.execute(
                "DELETE FROM public.outbox WHERE character_id = %s AND status <> 'sent'",
                (character,),
            )
            await conn.execute(
                "DELETE FROM public.promises WHERE character_id = %s AND status <> 'fulfilled'",
                (character,),
            )
            await conn.execute(
                "UPDATE public.batches SET status = 'sent' WHERE character_id = %s",
                (character,),
            )
            await conn.execute(
                "INSERT INTO public.body_states (character_id, effective_at, data) VALUES (%s,%s,%s)",
                (
                    character,
                    start,
                    Jsonb(
                        BodyState(last_meal_at=start, last_wake_at=start).model_dump(mode="json")
                    ),
                ),
            )
            await conn.execute(
                """
                INSERT INTO public.schedule_blocks (
                    block_id, character_id, block_key, wake_date, start_at, end_at, valid_from, data
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                """,
                (
                    uuid4(),
                    character,
                    later_block.key,
                    later_block.wake_date,
                    later_block.start_at,
                    later_block.end_at,
                    later_block.start_at,
                    Jsonb(later_block.model_dump(mode="json")),
                ),
            )
            [(block_id,)] = await (
                await conn.execute(
                    """
                    UPDATE public.schedule_blocks
                    SET data = %s, actual_summary = %s
                    WHERE character_id = %s AND block_key = 'intention:legacy-plan'
                    RETURNING block_id
                    """,
                    (
                        Jsonb(appointment.model_dump(mode="json")),
                        f"在{location}{title}，我在{other_anchor}。",
                        character,
                    ),
                )
            ).fetchall()
            await conn.execute(
                """
                WITH other_peer AS (
                    INSERT INTO public.people (person_id, character_id, display_name)
                    VALUES (%(peer)s, %(character)s, '乙') RETURNING person_id, character_id
                ), room AS (
                    INSERT INTO public.conversations (
                        conversation_id, character_id, channel, self_account,
                        channel_conversation_key, kind, peer_person_id
                    ) SELECT gen_random_uuid(), character_id, 'cli_sim', 'self', 'private:other',
                             'private', person_id FROM other_peer
                    RETURNING conversation_id, character_id
                ), decision AS (
                    INSERT INTO public.decision_records (
                        decision_id, character_id, trace_id, world_time, trigger_kind,
                        conversation_id, input_snapshot, decision, persona_version, prompt_version,
                        params_version
                    ) SELECT gen_random_uuid(), character_id, 'legacy-other', %(sent_at)s, 'read',
                             conversation_id, '{}', '{}', 'legacy', 'm3b', 'legacy' FROM room
                    RETURNING decision_id, conversation_id, character_id
                ), thought AS (
                    INSERT INTO public.thoughts (
                        thought_id, character_id, conversation_id, trigger_kind, trigger_ref,
                        based_on_version, read_watermark_seq, read_world_time, trace_id, status,
                        result, decision_id
                    ) SELECT gen_random_uuid(), character_id, conversation_id, 'read',
                             'legacy-other', 0, 0, %(sent_at)s, 'legacy-other', 'done', '{}',
                             decision_id FROM decision
                    RETURNING thought_id, conversation_id, character_id, decision_id
                ), batch AS (
                    INSERT INTO public.batches (
                        batch_id, character_id, conversation_id, thought_id, based_on_version, status
                    ) SELECT gen_random_uuid(), character_id, conversation_id, thought_id, 0, 'sent'
                        FROM thought
                    RETURNING batch_id, thought_id
                ), sent AS (
                    INSERT INTO public.outbox (
                        outbox_id, character_id, batch_id, conversation_id, seq_in_batch,
                        source_message_key, channel, content, typing_seconds, status,
                        planned_world_time, send_started_world_time, sent_world_time, channel_receipt,
                        decision_id
                    ) SELECT gen_random_uuid(), t.character_id, b.batch_id, t.conversation_id, 1,
                             'm1', 'cli_sim', %(content)s, 0, 'sent', %(sent_at)s, %(sent_at)s,
                             %(sent_at)s, 'legacy:other', t.decision_id
                        FROM batch b JOIN thought t USING (thought_id)
                    RETURNING character_id, outbox_id, conversation_id, content, sent_world_time
                ), message AS (
                    INSERT INTO public.messages (
                        message_id, character_id, conversation_id, direction, outbox_id, content,
                        sent_world_time, received_world_time
                    ) SELECT gen_random_uuid(), character_id, conversation_id, 'outbound', outbox_id,
                             content, sent_world_time, sent_world_time FROM sent
                    RETURNING character_id, outbox_id, sent_world_time
                )
                INSERT INTO public.world_anchors (
                    character_id, block_id, outbox_id, state_kind, state_value, state_verb,
                    sent_world_time
                ) SELECT character_id, %(block)s, outbox_id, 'location', %(anchor)s, '在',
                         sent_world_time FROM message
                """,
                {
                    "character": character,
                    "peer": second_peer,
                    "block": block_id,
                    "content": f"我在{other_anchor}",
                    "anchor": other_anchor,
                    "sent_at": sent_at,
                },
            )
        assert await migrate(conn) == (7, 8)
        summary = f"在{location}{title}。"
        row = await (
            await conn.execute(
                """
                SELECT e.episode_id, b.data, b.actual_summary, b.audience_person_ids,
                       e.text, e.visibility_scope, e.source_scene, e.audience_person_ids,
                       e.person_ids, e.search_tokens, e.embedding IS NULL
                FROM public.schedule_blocks b JOIN public.memory_episodes e
                  ON e.character_id = b.character_id
                  AND e.source_effect_key = 'block:' || b.block_id::text
                WHERE b.character_id = %s AND b.block_id = %s
                """,
                (character, block_id),
            )
        ).fetchone()
        assert row is not None
        episode_id, *episode = row
        assert episode == [
            appointment.model_dump(mode="json"),
            summary,
            [first_peer],
            summary,
            "audience",
            "private",
            [first_peer],
            [first_peer],
            [],
            True,
        ]
        assert await (
            await conn.execute(
                """
                SELECT dedupe_key, status, payload FROM public.memory_jobs
                WHERE character_id = %s AND kind = 'embed_backfill'
                """,
                (character,),
            )
        ).fetchall() == [
            (f"embedding:{episode_id}", "queued", {"episode_id": str(episode_id), "text": summary})
        ]
        assert (
            await render_block_anchors(
                conn, character, block_id, scene="private", members=frozenset({first_peer})
            )
            is None
        )
        assert (
            await render_block_anchors(
                conn, character, block_id, scene="private", members=frozenset({second_peer})
            )
            == f"{sent_at.astimezone(TZ):%H:%M} 在{other_anchor}"
        )

    zero = DurationRange(minimum=0, maximum=0)
    config = db.config.model_copy(
        update={
            "runtime": db.config.runtime.model_copy(
                update={
                    "free_glance_seconds": zero,
                    "read_quiet_seconds": 0,
                    "thinking_seconds": zero,
                }
            )
        }
    )
    providers: list[FakeProvider] = []

    def provider_factory(clock: Clock) -> FakeProvider:
        no_reply = Response('{"reply":"seen_no_reply","inner_thought":"记得这件事"}', "stop")
        provider = FakeProvider(clock, [no_reply, no_reply])
        providers.append(provider)
        return provider

    await switch_mode(config, "normal")
    life = await start_runtime(config, provider_factory=provider_factory)
    try:
        assert isinstance(life.clock, SimClock)
        life.submit(
            Inbound("甲", "档案室", channel_conversation_key="private:legacy", self_account="self")
        )
        await life.clock.advance(timedelta(seconds=10))
        life.submit(
            Inbound("乙", "档案室", channel_conversation_key="private:other", self_account="self")
        )
        await life.clock.advance(timedelta(seconds=10))
        [first_request, second_request] = [
            item for item in providers[0].requests if item.purpose == "chat"
        ]
        first_prompt = dumps(first_request.messages, ensure_ascii=False)
        second_prompt = dumps(second_request.messages, ensure_ascii=False)
        assert f"{summary} [episode_id={episode_id}]" in first_prompt
        assert other_anchor not in first_prompt
        assert summary not in second_prompt and str(episode_id) not in second_prompt

        tokenizer = ChineseTokenizer()
        expected_tokens = sorted(tokenizer.tokenize(summary))
        assert tokenizer.tokenize(location) & frozenset(expected_tokens)
        async with connect(config) as conn:
            assert await (
                await conn.execute(
                    "SELECT search_tokens, embedding IS NULL FROM public.memory_episodes WHERE episode_id = %s",
                    (episode_id,),
                )
            ).fetchone() == (expected_tokens, True)
    finally:
        await life.stop()

    # On restart with an embedder, the queued migration job fills the same episode once.
    life = await start_runtime(config, provider_factory=FakeProvider, embedder=FakeEmbedder())
    try:
        assert isinstance(life.clock, SimClock)
        await life.clock.advance(timedelta(seconds=10))
        async with connect(config) as conn:
            assert await (
                await conn.execute(
                    """
                    SELECT e.search_tokens, e.embedding IS NOT NULL, j.status, j.attempt_count
                    FROM public.memory_episodes e JOIN public.memory_jobs j USING (character_id)
                    WHERE e.episode_id = %s AND j.dedupe_key = 'embedding:' || e.episode_id::text
                    """,
                    (episode_id,),
                )
            ).fetchall() == [(expected_tokens, True, "applied", 1)]
    finally:
        await life.stop()


async def _store(config: Config) -> ChatStore:
    async with connect(config) as conn:
        [(character_id,)] = await (
            await conn.execute("SELECT id FROM public.characters")
        ).fetchall()
    return ChatStore(config, character_id)


@asynccontextmanager
async def _transaction(store: ChatStore, now: datetime) -> AsyncIterator[ChatTransaction]:
    async with store.transaction(RealClock(), "记忆存储测试") as tx:
        tx.now = now
        yield tx


async def _legacy_delivered_promise(
    config: Config,
    character: UUID,
    *,
    original: str,
    topic: str,
    read_at: datetime,
    due: datetime,
) -> tuple[UUID, UUID, UUID, UUID]:
    from human.promises.dates import PromiseDateRules

    room, promise_id = uuid4(), uuid4()
    delivered_at = read_at + timedelta(seconds=3)
    when = "周四晚上"
    topic_key = "".join(topic.split())
    dedupe_key = sha256(
        dumps(
            [str(room), topic_key, due.astimezone(TZ).date().isoformat()], ensure_ascii=False
        ).encode()
    ).hexdigest()
    async with connect(config) as conn:
        [(peer, source_id)] = await (
            await conn.execute(
                """
                WITH peer AS (
                    INSERT INTO public.people (person_id, character_id, display_name)
                    VALUES (gen_random_uuid(), %(character)s, '甲') RETURNING person_id
                ), room AS (
                    INSERT INTO public.conversations (
                        character_id, conversation_id, channel, self_account, channel_conversation_key,
                        kind, peer_person_id, version, read_watermark_seq
                    ) SELECT %(character)s, %(room)s, 'cli_sim', 'self', 'private:legacy', 'private',
                        person_id, 1, 1 FROM peer RETURNING conversation_id
                ), inbound AS (
                    INSERT INTO public.messages (
                        message_id, character_id, conversation_id, direction, channel_seq,
                        content, sent_world_time, received_world_time
                    ) SELECT gen_random_uuid(), %(character)s, conversation_id, 'inbound', 1,
                        %(original)s, %(read_at)s, %(read_at)s FROM room RETURNING message_id
                ), decision AS (
                    INSERT INTO public.decision_records (
                        decision_id, character_id, trace_id, world_time, trigger_kind, conversation_id,
                        input_snapshot, decision, persona_version, prompt_version, params_version
                    ) SELECT gen_random_uuid(), %(character)s, 'legacy-promise', %(read_at)s, 'read',
                        %(room)s, jsonb_build_object('message_ids', jsonb_build_array(message_id),
                            'read_watermark_seq', 1), '{}', 'legacy', 'm3b', 'legacy'
                    FROM inbound RETURNING decision_id, input_snapshot
                ), thought AS (
                    INSERT INTO public.thoughts (
                        thought_id, character_id, conversation_id, trigger_kind, trigger_ref,
                        based_on_version, read_watermark_seq, read_world_time, finished_world_time,
                        trace_id, status, result, decision_id, input_snapshot
                    ) SELECT gen_random_uuid(), %(character)s, %(room)s, 'read', 'legacy-promise',
                        1, 1, %(read_at)s, %(read_at)s, 'legacy-promise', 'done', '{}',
                        decision_id, input_snapshot FROM decision RETURNING thought_id, decision_id
                ), batch AS (
                    INSERT INTO public.batches (
                        batch_id, character_id, conversation_id, thought_id, based_on_version,
                        started_version, status
                    ) SELECT gen_random_uuid(), %(character)s, %(room)s, thought_id, 1, 1, 'sent'
                    FROM thought RETURNING batch_id, thought_id
                ), receipt AS (
                    INSERT INTO public.outbox (
                        outbox_id, character_id, batch_id, conversation_id, seq_in_batch,
                        source_message_key, channel, content, typing_seconds, status,
                        planned_world_time, send_started_world_time, sent_world_time,
                        channel_receipt, decision_id
                    ) SELECT gen_random_uuid(), %(character)s, batch_id, %(room)s, 1, 'm1',
                        'cli_sim', %(spoken)s, 3, 'sent', %(delivered_at)s, %(read_at)s,
                        %(delivered_at)s, 'legacy:promised', decision_id
                    FROM batch JOIN thought USING (thought_id) RETURNING batch_id, outbox_id
                ), outbound AS (
                    INSERT INTO public.messages (
                        message_id, character_id, conversation_id, direction, outbox_id,
                        content, sent_world_time, received_world_time
                    ) SELECT gen_random_uuid(), %(character)s, %(room)s, 'outbound', outbox_id,
                        %(spoken)s, %(delivered_at)s, %(delivered_at)s FROM receipt
                ), reservation AS (
                    INSERT INTO public.reservations (
                        reservation_id, character_id, batch_id, outbox_id, kind, payload, status
                    ) SELECT gen_random_uuid(), %(character)s, batch_id, outbox_id, 'promise',
                        %(payload)s, 'committed' FROM receipt RETURNING reservation_id
                ), promise AS (
                    INSERT INTO public.promises (
                        promise_id, character_id, conversation_id, person_id, topic, topic_key,
                        when_text, due_world_time, status, dedupe_key
                    ) SELECT %(promise_id)s, %(character)s, room.conversation_id, peer.person_id,
                        %(topic)s, %(topic_key)s, %(when)s, %(due)s, 'pending', %(dedupe_key)s
                    FROM peer CROSS JOIN room RETURNING promise_id
                ), source AS (
                    INSERT INTO public.promise_sources (promise_id, reservation_id)
                    SELECT promise_id, reservation_id FROM promise CROSS JOIN reservation
                ), alarm AS (
                    INSERT INTO public.mailbox (
                        mailbox_id, character_id, conversation_id, kind, ref, due_world_time, status
                    ) SELECT gen_random_uuid(), %(character)s, %(room)s, 'promise_due',
                        promise_id::text || ':1', %(due)s, 'pending' FROM promise
                )
                SELECT person_id, message_id FROM peer CROSS JOIN inbound
                """,
                {
                    "character": character,
                    "room": room,
                    "original": original,
                    "read_at": read_at,
                    "delivered_at": delivered_at,
                    "spoken": f"周四晚上我问你{topic}",
                    "payload": Jsonb(
                        {
                            "topic": topic,
                            "when_text": when,
                            "validation_basis": read_at.isoformat(),
                            "date_rules": PromiseDateRules().model_dump(mode="json"),
                        }
                    ),
                    "promise_id": promise_id,
                    "topic": topic,
                    "topic_key": topic_key,
                    "when": when,
                    "due": due,
                    "dedupe_key": dedupe_key,
                },
            )
        ).fetchall()
    return room, peer, source_id, promise_id


async def test_upgrade_0006_digest_reuses_the_source_of_a_rescheduled_legacy_promise(
    database_factory: DatabaseFactory,
    tmp_path: Path,
) -> None:
    from human.memory.models import CommitmentChangeDraft, CommitmentDraft, DigestOutput
    from human.promises.store import apply_digest_commitments
    from human.store.memory_jobs import (
        apply_memory_job,
        claim_memory_job,
        finish_memory_job,
        recover_memory_jobs,
    )

    db = await database_factory(initialize=False)
    character = await _legacy_character(db.config, tmp_path / "promise-0006", 6)
    monday = datetime(2026, 11, 30, 12, tzinfo=TZ)
    thursday = monday.replace(hour=20) + timedelta(days=3)
    saturday = thursday + timedelta(days=2)
    changed_at = monday + timedelta(minutes=1)
    change_id = uuid4()
    room, peer, original_id, promise_id = await _legacy_delivered_promise(
        db.config, character, original="周四去医院复诊", topic="复诊", read_at=monday, due=thursday
    )
    async with connect(db.config) as conn:
        assert await migrate(conn) == (7, 8)
        assert await (
            await conn.execute(
                "SELECT count(*) FROM public.promise_message_sources WHERE promise_id = %s",
                (promise_id,),
            )
        ).fetchone() == (0,)

    store = await _store(db.config)
    async with _transaction(store, changed_at) as tx:
        await tx.conn.execute(
            """
            INSERT INTO public.messages (
                character_id, conversation_id, message_id, direction, channel_seq, content,
                sent_world_time, received_world_time, sender_person_id, visibility_scope,
                source_scene, audience_person_ids
            ) VALUES (%s, %s, %s, 'inbound', 2, '复诊改到周六了', %s, %s, %s, 'audience', 'private', %s)
            """,
            (character, room, change_id, changed_at, changed_at, peer, [peer]),
        )
        update = CommitmentChangeDraft(
            source_message_id=change_id,
            handle="A1",
            action="reschedule",
            when_text="周六晚上",
        )
        assert await apply_digest_commitments(
            tx,
            room,
            (),
            (update,),
            (change_id,),
            {"A1": (promise_id, 1)},
        ) == frozenset({promise_id})

    async with _transaction(store, monday + timedelta(minutes=20)) as tx:
        await recover_memory_jobs(tx)
        job = await claim_memory_job(tx)
        assert job is not None and job.job.kind == "digest"
        assert str(original_id) in {row["message_id"] for row in job.payload["messages"]}
        assert any(
            row["promise_id"] == str(promise_id) and row["run_seq"] == 2
            for row in job.payload["commitment_handles"].values()
        )
        digest = DigestOutput(
            commitments=(
                CommitmentDraft(
                    source_message_id=original_id,
                    topic="复诊结果",
                    when_text="周四晚上",
                    kind="care",
                ),
            )
        )
        await finish_memory_job(
            tx,
            job,
            {"output": digest.model_dump(mode="json"), "vectors": None, "fingerprint": None},
        )
        assert await apply_memory_job(tx)
        assert await (
            await tx.conn.execute(
                "SELECT status FROM public.memory_jobs WHERE job_id = %s", (job.job.job_id,)
            )
        ).fetchone() == ("applied",)
        assert await (
            await tx.conn.execute(
                "SELECT promise_id, kind, run_seq, due_world_time FROM public.promises WHERE status = 'pending'"
            )
        ).fetchall() == [(promise_id, "promise", 2, saturday)]
        assert await (
            await tx.conn.execute(
                "SELECT due_world_time FROM public.mailbox WHERE kind = 'promise_due' AND status = 'pending'"
            )
        ).fetchall() == [(saturday,)]
        assert await (
            await tx.conn.execute(
                "SELECT promise_id, original_due_world_time FROM public.promise_message_sources WHERE source_message_id = %s",
                (original_id,),
            )
        ).fetchall() == [(promise_id, thursday)]


async def test_upgrade_0006_pins_legacy_promise_before_reversed_digest_and_replay(
    database_factory: DatabaseFactory,
    tmp_path: Path,
) -> None:
    from human.memory.models import CommitmentDraft, DigestOutput
    from human.promises.store import apply_digest_commitments
    from human.store.memory_jobs import (
        apply_memory_job,
        claim_memory_job,
        finish_memory_job,
        recover_memory_jobs,
    )

    db = await database_factory(initialize=False)
    character = await _legacy_character(db.config, tmp_path / "reversed-promise-0006", 6)
    monday = datetime(2026, 11, 30, 12, tzinfo=TZ)
    thursday = monday.replace(hour=20) + timedelta(days=3)
    topic, other_topic = "技术面试", "模拟技术面试"
    room, _, source_id, promise_id = await _legacy_delivered_promise(
        db.config,
        character,
        original="周四既有技术面试也有一场模拟技术面试",
        topic=topic,
        read_at=monday,
        due=thursday,
    )
    async with connect(db.config) as conn:
        assert await migrate(conn) == (7, 8)
        assert await (
            await conn.execute(
                """
                SELECT (SELECT count(*) FROM public.promise_evidences),
                       (SELECT count(*) FROM public.promise_message_sources)
                """
            )
        ).fetchone() == (0, 0)

    drafts = tuple(
        CommitmentDraft(source_message_id=source_id, topic=name, when_text="周四晚上", kind="care")
        for name in (other_topic, topic)
    )
    digest = DigestOutput(commitments=drafts)
    appointments = """
        SELECT p.topic, p.promise_id, p.kind, m.due_world_time, m.mailbox_id
        FROM public.promises p LEFT JOIN public.mailbox m
          ON m.character_id = p.character_id AND m.conversation_id = p.conversation_id
             AND m.kind = 'promise_due' AND m.status = 'pending'
             AND m.ref = p.promise_id::text || ':' || p.run_seq::text
        WHERE p.conversation_id = %s
        ORDER BY p.topic, p.promise_id
        """
    store = await _store(db.config)
    async with _transaction(store, monday + timedelta(minutes=20)) as tx:
        await recover_memory_jobs(tx)
        job = await claim_memory_job(tx)
        assert job is not None and job.job.kind == "digest"
        source_ids = tuple(UUID(row["message_id"]) for row in job.payload["messages"])
        assert source_id in source_ids
        await finish_memory_job(
            tx,
            job,
            {"output": digest.model_dump(mode="json"), "vectors": None, "fingerprint": None},
        )
        assert await apply_memory_job(tx)
        assert await (
            await tx.conn.execute(
                "SELECT status FROM public.memory_jobs WHERE job_id = %s", (job.job.job_id,)
            )
        ).fetchone() == ("applied",)
        first = await (await tx.conn.execute(appointments, (room,))).fetchall()
        assert len(first) == 2
        by_topic = {name: (pid, kind, due) for name, pid, kind, due, _ in first}
        assert by_topic[topic] == (promise_id, "promise", thursday)
        other_id, other_kind, other_due = by_topic[other_topic]
        assert (other_kind, other_due) == ("care", thursday)
        assert other_id != promise_id
        assert len({alarm for *_, alarm in first}) == 2

    async with _transaction(store, monday + timedelta(minutes=21)) as tx:
        # Replay the extraction at its registration boundary, after the first Digest advanced its cursor.
        assert await apply_digest_commitments(tx, room, drafts, (), source_ids, {}) == frozenset()
        assert await (await tx.conn.execute(appointments, (room,))).fetchall() == first


async def test_unknown_episode_correction_only_invalidates_an_existing_episode(
    sandbox_database: Config,
) -> None:
    now = datetime(2026, 12, 2, 11, tzinfo=TZ)
    store = await _store(sandbox_database)
    episode_id = uuid4()
    text = "散步回来了"
    embedder = FakeEmbedder()
    [vector] = await embedder.embed_documents([text])
    async with _transaction(store, now) as tx:
        assert await memory.insert_episode(
            tx,
            Episode(
                episode_id,
                text,
                now,
                SELF_AUDIENCE,
                embedding=tuple(vector),
                source_effect_key="known-episode",
            ),
            fingerprint=embedder.fingerprint,
        )
        for key in ("missing-episode", "known-episode"):
            await record_episode_source(
                tx.conn,
                tx.character_id,
                effect_key=key,
                text="受众待确认",
                occurred_at=now,
                audience=UNKNOWN_AUDIENCE,
                now=now,
                replace_text=True,
            )
        assert await (
            await tx.conn.execute(
                """
                SELECT episode_id, source_effect_key, visibility_scope, source_scene, embedding IS NULL
                FROM public.memory_episodes
                WHERE character_id = %s AND source_effect_key IN ('missing-episode', 'known-episode')
                """,
                (tx.character_id,),
            )
        ).fetchall() == [(episode_id, "known-episode", "unknown", "unknown", True)]
        assert await (
            await tx.conn.execute(
                """
                SELECT count(*) FROM public.memory_jobs WHERE character_id = %s
                    AND kind = 'embed_backfill' AND payload->>'episode_id' = %s
                """,
                (tx.character_id, str(episode_id)),
            )
        ).fetchone() == (0,)


@pytest.mark.parametrize(("exact_scan_limit", "fillers"), [(5000, 1), (1, 1), (1, 40)])
async def test_vector_routes_filter_nearest_private_rows_and_fence_fingerprints(
    sandbox_database: Config, exact_scan_limit: int, fillers: int
) -> None:
    embedder = RecordedEmbedder(
        Path(__file__).parents[1] / "fixtures/embeddings/m4_bge_m3_vectors.json"
    )
    query = "你室友考研怎么样了"
    document = "我室友在考研，最近每天都在图书馆刷真题，宿舍里大家都轻手轻脚的"
    [query_vector] = await embedder.embed_queries([query])
    [document_vector] = await embedder.embed_documents([document])
    now = datetime(2026, 12, 2, 11, tzinfo=TZ)
    store = await _store(sandbox_database)
    private_peer, viewer, room = uuid4(), uuid4(), uuid4()
    private = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (private_peer,))
    hit = Episode(uuid4(), document, now - timedelta(days=31), SELF_AUDIENCE)
    negative_vector = tuple(-component for component in query_vector)
    fingerprint = embedder.fingerprint
    async with _transaction(store, now) as tx:
        assert await memory.insert_episode(tx, hit)
        assert await (
            await tx.conn.execute(
                "SELECT embedding_fingerprint FROM public.character_state WHERE character_id = %s",
                (tx.character_id,),
            )
        ).fetchone() == (None,)
        await memory.backfill_embedding(tx, hit.episode_id, document_vector, fingerprint)
        for index in range(56):
            near = Episode(
                uuid4(), f"私聊干扰 {index}", now, private, embedding=tuple(query_vector)
            )
            assert await memory.insert_episode(tx, near, fingerprint=fingerprint)
        for _ in range(fillers):
            filler = Episode(
                uuid4(), "另一件完全无关的事", now, SELF_AUDIENCE, embedding=negative_vector
            )
            assert await memory.insert_episode(tx, filler, fingerprint=fingerprint)

    async with _transaction(store, now) as tx:
        # With two visible vectors iterative scan cannot fill Top-30, so exact fallback must recover.
        if exact_scan_limit == 1:
            await tx.conn.execute("SET LOCAL enable_seqscan = off")
        result = await memory.retrieve_context(
            tx,
            room,
            "private",
            frozenset({viewer}),
            query,
            ChineseTokenizer(),
            embedding=query_vector,
            fingerprint=fingerprint,
            exact_scan_limit=exact_scan_limit,
        )
        assert result.episode_ids == (hit.episode_id,)
        assert document in result.text and "私聊干扰" not in result.text
        assert "2026-" not in result.text
        assert len(result.text.encode("utf-8")) <= MEMORY_CONTEXT_MAX_UTF8_BYTES
        if exact_scan_limit == 1:
            assert await (
                await tx.conn.execute("SELECT current_setting('hnsw.iterative_scan')")
            ).fetchone() == ("relaxed_order",)

        wrong = FakeEmbedder().fingerprint
        with pytest.raises(ConfigError, match="嵌入指纹不匹配"):
            await memory.retrieve_context(
                tx,
                room,
                "private",
                frozenset({viewer}),
                query,
                ChineseTokenizer(),
                embedding=query_vector,
                fingerprint=wrong,
            )
        with pytest.raises(ConfigError, match="嵌入指纹不匹配"):
            await memory.insert_episode(
                tx, replace(hit, episode_id=uuid4(), embedding=negative_vector), fingerprint=wrong
            )
        with pytest.raises(ConfigError, match="嵌入指纹不匹配"):
            await memory.check_embedder(tx, FakeEmbedder())
        assert await (
            await tx.conn.execute(
                "SELECT embedding_fingerprint FROM public.character_state WHERE character_id = %s",
                (tx.character_id,),
            )
        ).fetchone() == (fingerprint,)

        with pytest.raises(ObjectNotInPrerequisiteState, match="嵌入指纹固化后不可更改"):
            async with tx.conn.transaction():
                await tx.conn.execute(
                    "UPDATE public.character_state SET embedding_fingerprint = NULL "
                    "WHERE character_id = %s",
                    (tx.character_id,),
                )


class _JiebaTokenCounter:
    def __init__(self) -> None:
        self.dictionary = Jieba()

    def count(self, text: str, /) -> int:
        return len(self.dictionary.cut(text))


async def test_fact_recall_uses_best_vector_and_prefers_newer_ties(
    sandbox_database: Config,
) -> None:
    store = await _store(sandbox_database)
    now = datetime(2026, 12, 2, 11, tzinfo=TZ)
    tokenizer = ChineseTokenizer()
    embedder = FakeEmbedder()
    padding = (0.0,) * (embedder.dimension - 3)
    primary = (1.0, 0.0, 0.0, *padding)
    overlapping = (0.6, 0.8, 0.0, *padding)
    orthogonal = (0.0, 0.0, 1.0, *padding)
    values = ("旧唱片", "旅行保温杯", "透明文件夹", "皮面笔记本")
    async with _transaction(store, now) as tx:
        for index, (value, embedding) in enumerate(
            zip(values, (overlapping, overlapping, primary, orthogonal), strict=True)
        ):
            await memory.revise_fact(
                tx,
                BitemporalFact(
                    UUID(int=index + 1),
                    "self",
                    f"收藏品{index}",
                    value,
                    SELF_AUDIENCE,
                    now - timedelta(days=4),
                    now - timedelta(days=3 - index),
                ),
                embedding=embedding,
                fingerprint=embedder.fingerprint,
            )
        result = await memory.retrieve_context(
            tx,
            uuid4(),
            "private",
            frozenset({uuid4()}),
            "空间曲率",
            tokenizer,
            embedding=primary,
            extra_embeddings=(overlapping, orthogonal),
            fingerprint=embedder.fingerprint,
        )
    assert [
        line.partition("：")[2] for line in result.text.splitlines() if line.startswith("- ")
    ] == [*reversed(values)]


async def test_retrieval_applies_the_selected_tokenizer_to_the_fully_rendered_context(
    sandbox_database: Config,
) -> None:
    store = await _store(sandbox_database)
    now = datetime(2026, 12, 2, 11, tzinfo=TZ)
    tokenizer = ChineseTokenizer()
    episode_id, room_id = uuid4(), uuid4()
    members = frozenset({uuid4()})
    text = "夜宵很好吃。" * 240
    counter = _JiebaTokenCounter()
    async with _transaction(store, now) as tx:
        assert await memory.insert_episode(
            tx,
            Episode(
                episode_id,
                text,
                now - timedelta(hours=2),
                SELF_AUDIENCE,
                search_tokens=tokenizer.tokenize(text),
            ),
        )
        by_bytes = await memory.retrieve_context(
            tx,
            room_id,
            "private",
            members,
            "夜宵",
            tokenizer,
        )
        by_tokens = await memory.retrieve_context(
            tx,
            room_id,
            "private",
            members,
            "夜宵",
            tokenizer,
            counter=counter,
        )
    assert by_bytes.episode_ids == ()
    assert by_tokens.episode_ids == (episode_id,)
    assert len(by_tokens.text.encode("utf-8")) > MEMORY_CONTEXT_MAX_UTF8_BYTES
    assert counter.count(by_tokens.text) <= MEMORY_CONTEXT_MAX_UTF8_BYTES


async def test_facts_revise_the_known_interval_without_mutating_old_validity(
    sandbox_database: Config,
) -> None:
    sunday = datetime(2026, 11, 22, 10, tzinfo=TZ)
    monday = sunday + timedelta(days=1)
    wednesday = datetime(2026, 12, 2, 10, tzinfo=TZ)
    thursday = wednesday + timedelta(days=1)
    friday = wednesday + timedelta(days=2)
    store = await _store(sandbox_database)
    old = BitemporalFact(
        uuid4(), "self", "job", "甲公司", SELF_AUDIENCE, sunday - timedelta(days=30), wednesday
    )
    new = BitemporalFact(uuid4(), "self", "job", "乙公司", SELF_AUDIENCE, monday, friday)
    async with _transaction(store, friday) as tx:
        await memory.revise_fact(tx, old)
        await memory.revise_fact(tx, new)
        await memory.revise_fact(tx, new)
        assert [f.value for f in await memory.facts_at(tx, thursday, thursday)] == ["甲公司"]
        assert [f.value for f in await memory.facts_at(tx, sunday, friday)] == ["甲公司"]
        assert [f.value for f in await memory.facts_at(tx, monday, friday)] == ["乙公司"]
        assert [f.value for f in await memory.facts_at(tx, friday, friday)] == ["乙公司"]
        assert await (
            await tx.conn.execute(
                """
                SELECT value, valid_until, recorded_world_time, superseded_world_time
                FROM public.memory_facts ORDER BY recorded_world_time, valid_from
                """
            )
        ).fetchall() == [
            ("甲公司", None, wednesday, friday),
            ("甲公司", monday, friday, None),
            ("乙公司", None, friday, None),
        ]
    async with connect(sandbox_database) as conn:
        with pytest.raises(ObjectNotInPrerequisiteState):
            await conn.execute(
                "UPDATE public.memory_facts SET valid_until = %s WHERE fact_id = %s",
                (monday, old.fact_id),
            )


async def test_consolidation_and_recall_are_idempotent(sandbox_database: Config) -> None:
    now = datetime(2026, 12, 2, 11, tzinfo=TZ)
    store = await _store(sandbox_database)
    daily = Episode(uuid4(), "琐碎的小事", now, SELF_AUDIENCE, importance=0.3)
    once = replace(daily, episode_id=uuid4())
    important = replace(daily, episode_id=uuid4(), importance=0.9)
    async with _transaction(store, now) as tx:
        for episode in (daily, important):
            assert await memory.insert_episode(tx, episode)
    for days in (1, 2, 3):
        async with _transaction(store, now + timedelta(days=days)) as tx:
            await memory.consolidate_strength(tx, (daily.episode_id, important.episode_id), tx.now)

    async with _transaction(store, now + timedelta(days=3)) as tx:
        assert await memory.insert_episode(tx, once)
        for _ in range(2):
            await memory.consolidate_strength(tx, (once.episode_id, important.episode_id), tx.now)
        strengths = await (
            await tx.conn.execute(
                """
                SELECT episode_id, strength, base_strength, base_at, deepened_at, consolidated_at
                FROM public.memory_episodes
                """
            )
        ).fetchall()
        indexed = {item[0]: item[1:] for item in strengths}
        assert indexed[daily.episode_id][:4] == indexed[once.episode_id][:4]
        assert 0.05 < indexed[daily.episode_id][0] < 0.60
        assert indexed[important.episode_id] == (
            pytest.approx(0.80),
            pytest.approx(0.80),
            now,
            now + timedelta(days=1),
            now + timedelta(days=1),
        )
        conversation_id, person_id, thought_id = uuid4(), uuid4(), uuid4()
        await tx.conn.execute(
            "INSERT INTO public.people (character_id, person_id, display_name) VALUES (%s,%s,'甲')",
            (tx.character_id, person_id),
        )
        await tx.conn.execute(
            """
            INSERT INTO public.conversations (
                character_id, conversation_id, channel, self_account, channel_conversation_key,
                kind, peer_person_id
            ) VALUES (%s,%s,'cli_sim','self','private:recall','private',%s)
            """,
            (tx.character_id, conversation_id, person_id),
        )
        await tx.conn.execute(
            """
            INSERT INTO public.thoughts (
                character_id, thought_id, conversation_id, trigger_kind, trigger_ref,
                based_on_version, read_watermark_seq, read_world_time, trace_id, status
            ) VALUES (%s,%s,%s,'read','recall',0,0,%s,'test','queued')
            """,
            (tx.character_id, thought_id, conversation_id, tx.now),
        )
        await memory.recall_episodes(tx, thought_id, (important.episode_id,))
        await memory.recall_episodes(tx, thought_id, (important.episode_id,))
        assert await (
            await tx.conn.execute(
                """
                SELECT strength, base_strength, recall_count, last_recalled_at
                FROM public.memory_episodes WHERE episode_id = %s
                """,
                (important.episode_id,),
            )
        ).fetchone() == (pytest.approx(0.83), pytest.approx(0.83), 1, tx.now)
        assert await (
            await tx.conn.execute("SELECT thought_id, episode_id FROM public.memory_recall_log")
        ).fetchall() == [(thought_id, important.episode_id)]


async def test_late_consolidation_cannot_overwrite_newer_impression(
    sandbox_database: Config,
) -> None:
    store = await _store(sandbox_database)
    triggered_at = datetime(2026, 12, 5, 1, 30, tzinfo=TZ)
    updated_at = triggered_at + timedelta(days=1)
    episode_id = uuid4()
    async with _transaction(store, updated_at + timedelta(hours=2)) as tx:
        people = await (
            await tx.conn.execute(
                "SELECT person_id FROM public.people WHERE character_id = %s LIMIT 1",
                (tx.character_id,),
            )
        ).fetchone()
        assert people is not None
        (person_id,) = people
        await tx.conn.execute(
            """
            INSERT INTO public.person_impressions
                (character_id,person_id,public_summary,updated_world_time)
            VALUES (%s,%s,'更新的公开印象',%s)
            """,
            (tx.character_id, person_id, updated_at),
        )
        assert await memory.insert_episode(
            tx,
            Episode(
                episode_id,
                "第一晚的公开经历",
                triggered_at,
                PUBLIC_AUDIENCE,
                person_ids=frozenset({person_id}),
            ),
        )
        await _apply_consolidation(
            tx,
            "test:late-impression",
            {
                "wake_day": str(triggered_at.date()),
                "triggered_at": triggered_at.isoformat(),
                "episode_ids": [str(episode_id)],
                "buckets": [
                    {
                        "audience": audience_payload(PUBLIC_AUDIENCE),
                        "episodes": [
                            {
                                "episode_id": str(episode_id),
                                "text": "第一晚的公开经历",
                                "occurred_at": triggered_at.isoformat(),
                                "person_ids": [str(person_id)],
                            }
                        ],
                    }
                ],
            },
            {
                "products": [
                    {
                        "output": {
                            "impressions": [{"person_id": str(person_id), "text": "较旧的印象"}]
                        },
                        "vectors": None,
                    }
                ],
                "fingerprint": None,
            },
        )
        assert await (
            await tx.conn.execute(
                "SELECT public_summary,updated_world_time FROM public.person_impressions"
                " WHERE person_id = %s",
                (person_id,),
            )
        ).fetchone() == ("更新的公开印象", updated_at)
        assert await (
            await tx.conn.execute(
                "SELECT consolidated_at FROM public.memory_episodes WHERE episode_id = %s",
                (episode_id,),
            )
        ).fetchone() == (tx.now,)


async def _add_unpublished_legacy_reply(
    conn: AsyncConnection[TupleRow],
    config: Config,
    char: UUID,
    now: datetime,
    location: str,
) -> UUID:
    person, room, thought = uuid4(), uuid4(), uuid4()
    await conn.execute(
        "INSERT INTO public.people (person_id, character_id, display_name) VALUES (%s, %s, '乙')",
        (person, char),
    )
    await conn.execute(
        """
        INSERT INTO public.conversations (
            conversation_id, character_id, channel, self_account, channel_conversation_key,
            kind, peer_person_id, version, read_watermark_seq
        ) VALUES (%s, %s, 'cli_sim', %s, '乙', 'private', %s, 1, 1)
        """,
        (room, char, config.character, person),
    )
    await conn.execute(
        """
        INSERT INTO public.messages (
            character_id, conversation_id, message_id, direction, channel_seq, content,
            sent_world_time, received_world_time
        ) VALUES (%s, %s, gen_random_uuid(), 'inbound', 1, '今天有什么安排？', %s, %s)
        """,
        (char, room, now, now),
    )
    await conn.execute(
        """
        INSERT INTO public.thoughts (
            thought_id, character_id, conversation_id, trigger_kind, trigger_ref, trace_id,
            based_on_version, read_watermark_seq, read_world_time, finished_world_time,
            input_snapshot, result, status
        ) VALUES (%s, %s, %s, 'read', 'legacy-unpublished', 'legacy-unpublished',
                  1, 1, %s, %s, %s, %s, 'done')
        """,
        (
            thought,
            char,
            room,
            now,
            now,
            Jsonb({"activity": location}),
            Jsonb(
                {
                    "call_ids": [],
                    "model": "legacy",
                    "output": {
                        "reply": "now",
                        "inner_thought": "分享今天的安排",
                        "messages": [{"key": "m1", "text": f"我要去{location}"}],
                    },
                }
            ),
        ),
    )
    await conn.execute(
        """
        INSERT INTO public.mailbox (
            mailbox_id, character_id, conversation_id, kind, ref, due_world_time, status
        ) VALUES (gen_random_uuid(), %s, %s, 'thought_done', %s, %s, 'pending')
        """,
        (char, room, str(thought), now),
    )
    return thought


@pytest.mark.parametrize("legacy_status", ["queued", "running", "done", "applied"])
async def test_upgrade_rebuilds_pending_schedule_without_private_plan_in_model_input(
    database_factory: DatabaseFactory,
    tmp_path: Path,
    legacy_status: str,
) -> None:
    from datetime import time
    from json import dumps, loads

    from human.config import DurationRange
    from human.core.clock import Clock, SimClock
    from human.llm.provider import FakeProvider, Request, Response
    from human.runtime.life import start_runtime, switch_mode
    from human.store.chat import Inbound
    from human.store.world_commitments import render_block_anchors
    from human.world.fast_forward import WORLD_RULES_VERSION, advance_world, initial_world_state
    from human.world.schedule import BlockLocationChange, PlannedIntention

    db = await database_factory(initialize=False)
    migrations = tmp_path / "schedule-0006"
    char = await _legacy_character(db.config, migrations, 6)
    _, peer = await _legacy_private_history(db.config, char)
    pack = db.config.character_pack
    original = initial_world_state(pack, world_seed=1, rules_version=WORLD_RULES_VERSION)
    wake = original.blocks[-1].end_at
    start = wake - timedelta(seconds=1)
    state = advance_world(original, start, pack=pack).state
    secret = "陪甲去珊瑚特诊"
    location = "珊瑚医疗楼"
    intention = PlannedIntention(
        key="legacy-plan",
        target_date=wake.date(),
        confirmed_at=start - timedelta(minutes=1),
        plan_text=secret,
        location_hint=location,
        preferred_at=time(11),
    )
    old_plan = advance_world(state, wake, pack=pack, planned_intentions=(intention,)).state
    on_day = [block for block in old_plan.blocks if block.wake_date == wake.date()]
    appointment = next(block for block in on_day if block.kind == "intention")
    closed = next(block for block in on_day if block.end_at == appointment.start_at)
    active = next(block for block in on_day if block.start_at == appointment.end_at)
    assert closed.kind == "leisure" and active.kind == "meal"
    anchor = "77号实验楼"
    applied = legacy_status == "applied"
    closed_id = uuid4()
    clean_id = uuid4()
    stale_thought: UUID | None = None
    clean_detail = "慢慢翻读印刷史"
    clean_start = start - timedelta(days=2)
    clean_block = closed.model_copy(
        update={
            "key": "legacy-clean",
            "wake_date": clean_start.date(),
            "start_at": clean_start,
            "end_at": clean_start + timedelta(hours=1),
            "title": "读印刷史",
            "location": "市立阅览室",
            "location_changes": (
                BlockLocationChange(at=clean_start + timedelta(minutes=10), location="史料室"),
            ),
        }
    ).model_dump(mode="json")
    if applied:
        old_plan = old_plan.model_copy(
            update={
                "blocks": tuple(
                    block.model_copy(
                        update={
                            "title": f"到{secret}附近等人",
                            "location": location,
                            "location_changes": (
                                BlockLocationChange(
                                    at=block.start_at + timedelta(minutes=1), location=location
                                ),
                            ),
                        }
                    )
                    if block.key in (closed.key, active.key)
                    else block
                    for block in old_plan.blocks
                ),
            }
        )
        state = old_plan
        start = active.start_at + timedelta(minutes=2)
        intention = next(item for item in state.planned_intentions if item.key == intention.key)
    old_blocks = [
        block.model_dump(mode="json") for block in old_plan.blocks if block.wake_date == wake.date()
    ]
    assert any(block["title"] == secret for block in old_blocks)
    job, alarm = uuid4(), uuid4()
    async with connect(db.config) as conn, conn.transaction():
        await conn.execute(
            """
            UPDATE public.character_state SET life_progress_at=%s, world_progress_at=%s,
                world_committed_at=%s, world_state_at=%s, world_rules_version=%s
            WHERE character_id=%s
            """,
            (start, start, start, start, WORLD_RULES_VERSION, char),
        )
        await conn.execute(
            "INSERT INTO public.body_states VALUES (%s,%s,%s)",
            (char, start, Jsonb(state.body.model_dump(mode="json"))),
        )
        await conn.execute("DELETE FROM public.schedule_blocks WHERE character_id=%s", (char,))
        await conn.execute(
            "DELETE FROM public.outbox WHERE character_id=%s AND status <> 'sent'", (char,)
        )
        await conn.execute(
            "DELETE FROM public.promises WHERE character_id=%s AND status <> 'fulfilled'", (char,)
        )
        await conn.execute("UPDATE public.batches SET status='sent' WHERE character_id=%s", (char,))
        await conn.execute(
            """
            UPDATE public.planned_intentions SET target_date=%s, confirmed_at=%s,
                status=%s, data=%s WHERE character_id=%s
            """,
            (
                wake.date(),
                intention.confirmed_at,
                intention.status,
                Jsonb(intention.model_dump(mode="json")),
                char,
            ),
        )
        async with conn.cursor() as cursor:
            await cursor.executemany(
                """
                INSERT INTO public.world_days (character_id,wake_date) VALUES (%s,%s)
                ON CONFLICT DO NOTHING
                """,
                [(char, b.wake_date) for b in state.blocks],
            )
            await cursor.executemany(
                """
                INSERT INTO public.schedule_blocks (
                    block_id,character_id,block_key,wake_date,start_at,end_at,valid_from,data,
                    detail_status,detail_text,actual_summary
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """,
                [
                    (
                        closed_id if b.key == closed.key else uuid4(),
                        char,
                        b.key,
                        b.wake_date,
                        b.start_at,
                        b.end_at,
                        b.start_at,
                        Jsonb(b.model_dump(mode="json")),
                        "ready" if applied and b.key in (closed.key, active.key) else "none",
                        f"在{location}等候。"
                        if applied and b.key in (closed.key, active.key)
                        else None,
                        f"10:00 在{anchor}，之后去了{location}。"
                        if applied and b.key == closed.key
                        else None,
                    )
                    for b in state.blocks
                ],
            )
        if applied:
            stale_thought = await _add_unpublished_legacy_reply(
                conn, db.config, char, start, location
            )
            await conn.execute(
                "UPDATE public.world_days SET schedule_source = 'model' "
                "WHERE character_id = %s AND wake_date = %s",
                (char, wake.date()),
            )
            await conn.execute(
                """
                INSERT INTO public.world_days (character_id,wake_date,schedule_source)
                VALUES (%s,%s,'model')
                """,
                (char, clean_start.date()),
            )
            await conn.execute(
                """
                INSERT INTO public.schedule_blocks (
                    block_id,character_id,block_key,wake_date,start_at,end_at,valid_from,data,
                    detail_status,detail_text,actual_summary
                ) VALUES (%s,%s,'legacy-clean',%s,%s,%s,%s,%s,'ready',%s,'看完一章。')
                """,
                (
                    clean_id,
                    char,
                    clean_start.date(),
                    clean_start,
                    clean_start + timedelta(hours=1),
                    clean_start,
                    Jsonb(clean_block),
                    clean_detail,
                ),
            )
            await conn.execute(
                """
                INSERT INTO public.world_jobs (
                    job_id,character_id,kind,dedupe_key,status,due_world_time,created_world_time,
                    payload,result,finished_world_time,applied_world_time
                ) VALUES (gen_random_uuid(),%s,'schedule','legacy-clean','applied',%s,%s,%s,%s,%s,%s)
                """,
                (
                    char,
                    clean_start,
                    clean_start,
                    Jsonb({"blocks": [clean_block]}),
                    Jsonb({"blocks": [clean_block]}),
                    clean_start,
                    clean_start,
                ),
            )
            await conn.execute(
                """
                WITH sent AS (
                    UPDATE public.outbox SET content = %s,
                        planned_world_time = %s, sent_world_time = %s, send_started_world_time = %s
                    WHERE character_id = %s AND status = 'sent'
                    RETURNING character_id, outbox_id, sent_world_time
                ), updated AS (
                    UPDATE public.messages m SET content = %s, sent_world_time = s.sent_world_time,
                        received_world_time = s.sent_world_time
                    FROM sent s WHERE m.character_id = s.character_id AND m.outbox_id = s.outbox_id
                )
                INSERT INTO public.world_anchors (
                    character_id, block_id, outbox_id, state_kind, state_value, state_verb,
                    sent_world_time
                )
                SELECT character_id, %s, outbox_id, 'location', %s, '在', sent_world_time FROM sent
                """,
                (
                    f"我在{anchor}",
                    wake + timedelta(hours=2),
                    wake + timedelta(hours=2),
                    wake + timedelta(hours=2),
                    char,
                    f"我在{anchor}",
                    closed_id,
                    anchor,
                ),
            )
        await conn.execute(
            """
            INSERT INTO public.alarms (
                alarm_id, character_id, kind, dedupe_key, due_world_time, created_world_time,
                status, payload, fired_world_time
            ) VALUES (%s,%s,'plan_day',%s,%s,%s,%s,%s,%s)
            """,
            (
                alarm,
                char,
                f"plan_day:{wake.date()}",
                wake,
                wake - timedelta(seconds=1),
                "fired" if applied else "pending",
                Jsonb({"core": not applied}),
                wake if applied else None,
            ),
        )
        await conn.execute(
            """
            INSERT INTO public.world_jobs (
                job_id,character_id,kind,dedupe_key,status,alarm_id,due_world_time,
                created_world_time,payload,result,finished_world_time,applied_world_time
            ) VALUES (%s,%s,'schedule',%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """,
            (
                job,
                char,
                f"plan_day:{wake.date()}",
                "applied" if applied else legacy_status,
                alarm,
                wake,
                wake - timedelta(seconds=1),
                Jsonb({"blocks": old_blocks}),
                Jsonb({"blocks": old_blocks}) if applied or legacy_status == "done" else None,
                wake if applied or legacy_status == "done" else None,
                wake if applied else None,
            ),
        )
    async with connect(db.config) as conn:
        assert await migrate(conn) == (7, 8)
        assert await migration_status(conn) == (8, 8)
        assert await (
            await conn.execute(
                """
                SELECT (SELECT count(*) FROM public.memory_jobs),
                    (SELECT count(*) FROM public.memory_self_notes),
                    (SELECT count(consolidate_notes) FROM public.world_days)
                """
            )
        ).fetchone() == (int(applied), 0, 0)
        if applied:
            persisted = await (
                await conn.execute(
                    """
                    SELECT data, detail_text, actual_summary FROM public.schedule_blocks
                    WHERE character_id = %s AND block_key IN (%s, %s) ORDER BY start_at
                    """,
                    (char, closed.key, active.key),
                )
            ).fetchall()
            assert len(persisted) == 2
            for data, detail, summary in persisted:
                assert data["location_changes"] == []
                assert all(
                    value not in dumps((data, detail, summary), ensure_ascii=False)
                    for value in (secret, location, anchor)
                )
            assert await (
                await conn.execute(
                    """
                    SELECT b.actual_summary, e.text, e.visibility_scope, e.embedding IS NULL,
                        e.consolidated_at
                    FROM public.schedule_blocks b JOIN public.memory_episodes e
                      ON e.character_id = b.character_id
                        AND e.source_effect_key = 'block:' || b.block_id::text
                    WHERE b.block_id = %s
                    """,
                    (closed_id,),
                )
            ).fetchone() == (
                "在未记录地点做点自己的事。",
                "在未记录地点做点自己的事。",
                "self",
                True,
                None,
            )
            assert await (
                await conn.execute(
                    "SELECT data, detail_text, actual_summary FROM public.schedule_blocks WHERE block_id=%s",
                    (clean_id,),
                )
            ).fetchone() == (clean_block, clean_detail, "看完一章。")
            assert await (
                await conn.execute(
                    "SELECT status,result,input_snapshot,finished_world_time FROM public.thoughts WHERE thought_id=%s",
                    (stale_thought,),
                )
            ).fetchone() == ("queued", None, None, start)
            assert await (
                await conn.execute(
                    "SELECT state_value FROM public.world_anchors WHERE block_id = %s",
                    (closed_id,),
                )
            ).fetchall() == [(anchor,)]
            assert (
                await render_block_anchors(
                    conn, char, closed_id, scene="private", members=frozenset({peer})
                )
                == f"10:00 在{anchor}"
            )
            assert (
                await render_block_anchors(
                    conn, char, closed_id, scene="private", members=frozenset({uuid4()})
                )
                is None
            )
            assert await (
                await conn.execute(
                    """
                    SELECT payload, result FROM public.world_jobs WHERE job_id = %s
                    """,
                    (job,),
                )
            ).fetchone() == (
                {"legacy_schedule_sanitized": True},
                {"legacy_schedule_sanitized": True},
            )

    class InspectProvider(FakeProvider):
        def has_script(self, route: str | None, purpose: str | None) -> bool:
            return (route, purpose) == ("schedule", "schedule") or super().has_script(
                route, purpose
            )

        async def complete(self, request: Request) -> Response:
            if request.purpose == "schedule":
                self.requests.append(request)
                content = request.messages[1]["content"]
                assert isinstance(content, str)
                data = loads(content)
                assert all(value not in content for value in (secret, location, anchor))
                assert any(block["title"] == "处理私事" for block in data["blocks"])
                return Response(dumps({"blocks": data["blocks"]}, ensure_ascii=False), "stop")
            return await super().complete(request)

    providers: list[InspectProvider] = []
    safe_reply = "正在吃饭呢"

    def make_provider(clock: Clock) -> InspectProvider:
        response = (
            Response(
                dumps(
                    {
                        "reply": "now",
                        "inner_thought": "说说当前的安排",
                        "messages": [{"key": "m1", "text": safe_reply}],
                    },
                    ensure_ascii=False,
                ),
                "stop",
            )
            if applied
            else Response('{"reply":"seen_no_reply","inner_thought":"知道了"}', "stop")
        )
        provider = InspectProvider(clock, [response])
        providers.append(provider)
        return provider

    zero = DurationRange(minimum=0, maximum=0)
    config = db.config.model_copy(
        update={
            "runtime": db.config.runtime.model_copy(
                update={
                    "free_glance_seconds": zero,
                    "class_glance_seconds": zero,
                    "read_quiet_seconds": 0,
                    "thinking_seconds": zero,
                    "typing_jitter_seconds": 0.0,
                }
            )
        }
    )
    await switch_mode(config, "normal")
    life = await start_runtime(config, provider_factory=make_provider)
    try:
        assert isinstance(life.clock, SimClock)
        await life.clock.advance_to((start if applied else wake) + timedelta(seconds=10))
        async with connect(config) as conn:
            scheduled = await (
                await conn.execute(
                    """
                    SELECT start_at, visibility_scope, data->>'title', data->>'location'
                    FROM public.schedule_blocks
                WHERE data->>'intention_key' = 'legacy-plan' AND NOT provisional
                  AND superseded_at IS NULL
                """
                )
            ).fetchone()
        assert scheduled is not None and scheduled[1:] == ("audience", secret, location)
        if applied:
            await life.clock.advance_to(start + timedelta(seconds=30))
            async with connect(config) as conn:
                assert await (
                    await conn.execute(
                        """
                        SELECT content FROM public.cli_sim_deliveries
                        WHERE channel_conversation_key='乙' AND kind='message'
                        """
                    )
                ).fetchall() == [(safe_reply,)]
        else:
            await life.clock.advance_to(scheduled[0] + timedelta(seconds=10))
            life.submit(Inbound("乙", "今天有什么安排？"))
            await life.clock.advance(timedelta(seconds=10))
        requests = providers[0].requests
        assert [request.purpose for request in requests] == (
            ["chat"] if applied else ["schedule", "chat"]
        )
        [chat_request] = [request for request in requests if request.purpose == "chat"]
        content = dumps(chat_request.messages, ensure_ascii=False)
        assert all(value not in content for value in (secret, location, anchor))
        assert ("吃饭" if applied else "处理私事") in content
        async with connect(config) as conn:
            assert await (
                await conn.execute(
                    "SELECT status,payload->>'schedule_privacy_version',result->>'schedule_privacy_version' "
                    "FROM public.world_jobs WHERE job_id=%s",
                    (job,),
                )
            ).fetchone() == (("applied", None, None) if applied else ("applied", "1", "1"))
    finally:
        await life.stop()
