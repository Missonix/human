from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from functools import partial
from importlib.resources import files
from pathlib import Path

import pytest
from conftest import DatabaseFactory
from psycopg.errors import ForeignKeyViolation
from typer.testing import CliRunner, Result

import human.cli.main as cli
from human.config import Config, load_config
from human.core.clock import TZ, SimClock
from human.core.errors import ConfigError
from human.core.ids import new_id
from human.llm.provider import FakeProvider
from human.runtime.life import start_runtime
from human.store import world
from human.store.db import connect
from human.store.migrate import migrate
from human.store.world_commitments import render_block_anchors
from human.world.schedule import ScheduleBlock

pytestmark = pytest.mark.asyncio


def _at(value: str) -> datetime:
    return datetime.fromisoformat(value).replace(tzinfo=TZ)


def _invoke(*args: str) -> Result:
    # Typer starts its own event loop, while the database fixture already has one.
    with ThreadPoolExecutor(max_workers=1) as worker:
        return worker.submit(CliRunner().invoke, cli.app, list(args)).result()


@pytest.fixture(autouse=True)
def _test_cli_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "load_config", partial(load_config, read_dotenv=False, for_test=True))


async def test_as_of_seed_persists_body_at_origin_and_through_the_current_day(
    database_factory: DatabaseFactory,
) -> None:
    cutoff = _at("2026-12-11T15:29")
    db = await database_factory(as_of=cutoff)
    pack = db.config.character_pack
    wake = _at("2026-12-11T10:00")
    meal = _at("2026-12-11T13:30")
    async with connect(db.config) as conn:
        (row,) = await (await conn.execute("SELECT id FROM public.characters")).fetchall()
        character_id = row[0]
        assert await (
            await conn.execute(
                "SELECT min(effective_at), max(effective_at) FROM public.body_states"
            )
        ).fetchone() == (pack.origin_at, cutoff)
        assert (await world.body_at(conn, character_id, pack, pack.origin_at)).last_wake_at is None
        before_wake = await world.body_at(conn, character_id, pack, wake - timedelta(seconds=1))
        assert before_wake.last_wake_at is not None and before_wake.last_wake_at < wake
        at_wake = await world.body_at(conn, character_id, pack, wake)
        assert at_wake.last_wake_at == wake and at_wake.last_meal_at < wake
        at_meal = await world.body_at(conn, character_id, pack, meal)
        assert at_meal.last_meal_at == meal and at_meal.hunger == 0
        for at in (cutoff, cutoff + timedelta(minutes=1)):
            assert (await world.body_at(conn, character_id, pack, at)).last_meal_at == meal
        with pytest.raises(ConfigError, match="查询时间早于已保存的最早身体状态"):
            await world.body_at(conn, character_id, pack, pack.origin_at - timedelta(seconds=1))


async def test_published_as_of_snapshot_and_read_only_timeline(
    database_factory: DatabaseFactory,
) -> None:
    cutoff = _at("2027-02-21T08:00")
    test_db = await database_factory(as_of=cutoff)
    config = test_db.config
    async with connect(config) as conn:
        assert await (
            await conn.execute(
                """
                SELECT mode, life_progress_at, world_progress_at, world_seed, world_rules_version,
                       world_data_version, (SELECT count(*) FROM public.alarms WHERE status = 'pending')
                FROM public.character_state
                """
            )
        ).fetchone() == (
            "paused",
            cutoff,
            cutoff,
            42,
            "m3-v1",
            config.character_pack.data_version,
            1,
        )
        assert await (
            await conn.execute(
                """
                SELECT start_at, end_at, data->>'phone_availability'
                FROM public.schedule_blocks WHERE data->>'event_key' = 'cet6_exam'
                """
            )
        ).fetchone() == (_at("2026-12-12T15:00"), _at("2026-12-12T17:25"), "unavailable")
        await conn.execute(
            """
            INSERT INTO public.alarms (
                alarm_id, character_id, kind, due_world_time, dedupe_key, created_world_time,
                status, cancelled_world_time, cancelled_reason
            ) SELECT %s, id, 'block_end', %s, 'test:cancelled', %s, 'cancelled', %s, 'rescheduled'
              FROM public.characters
            """,
            (
                new_id(),
                _at("2026-12-12T15:10"),
                _at("2026-12-12T14:59"),
                _at("2026-12-12T15:01"),
            ),
        )
    before = await _snapshot_counts(config)
    args = ("timeline", "--config", str(test_db.path))
    at_exam = _invoke(*args, "--date", "2026-12-12T15:00:00+08:00")
    assert at_exam.exit_code == 0, at_exam.output
    assert "模式：库内记录" in at_exam.output
    assert "cet6_attempts = 2" in at_exam.output
    assert "cet6_status = in_exam" in at_exam.output
    assert "cet6/exam_started" in at_exam.output
    assert "[test:cancelled]" in at_exam.output

    after_cancel = _invoke(*args, "--date", "2026-12-12T15:01:00+08:00")
    assert after_cancel.exit_code == 0, after_cancel.output
    assert "[test:cancelled]" not in after_cancel.output
    assert "下一个待执行闹钟：2026-12-12" in after_cancel.output

    after_exam = _invoke(*args, "--date", "2026-12-12T17:25:00+08:00")
    assert after_exam.exit_code == 0, after_exam.output
    assert "cet6_attempts = 3" in after_exam.output
    assert "[storyline:cet6:exam_completed]" in after_exam.output
    assert "cet6/exam_completed" in after_exam.output

    winter = _invoke(*args, "--date", "2027-01-18")
    assert winter.exit_code == 0, winter.output
    assert "residence = home" in winter.output
    assert "winter_home/at_home" in winter.output

    current = _invoke(*args)
    assert current.exit_code == 0, current.output
    assert "北京时间截点：2027-02-21 08:00:00+08:00" in current.output
    assert "winter_home/returned_to_campus" in current.output
    assert "semester = 大四下学期" in current.output
    assert "每日日程与事件" in current.output
    assert await _snapshot_counts(config) == before


async def _snapshot_counts(config: Config) -> tuple[object, ...] | None:
    async with connect(config) as conn:
        return await (
            await conn.execute(
                """
                SELECT (SELECT count(*) FROM public.domain_events),
                       (SELECT count(*) FROM public.alarms),
                       (SELECT count(*) FROM public.schedule_blocks),
                       (SELECT count(*) FROM public.world_events)
                """
            )
        ).fetchone()


async def test_timeline_fails_when_database_is_unavailable(
    database_factory: DatabaseFactory,
) -> None:
    missing = await database_factory(provision=False)
    result = _invoke("timeline", "--config", str(missing.path), "--date", "2026-12-13")
    assert result.exit_code != 0
    assert "无法连接数据库" in result.output or "数据库认证失败" in result.output
    assert "离线预览" not in result.output
    assert "cet6_attempts" not in result.output


async def test_timeline_reports_recorded_limit_even_if_life_time_advanced(
    database_factory: DatabaseFactory,
) -> None:
    cutoff = _at("2026-12-10T08:00")
    db = await database_factory(as_of=cutoff)
    async with connect(db.config) as conn:
        await conn.execute(
            "UPDATE public.character_state SET life_progress_at = %s",
            (_at("2026-12-14T08:00"),),
        )
    result = _invoke("timeline", "--config", str(db.path), "--date", "2026-12-13")
    assert result.exit_code != 0
    assert "2026-12-10T08:00:00+08:00" in result.output
    assert "--preview" in result.output and "模式：库内记录" not in result.output
    preview = _invoke("timeline", "--preview", "--date", "2026-12-13")
    assert preview.exit_code == 0, preview.output
    assert "cet6_attempts = 3" in preview.output


async def test_historical_timeline_shows_browse_reaction_when_applied(
    database_factory: DatabaseFactory,
) -> None:
    due = _at("2026-11-26T12:00")
    applied = due + timedelta(minutes=10)
    summary = "杭州城市夜校开了陶艺课，感觉挺有意思。"
    db = await database_factory(as_of=due)
    pack = db.config.character_pack
    async with connect(db.config) as conn:
        row = await (await conn.execute("SELECT id FROM public.characters")).fetchone()
        assert row is not None
        (character_id,) = row

        async with conn.transaction():
            await world.recover_jobs(conn, character_id, due)
            while await world.dispatch_world_alarm(conn, character_id, pack, due):
                pass
            browse = None
            while job := await world.claim_world_job(conn, character_id, due):
                if job.kind == "browse":
                    assert browse is None
                    browse = job
                else:
                    await world.finish_world_job(conn, job.job_id, {}, due)
            assert browse is not None
            while await world.apply_world_job(conn, character_id, pack, due):
                pass

        async with conn.transaction():
            await world.finish_world_job(conn, browse.job_id, {"summary": summary}, applied)
            assert await world.apply_world_job(conn, character_id, pack, applied)

    args = ("timeline", "--config", str(db.path), "--date")
    historical = _invoke(*args, (due + timedelta(minutes=5)).isoformat())
    assert historical.exit_code == 0, historical.output
    assert summary not in historical.output
    assert "12:00:00+08:00 browse [browse:2026-11-26]" in historical.output

    visible = _invoke(*args, applied.isoformat())
    assert visible.exit_code == 0, visible.output
    assert f"12:10 {summary}" in visible.output
    assert "[browse:2026-11-26]" not in visible.output


async def test_rejected_class_location_publishes_template_source(
    database_factory: DatabaseFactory,
) -> None:
    wake = _at("2026-11-26T08:00")
    db = await database_factory(as_of=wake - timedelta(seconds=1))
    pack = db.config.character_pack
    async with connect(db.config) as conn, conn.transaction():
        (character,) = await (await conn.execute("SELECT id FROM public.characters")).fetchall()
        character_id = character[0]
        await world.recover_jobs(conn, character_id, wake)
        while await world.dispatch_world_alarm(conn, character_id, pack, wake):
            pass
        while job := await world.claim_world_job(conn, character_id, wake):
            result: dict[str, object] = {}
            if job.kind == "schedule":
                blocks = [ScheduleBlock.model_validate(data) for data in job.payload["blocks"]]
                index = next(
                    index for index, block in enumerate(blocks) if block.kind == "hard_event"
                )
                blocks[index] = blocks[index].model_copy(update={"location": "图书馆"})
                result = {"blocks": [block.model_dump(mode="json") for block in blocks]}
            await world.finish_world_job(conn, job.job_id, result, wake)
            assert await world.apply_world_job(conn, character_id, pack, wake)
        rows = await (
            await conn.execute(
                """
                SELECT d.schedule_source, b.data->>'location'
                FROM public.world_days d JOIN public.schedule_blocks b USING (character_id, wake_date)
                WHERE d.wake_date = %s AND b.data->>'kind' = 'hard_event' AND NOT b.provisional
                """,
                (wake.date(),),
            )
        ).fetchall()
        assert rows == [("template", "教室")]


async def _create_legacy_history(config: Config, directory: Path, progress: datetime) -> None:
    directory.mkdir()
    versions = files("human").joinpath("store", "migrations")
    for file in versions.iterdir():
        if file.name.endswith(".sql") and file.name[:4] <= "0005":
            (directory / file.name).write_bytes(file.read_bytes())
    character_id = new_id()
    sent = progress.replace(hour=14)
    async with connect(config) as conn:
        assert await migrate(conn, directory=directory) == (1, 2, 3, 4, 5)
        await conn.execute(
            """
            INSERT INTO public.instance_identity (environment, clock_mode, created_by_version)
            VALUES ('sandbox', 'sim', 'legacy-test')
            """
        )
        await conn.execute(
            "INSERT INTO public.characters (id, slug, display_name) VALUES (%s, %s, '姜海怡')",
            (character_id, config.character),
        )
        await conn.execute(
            """
            INSERT INTO public.character_state (character_id, mode, life_progress_at)
            VALUES (%s, 'listen_only', %s)
            """,
            (character_id, progress),
        )
        await conn.execute(
            """
            WITH p AS (
                INSERT INTO public.people (person_id, character_id, display_name)
                VALUES (gen_random_uuid(), %s, '小周') RETURNING person_id, character_id
            ), c AS (
                INSERT INTO public.conversations (
                    conversation_id, character_id, channel, self_account, channel_conversation_key,
                    kind, peer_person_id
                ) SELECT gen_random_uuid(), character_id, 'cli_sim', 'jiang-haiyi', 'peer',
                         'private', person_id FROM p
                  RETURNING conversation_id, character_id, peer_person_id
            ), t AS (
                INSERT INTO public.thoughts (
                    thought_id, character_id, conversation_id, trigger_kind, trigger_ref,
                    based_on_version, read_watermark_seq, read_world_time, trace_id, status, result
                ) SELECT gen_random_uuid(), character_id, conversation_id,
                         'read', 'legacy', 1, 1, %s, 'legacy', 'done', '{}'
                  FROM c RETURNING thought_id, character_id, conversation_id, read_world_time
            ), d AS (
                INSERT INTO public.decision_records (
                    decision_id, character_id, trace_id, world_time, trigger_kind, conversation_id,
                    input_snapshot, decision, persona_version, prompt_version, params_version
                ) SELECT gen_random_uuid(), character_id, 'legacy', read_world_time, 'read',
                         conversation_id, '{}', '{}', 'legacy', 'legacy', 'legacy'
                  FROM t RETURNING decision_id, world_time
            ), b AS (
                INSERT INTO public.batches (
                    batch_id, character_id, conversation_id, thought_id,
                    based_on_version, started_version, status
                ) SELECT gen_random_uuid(), character_id, conversation_id, thought_id, 1, 1, 'sent'
                  FROM t RETURNING batch_id, character_id, conversation_id
            ), o AS (
                INSERT INTO public.outbox (
                    outbox_id, character_id, batch_id, seq_in_batch, source_message_key,
                    conversation_id, channel, content, typing_seconds, planned_world_time,
                    send_started_world_time, sent_world_time, status, decision_id, channel_receipt
                ) SELECT gen_random_uuid(), character_id, batch_id, 1, 'm1', conversation_id,
                         'cli_sim', '我在图书馆', 0, world_time, world_time, world_time, 'sent',
                         decision_id, 'legacy-receipt'
                  FROM b CROSS JOIN d
                  RETURNING outbox_id, character_id, batch_id, conversation_id, content, sent_world_time
            ), m AS (
                INSERT INTO public.messages (
                    message_id, character_id, conversation_id, direction, outbox_id,
                    content, sent_world_time, received_world_time
                ) SELECT gen_random_uuid(), character_id, conversation_id, 'outbound',
                         outbox_id, content, sent_world_time, sent_world_time FROM o
            ), r AS (
                INSERT INTO public.reservations (
                    reservation_id, character_id, batch_id, outbox_id, kind, payload, status
                ) SELECT gen_random_uuid(), character_id, batch_id, outbox_id, 'detail',
                         '{"text":"我在图书馆"}', 'committed' FROM o
                  RETURNING reservation_id, character_id
            ), f AS (
                INSERT INTO public.self_facts (
                    fact_id, character_id, text, source_reservation_id, committed_world_time
                ) SELECT gen_random_uuid(), character_id, '我在图书馆', reservation_id, %s FROM r
            )
            INSERT INTO public.promises (
                promise_id, character_id, conversation_id, person_id, topic, topic_key, when_text,
                due_world_time, status, dedupe_key
            ) SELECT gen_random_uuid(), character_id, conversation_id, peer_person_id,
                     '面试', '面试', '下周四', %s, 'pending', 'old-promise' FROM c
            """,
            (character_id, sent, sent, progress + timedelta(days=1)),
        )


async def test_migrate_then_world_init_preserves_legacy_history_and_mode(
    database_factory: DatabaseFactory, tmp_path: Path
) -> None:
    legacy = await database_factory(initialize=False)
    progress = _at("2026-12-10T22:00")
    await _create_legacy_history(legacy.config, tmp_path / "legacy-migrations", progress)
    migrate_cmd = _invoke("db", "migrate", "--config", str(legacy.path))
    assert migrate_cmd.exit_code == 0, migrate_cmd.output
    assert "已执行 3 项迁移" in migrate_cmd.output
    assert await _snapshot_counts(legacy.config) == (3, 0, 0, 0)
    missing_world = _invoke("timeline", "--config", str(legacy.path))
    assert missing_world.exit_code != 0
    assert "请先运行 humanctl world init" in missing_world.output

    args = ("world", "init", "--config", str(legacy.path))
    first = _invoke(*args)
    assert first.exit_code == 0, first.output
    assert "已初始化世界" in first.output
    count = await _snapshot_counts(legacy.config)
    second = _invoke(*args)
    assert second.exit_code == 0, second.output
    assert "世界已经初始化" in second.output
    assert await _snapshot_counts(legacy.config) == count
    async with connect(legacy.config) as conn:
        facts = await conn.execute(
            """
            SELECT a.character_id, a.block_id, c.peer_person_id, a.state_value,
                   s.mode, s.life_progress_at, s.world_progress_at, b.actual_summary,
                   a.sent_world_time, m.content, f.text, p.status, p.topic,
                   (SELECT count(*) FROM public.alarms WHERE status = 'pending')
            FROM public.character_state s
            JOIN public.world_anchors a USING (character_id)
            JOIN public.schedule_blocks b USING (block_id, character_id)
            JOIN public.messages m USING (character_id, outbox_id)
            JOIN public.self_facts f USING (character_id)
            JOIN public.promises p USING (character_id)
            JOIN public.conversations c
              ON c.character_id = m.character_id AND c.conversation_id = m.conversation_id
            """
        )
        [(character_id, block_id, peer_id, state_value, *history)] = await facts.fetchall()
        assert state_value == "图书馆"
        assert history == [
            "listen_only",
            progress,
            progress,
            "在教室通识选修课。",
            progress.replace(hour=14),
            "我在图书馆",
            "我在图书馆",
            "pending",
            "面试",
            1,
        ]
        assert (
            await render_block_anchors(
                conn, character_id, block_id, scene="private", members=frozenset({peer_id})
            )
            == "14:00 在图书馆"
        )
        assert (
            await render_block_anchors(
                conn, character_id, block_id, scene="private", members=frozenset({new_id()})
            )
            is None
        )


async def test_upgrade_recovers_a_legacy_lookup_that_finished_without_a_receipt(
    database_factory: DatabaseFactory, tmp_path: Path
) -> None:
    config = (await database_factory(initialize=False)).config
    progress = _at("2026-12-10T22:00")
    sent_at = progress - timedelta(minutes=2)
    lookup_due = progress - timedelta(minutes=1)
    outbox_id = new_id()
    await _create_legacy_history(config, tmp_path / "legacy-migrations", progress)
    async with connect(config) as conn, conn.transaction():
        await conn.execute(
            """
            WITH o AS (
                INSERT INTO public.outbox (
                    outbox_id, character_id, batch_id, seq_in_batch, source_message_key,
                    conversation_id, channel, content, typing_seconds, planned_world_time,
                    send_started_world_time, status, decision_id
                ) SELECT %s, character_id, batch_id, 2, 'm2', conversation_id, channel,
                         '我在医院', 0, %s, %s, 'unverified', decision_id FROM public.outbox
                  RETURNING outbox_id, character_id, batch_id, conversation_id
            ), r AS (
                INSERT INTO public.reservations (
                    reservation_id, character_id, batch_id, outbox_id, kind, payload, status
                ) SELECT gen_random_uuid(), character_id, batch_id, outbox_id, 'detail',
                         '{"text":"我在医院"}', 'reserved' FROM o
            )
            INSERT INTO public.mailbox (
                mailbox_id, character_id, conversation_id, kind, ref, due_world_time, status
            ) SELECT gen_random_uuid(), character_id, conversation_id,
                     'reconcile', outbox_id::text, %s, 'done' FROM o
            """,
            (outbox_id, sent_at, sent_at, lookup_due),
        )
        await conn.execute("UPDATE public.batches SET status = 'cancelled'")
        # The receipt appeared in the channel after the legacy lookup expired.
        [(receipt,)] = await (
            await conn.execute(
                """
                INSERT INTO public.cli_sim_deliveries (
                    character_id, self_account, channel_conversation_key, kind, content,
                    client_ref, delivered_world_time
                ) SELECT c.character_id, c.self_account, c.channel_conversation_key,
                         'message', o.content, o.outbox_id, %s
                  FROM public.outbox o JOIN public.conversations c USING (conversation_id)
                  WHERE o.outbox_id = %s
                  RETURNING sim_seq
                """,
                (sent_at, outbox_id),
            )
        ).fetchall()
    async with connect(config) as conn:
        assert await migrate(conn) == (6, 7, 8)
        [(character_id,)] = await (
            await conn.execute("SELECT id FROM public.characters")
        ).fetchall()
        async with conn.transaction():
            assert await world.initialize_world(conn, character_id, config.character_pack, 42)

    for _ in range(2):
        life = await start_runtime(config, provider_factory=lambda clock: FakeProvider(clock, []))
        try:
            assert isinstance(life.clock, SimClock)
            await life.clock.advance(timedelta(minutes=1))
            async with connect(config) as conn:
                assert await (
                    await conn.execute(
                        """
                        SELECT o.status, o.channel_receipt, o.sent_world_time, m.status,
                               m.reconcile_attempts, r.status, f.text, sent.received_world_time
                        FROM public.outbox o JOIN public.mailbox m ON m.ref = o.outbox_id::text
                        JOIN public.messages sent ON sent.outbox_id = o.outbox_id
                        JOIN public.reservations r ON r.outbox_id = o.outbox_id
                        JOIN public.self_facts f ON f.source_reservation_id = r.reservation_id
                        WHERE o.outbox_id = %s
                        """,
                        (outbox_id,),
                    )
                ).fetchall() == [
                    ("sent", str(receipt), sent_at, "done", 1, "committed", "我在医院", progress)
                ]
        finally:
            await life.stop()


async def test_world_jobs_and_anchors_require_references_from_the_same_character(
    database_factory: DatabaseFactory, tmp_path: Path
) -> None:
    legacy = await database_factory(initialize=False)
    progress = _at("2026-12-10T22:00")
    await _create_legacy_history(legacy.config, tmp_path / "legacy-migrations", progress)
    other_id = new_id()
    block_id = new_id()
    async with connect(legacy.config) as conn:
        assert await migrate(conn) == (6, 7, 8)
        (character,) = await (await conn.execute("SELECT id FROM public.characters")).fetchall()
        character_id = character[0]
        async with conn.transaction():
            assert await world.initialize_world(
                conn, character_id, legacy.config.character_pack, 42
            )
        await conn.execute(
            "INSERT INTO public.characters (id, slug, display_name) VALUES (%s, 'other', '另一个人')",
            (other_id,),
        )
        await conn.execute(
            "INSERT INTO public.world_days (character_id, wake_date) VALUES (%s, %s)",
            (other_id, progress.date()),
        )
        await conn.execute(
            """
            INSERT INTO public.schedule_blocks (
                block_id, character_id, block_key, wake_date, start_at, end_at, valid_from, data
            ) SELECT %s, %s, block_key, wake_date, start_at, end_at, valid_from, data
              FROM public.schedule_blocks WHERE character_id = %s AND wake_date = %s
              ORDER BY start_at LIMIT 1
            """,
            (block_id, other_id, character_id, progress.date()),
        )
        with pytest.raises(ForeignKeyViolation):
            await conn.execute(
                """
                INSERT INTO public.world_jobs (
                    job_id, character_id, kind, dedupe_key, status, alarm_id, due_world_time,
                    created_world_time, payload
                ) SELECT %s, %s, 'schedule', 'wrong-character', 'queued', alarm_id, due_world_time,
                         created_world_time, '{}'::jsonb FROM public.alarms
                  WHERE character_id = %s AND status = 'pending'
                """,
                (new_id(), other_id, character_id),
            )
        with pytest.raises(ForeignKeyViolation):
            await conn.execute(
                """
                INSERT INTO public.world_anchors (
                    character_id, block_id, outbox_id, state_kind, state_value, state_verb,
                    sent_world_time
                ) SELECT %s, %s, outbox_id, 'location', '食堂', '在', sent_world_time
                  FROM public.outbox WHERE character_id = %s
                """,
                (other_id, block_id, character_id),
            )


async def test_continuous_watermark_waits_for_an_earlier_running_summary(
    database_factory: DatabaseFactory,
) -> None:
    wake = _at("2026-11-26T08:00")
    noon = wake.replace(hour=12)
    later = wake.replace(hour=13, minute=40)
    db = await database_factory(as_of=wake)
    pack = db.config.character_pack
    async with connect(db.config) as conn:
        row = await (await conn.execute("SELECT id FROM public.characters")).fetchone()
        assert row is not None
        (character_id,) = row

        async with conn.transaction():
            await world.recover_jobs(conn, character_id, wake)
            while await world.dispatch_world_alarm(conn, character_id, pack, noon):
                pass
            first = await world.claim_world_job(conn, character_id, noon)
            assert first is not None and first.kind == "block_summary"
            assert first.payload["block"]["end_at"] == noon.isoformat()
            await world.update_world_progress(conn, character_id, noon)

        async with conn.transaction():
            while await world.dispatch_world_alarm(conn, character_id, pack, later):
                pass
            assert await world.world_progress(conn, character_id) == noon
            calendar = await conn.execute(
                """
                SELECT applied_world_time FROM public.world_effects
                WHERE effect_key = 'calendar:class:general_elective:2026-11-26'
                """
            )
            assert await calendar.fetchone() == (later.replace(minute=30),)

        async with conn.transaction():
            await world.finish_world_job(conn, first.job_id, {"summary": "整理明信片"}, later)
            while job := await world.claim_world_job(conn, character_id, later):
                await world.finish_world_job(conn, job.job_id, {}, later)
            while await world.apply_world_job(conn, character_id, pack, later):
                pass
            assert await world.world_progress(conn, character_id) == later
            finished = await conn.execute(
                """
                SELECT a.status, a.fired_world_time, b.actual_summary
                FROM public.world_jobs j
                JOIN public.alarms a USING (alarm_id)
                JOIN public.schedule_blocks b ON b.block_id = (j.payload->>'block_id')::uuid
                WHERE j.job_id = %s
                """,
                (first.job_id,),
            )
            assert await finished.fetchone() == ("fired", later, "整理明信片")


async def test_recovered_jobs_supply_the_wake_deadline_before_they_can_be_claimed(
    database_factory: DatabaseFactory,
) -> None:
    wake = _at("2026-11-26T08:00")
    progress = wake - timedelta(seconds=1)
    db = await database_factory(as_of=progress)
    pack = db.config.character_pack
    async with connect(db.config) as conn:
        row = await (await conn.execute("SELECT id FROM public.characters")).fetchone()
        assert row is not None
        (character_id,) = row

        async with conn.transaction():
            await world.recover_jobs(conn, character_id, progress)
            while await world.dispatch_world_alarm(conn, character_id, pack, wake):
                pass
            claimed = {}
            while job := await world.claim_world_job(conn, character_id, wake):
                claimed[job.kind] = job.job_id
            assert claimed.keys() == {"block_summary", "schedule"}
            assert await world.next_world_due(conn, character_id) is None
            assert await world.world_progress(conn, character_id) == progress

        async with conn.transaction():
            await world.recover_jobs(conn, character_id, progress)
            assert await world.claim_world_job(conn, character_id, progress) is None
            assert await world.next_world_due(conn, character_id) == wake
            reclaimed = {}
            while job := await world.claim_world_job(conn, character_id, wake):
                reclaimed[job.kind] = job.job_id
            assert reclaimed == claimed
            assert await world.next_world_due(conn, character_id) is None
