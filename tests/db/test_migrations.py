import asyncio
from importlib.resources import files
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from psycopg import AsyncConnection, sql
from psycopg.errors import FeatureNotSupported, ObjectNotInPrerequisiteState, UniqueViolation
from psycopg.rows import TupleRow

from human import startup
from human.config import Config
from human.core.errors import MigrationError
from human.core.events import EventType
from human.core.ids import new_span_id, new_trace_id
from human.store.db import connect
from human.store.events import append_event
from human.store.migrate import initialize_schema, migrate, migration_status


@pytest.mark.asyncio
async def test_migration_creates_schema_and_rerun_preserves_ledger(empty_database: Config) -> None:
    async with connect(empty_database) as conn:
        applied, total = await migration_status(conn)
        assert applied == 0
        assert await migrate(conn) == (1, 2, 3, 4, 5, 6, 7, 8)

        tables = await conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
        assert {
            "accounts",
            "alarms",
            "batches",
            "character_state",
            "character_mood_states",
            "characters",
            "cli_sim_deliveries",
            "conversations",
            "decision_records",
            "domain_events",
            "instance_identity",
            "llm_call_payloads",
            "llm_calls",
            "mailbox",
            "messages",
            "message_offense_verdicts",
            "outbox",
            "pending_consolidations",
            "people",
            "promise_message_sources",
            "promise_requeue_rounds",
            "promise_sources",
            "promise_update_evidences",
            "promises",
            "proactive_impulses",
            "relationships",
            "relationship_imprints",
            "reservations",
            "schema_migrations",
            "self_facts",
            "social_alarms",
            "social_jobs",
            "thoughts",
        } <= {name for (name,) in await tables.fetchall()}
        assert await (
            await conn.execute(
                "SELECT to_regclass('public.memory_jobs_consolidate_in_flight') IS NOT NULL"
            )
        ).fetchone() == (True,)
        before = await (await conn.execute("SELECT * FROM public.schema_migrations")).fetchall()
        assert await migrate(conn) == ()
        assert await migration_status(conn) == (total, total)
        after = await (await conn.execute("SELECT * FROM public.schema_migrations")).fetchall()
        assert before == after


@pytest.mark.asyncio
async def test_llm_migrations_preserve_existing_calls_and_create_nullable_runner_id(
    empty_database: Config, tmp_path: Path
) -> None:
    migrations = files("human").joinpath("store", "migrations")
    (tmp_path / "0001_init.sql").write_bytes(migrations.joinpath("0001_init.sql").read_bytes())
    character_id, legacy_id, fresh_id = uuid4(), uuid4(), uuid4()
    async with connect(empty_database) as conn:
        assert await migrate(conn, directory=tmp_path) == (1,)
        await conn.execute(
            "INSERT INTO public.characters (id, slug, display_name) VALUES (%s, 'test', '测试')",
            (character_id,),
        )
        await conn.execute(
            """
            INSERT INTO public.llm_calls (
                call_id, character_id, trace_id, span_id, route, provider, model,
                status, started_at, world_time, cost, currency
            ) VALUES (%s, %s, 'trace', 'span', 'chat', 'opendesign', 'legacy',
                      'ok', now(), now(), 1.5, 'CNY')
            """,
            (legacy_id, character_id),
        )
        second = "0002_llm_ledger.sql"
        (tmp_path / second).write_bytes(migrations.joinpath(second).read_bytes())
        assert await migrate(conn, directory=tmp_path) == (2,)
        assert await (
            await conn.execute(
                "SELECT status, cost, reserved_cost, finish_reason, cost_source "
                "FROM public.llm_calls WHERE call_id = %s",
                (legacy_id,),
            )
        ).fetchone() == ("ok", 1.5, None, None, None)
        assert await (
            await conn.execute(
                """
                INSERT INTO public.llm_calls (
                    call_id, character_id, trace_id, span_id, route, provider, model,
                    status, world_time, reserved_cost
                ) VALUES (%s, %s, 'trace', 'span', 'chat', 'opendesign', 'new',
                          'abandoned', now(), 0.05)
                RETURNING started_at = world_time, status
                """,
                (fresh_id, character_id),
            )
        ).fetchone() == (True, "abandoned")
        assert await migrate(conn) == (3, 4, 5, 6, 7, 8)
        assert await (
            await conn.execute("SELECT status, runner_id FROM public.llm_calls ORDER BY status")
        ).fetchall() == [("abandoned", None), ("ok", None)]


@pytest.mark.asyncio
async def test_private_chat_schema_fences_mailbox_and_thoughts(sandbox_database: Config) -> None:
    async with startup.check(sandbox_database) as conn:
        character_id, _, world_time, _ = await startup.character_state(
            conn, sandbox_database.character
        )
        person_id = uuid4()
        await conn.execute(
            "INSERT INTO public.people (person_id, character_id, display_name) VALUES (%s, %s, '同学')",
            (person_id, character_id),
        )
        first, second = uuid4(), uuid4()
        for conversation in (first, second):
            await conn.execute(
                """
                INSERT INTO public.conversations (
                    conversation_id, character_id, channel, self_account,
                    channel_conversation_key, kind, peer_person_id
                ) VALUES (%s, %s, 'cli_sim', 'self', %s, 'private', %s)
                """,
                (conversation, character_id, str(conversation), person_id),
            )

        async def mailbox(conversation: UUID, kind: str, ref: str) -> None:
            await conn.execute(
                """
                INSERT INTO public.mailbox (
                    mailbox_id, character_id, conversation_id, kind, ref, due_world_time, status
                ) VALUES (%s, %s, %s, %s, %s, %s, 'pending')
                """,
                (uuid4(), character_id, conversation, kind, ref, world_time),
            )

        async def thought(conversation: UUID, ref: str, status: str) -> None:
            await conn.execute(
                """
                INSERT INTO public.thoughts (
                    thought_id, character_id, conversation_id, trigger_kind, trigger_ref,
                    based_on_version, read_watermark_seq, read_world_time, trace_id, status
                ) VALUES (%s, %s, %s, 'read', %s, 1, 1, %s, 'trace', %s)
                """,
                (uuid4(), character_id, conversation, ref, world_time, status),
            )

        await mailbox(first, "read", "1")
        with pytest.raises(UniqueViolation, match="mailbox_one_pending_read"):
            await mailbox(first, "read", "2")
        await mailbox(second, "read", "1")
        await conn.execute(
            "UPDATE public.mailbox SET status = 'superseded' WHERE conversation_id = %s", (first,)
        )
        await mailbox(first, "read", "2")

        await thought(first, "1", "running")
        await thought(second, "1", "running")
        with pytest.raises(UniqueViolation, match="thoughts_one_running"):
            await thought(first, "2", "running")
        await thought(first, "2", "queued")
        with pytest.raises(UniqueViolation):
            await thought(first, "1", "queued")

        thought_ref = str(uuid4())
        await mailbox(first, "thought_done", thought_ref)
        await conn.execute(
            "UPDATE public.mailbox SET status = 'done' WHERE ref = %s", (thought_ref,)
        )
        with pytest.raises(UniqueViolation, match="mailbox_unique_item"):
            await mailbox(first, "thought_done", thought_ref)


@pytest.mark.asyncio
async def test_concurrent_migrations_apply_once(empty_database: Config, tmp_path: Path) -> None:
    (tmp_path / "0001_init.sql").write_text("CREATE TABLE public.new_table (id integer);")
    async with connect(empty_database) as first, connect(empty_database) as second:
        results = await asyncio.gather(
            migrate(first, directory=tmp_path), migrate(second, directory=tmp_path)
        )
        assert sorted(results) == [(), (1,)]


@pytest.mark.asyncio
async def test_checksum_mismatch_blocks_new_migrations(
    empty_database: Config, tmp_path: Path
) -> None:
    initial = files("human").joinpath("store", "migrations", "0001_init.sql").read_bytes()
    path = tmp_path / "0001_init.sql"
    path.write_bytes(initial)

    async with connect(empty_database) as conn:
        assert await migrate(conn, directory=tmp_path) == (1,)
        path.write_bytes(initial + b"\n-- changed after application\n")
        (tmp_path / "0002_new.sql").write_text("CREATE TABLE public.new_table (id integer);")
        with pytest.raises(MigrationError, match="0001_init.sql.*校验和"):
            await migrate(conn, directory=tmp_path)
        assert await (await conn.execute("SELECT to_regclass('public.new_table')")).fetchone() == (
            None,
        )
        assert await (
            await conn.execute("SELECT version FROM public.schema_migrations")
        ).fetchall() == [(1,)]


@pytest.mark.asyncio
async def test_older_pending_version_blocks_all_migrations(
    empty_database: Config, tmp_path: Path
) -> None:
    (tmp_path / "0001_first.sql").write_text("CREATE TABLE public.first_table (id integer);")
    (tmp_path / "0003_third.sql").write_text("CREATE TABLE public.third_table (id integer);")
    async with connect(empty_database) as conn:
        assert await migrate(conn, directory=tmp_path) == (1, 3)
        (tmp_path / "0002_backfilled.sql").write_text(
            "CREATE TABLE public.backfilled_table (id integer);"
        )
        (tmp_path / "0004_new.sql").write_text("CREATE TABLE public.new_table (id integer);")

        message = "0002_backfilled.sql.*0003.*新编号"
        with pytest.raises(MigrationError, match=message):
            await migrate(conn, directory=tmp_path)
        with pytest.raises(MigrationError, match=message):
            await migration_status(conn, directory=tmp_path)
        assert await (
            await conn.execute(
                "SELECT to_regclass('public.backfilled_table'), to_regclass('public.new_table')"
            )
        ).fetchone() == (None, None)
        assert await (
            await conn.execute("SELECT version FROM public.schema_migrations ORDER BY version")
        ).fetchall() == [(1,), (3,)]


@pytest.mark.asyncio
async def test_failed_migration_rolls_back_only_its_own_file(
    empty_database: Config, tmp_path: Path
) -> None:
    (tmp_path / "0001_first.sql").write_text("CREATE TABLE public.first_table (id integer);")
    broken = tmp_path / "0002_second.sql"
    script = "CREATE TABLE public.second_table (id integer);"
    broken.write_text(script + " SELECT 1 / 0;")

    async with connect(empty_database) as conn:
        with pytest.raises(MigrationError, match="0002_second.sql"):
            await migrate(conn, directory=tmp_path)
        assert await migration_status(conn, directory=tmp_path) == (1, 2)
        exists = await conn.execute(
            "SELECT to_regclass('public.first_table') IS NOT NULL, "
            "to_regclass('public.second_table') IS NOT NULL"
        )
        assert await exists.fetchone() == (True, False)

        broken.write_text(script)
        assert await migrate(conn, directory=tmp_path) == (2,)
        assert await migration_status(conn, directory=tmp_path) == (2, 2)


@pytest.mark.asyncio
async def test_schema_initialization_rolls_back_all_migrations(
    empty_database: Config, tmp_path: Path
) -> None:
    (tmp_path / "0001_first.sql").write_text("CREATE TABLE public.first_table (id integer);")
    (tmp_path / "0002_second.sql").write_text("SELECT 1 / 0;")

    async with connect(empty_database) as conn:
        with pytest.raises(MigrationError, match="0002_second.sql"):
            async with conn.transaction():
                await initialize_schema(conn, directory=tmp_path)
        assert await (
            await conn.execute(
                "SELECT to_regclass('public.first_table'), to_regclass('public.schema_migrations')"
            )
        ).fetchone() == (None, None)


@pytest.mark.asyncio
async def test_migration_hook_failure_leaves_file_pending(
    empty_database: Config, tmp_path: Path
) -> None:
    (tmp_path / "0001_new.sql").write_text("CREATE TABLE public.new_table (id integer);")

    async def failing_hook(conn: AsyncConnection[TupleRow], version: int) -> None:
        await conn.execute("INSERT INTO public.new_table VALUES (%s)", (version,))
        await conn.execute("SELECT 1 / 0")

    async with connect(empty_database) as conn:
        with pytest.raises(MigrationError, match="0001_new.sql"):
            await migrate(conn, directory=tmp_path, on_applied=failing_hook)
        assert await migration_status(conn, directory=tmp_path) == (0, 1)
        table = await conn.execute("SELECT to_regclass('public.new_table')")
        assert await table.fetchone() == (None,)
        assert await migrate(conn, directory=tmp_path) == (1,)


@pytest.mark.asyncio
async def test_history_tables_reject_updates_deletes_and_truncation(
    sandbox_database: Config,
) -> None:
    async with connect(sandbox_database) as conn:
        await conn.execute(
            """
            INSERT INTO public.decision_records (
                decision_id, character_id, trace_id, world_time, trigger_kind,
                input_snapshot, decision, persona_version, prompt_version, params_version
            )
            SELECT %s, character_id, %s, life_progress_at, 'manual', '{}', '{}', '1', '1', '1'
            FROM public.character_state
            """,
            (uuid4(), new_trace_id()),
        )
        for table, column in (
            ("instance_identity", "singleton"),
            ("domain_events", "actor"),
            ("decision_records", "trigger_kind"),
        ):
            table_name = sql.Identifier("public", table)
            key = sql.Identifier(column)
            statements = (
                sql.SQL("UPDATE {} SET {} = {}").format(table_name, key, key),
                sql.SQL("DELETE FROM {}").format(table_name),
                sql.SQL("TRUNCATE {} CASCADE").format(table_name),
            )
            for statement in statements:
                with pytest.raises(ObjectNotInPrerequisiteState, match="只允许追加记录"):
                    await conn.execute(statement)
        with pytest.raises(FeatureNotSupported, match="referenced in a foreign key"):
            await conn.execute("TRUNCATE public.decision_records")


@pytest.mark.asyncio
async def test_event_shares_state_transaction(sandbox_database: Config) -> None:
    async with connect(sandbox_database) as conn:
        cursor = await conn.execute(
            "SELECT character_id, life_progress_at FROM public.character_state"
        )
        state = await cursor.fetchone()
        assert state is not None
        character_id, world_time = state
        subject, trace_id, span_id = uuid4(), new_trace_id(), new_span_id()

        async with conn.transaction(force_rollback=True):
            await conn.execute(
                "UPDATE public.character_state SET mode = 'normal' WHERE character_id = %s",
                (character_id,),
            )
            seq, event_id = await append_event(
                conn,
                character_id=character_id,
                event_type=EventType.MIGRATED,
                world_time=world_time,
                actor="test",
                subjects=(subject,),
                payload={"version": 2},
                trace_id=trace_id,
                span_id=span_id,
            )
            event = await conn.execute(
                "SELECT seq, world_time, event_type, subjects, payload, trace_id, span_id "
                "FROM public.domain_events WHERE event_id = %s",
                (event_id,),
            )
            assert await event.fetchone() == (
                seq,
                world_time,
                "system.migrated",
                [subject],
                {"version": 2},
                trace_id,
                span_id,
            )

        mode = await conn.execute(
            "SELECT mode FROM public.character_state WHERE character_id = %s", (character_id,)
        )
        assert await mode.fetchone() == ("paused",)
        rolled_back = await conn.execute(
            "SELECT event_id FROM public.domain_events WHERE event_id = %s", (event_id,)
        )
        assert await rolled_back.fetchone() is None
