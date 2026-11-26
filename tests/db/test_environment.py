from datetime import datetime

import pytest
from psycopg import sql

from human.config import Config
from human.core.environment import Environment
from human.core.errors import (
    ClockMismatch,
    ConfigError,
    DatabaseNotInitialized,
    DatabaseUnavailable,
    EnvironmentMismatch,
    HumanError,
    SuperuserNotAllowed,
)
from human.startup import check
from human.store.db import connect, connect_admin
from human.store.provision import clean_test_databases, create_database


async def _check_startup(config: Config) -> None:
    async with check(config):
        pass


@pytest.mark.asyncio
async def test_provision_creates_paused_character_and_one_world_event(
    sandbox_database: Config,
) -> None:
    async with connect(sandbox_database) as conn:
        assert await (
            await conn.execute("SELECT environment, clock_mode FROM public.instance_identity")
        ).fetchall() == [("sandbox", "sim")]
        assert await (
            await conn.execute(
                """
                SELECT c.slug, c.display_name, s.mode, s.last_heartbeat_at, s.life_progress_at
                FROM public.characters c
                JOIN public.character_state s ON s.character_id = c.id
                """
            )
        ).fetchall() == [
            (
                "jiang-haiyi",
                "姜海怡",
                "paused",
                None,
                datetime.fromisoformat("2026-11-26T08:00:00+08:00"),
            )
        ]
        assert await (
            await conn.execute(
                """
                SELECT e.event_type, e.world_time
                FROM public.domain_events e JOIN public.characters c ON c.id = e.character_id
                WHERE c.slug = %s
                """,
                (sandbox_database.character,),
            )
        ).fetchall() == [("system.db_created", sandbox_database.clock.start)]
        assert await (
            await conn.execute(
                "SELECT extname FROM pg_catalog.pg_extension WHERE extname = 'vector'"
            )
        ).fetchone() == ("vector",)

    with pytest.raises(HumanError, match="数据库已存在"):
        await create_database(sandbox_database)
    await _check_startup(sandbox_database)


@pytest.mark.asyncio
async def test_cross_environment_access_is_rejected(database_factory) -> None:
    rehearsal = (await database_factory(Environment.REHEARSAL)).config
    production = (await database_factory(Environment.PRODUCTION)).config

    wrong_database = rehearsal.model_copy(
        update={
            "database": rehearsal.database.model_copy(update={"name": production.database.name})
        }
    )
    with pytest.raises(DatabaseUnavailable, match="这个账号不能连这个库，可能连错了环境"):
        await _check_startup(wrong_database)

    wrong_environment = production.model_copy(update={"environment": rehearsal.environment})
    with pytest.raises(EnvironmentMismatch):
        await _check_startup(wrong_environment)
    await _check_startup(production)

    with pytest.raises(ConfigError, match="--confirm-production"):
        await create_database(production)


@pytest.mark.asyncio
async def test_startup_rejects_uninitialized_database_and_legacy_clock_drift(
    database_factory,
) -> None:
    config = (await database_factory(Environment.REHEARSAL, initialize=False)).config
    with pytest.raises(DatabaseNotInitialized):
        await _check_startup(config)

    # Simulate a legacy identity without today's CHECK to isolate the clock guard.
    async with connect(config) as conn:
        await conn.execute(
            "CREATE TABLE public.instance_identity (singleton bool, environment text, clock_mode text)"
        )
        await conn.execute("INSERT INTO public.instance_identity VALUES (true, 'rehearsal', 'sim')")
    with pytest.raises(ClockMismatch):
        await _check_startup(config)


@pytest.mark.asyncio
async def test_startup_rejects_superuser_before_reading_identity(empty_database: Config) -> None:
    role = sql.Identifier(empty_database.database.user)
    async with connect_admin(empty_database.database) as admin:
        await admin.execute(sql.SQL("ALTER ROLE {} SUPERUSER").format(role))
        try:
            with pytest.raises(SuperuserNotAllowed):
                await _check_startup(empty_database)
        finally:
            await admin.execute(sql.SQL("ALTER ROLE {} NOSUPERUSER").format(role))


@pytest.mark.asyncio
async def test_cleanup_refuses_to_drop_databases_during_tests(empty_database: Config) -> None:
    with pytest.raises(HumanError, match="数据库测试正在运行"):
        await clean_test_databases(empty_database.database)
    async with connect(empty_database) as conn:
        assert await (await conn.execute("SELECT 1")).fetchone() == (1,)
