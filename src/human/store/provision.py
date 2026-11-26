"""Provision one isolated environment, or remove expired test databases."""

from importlib.metadata import version

from psycopg import AsyncConnection, sql
from psycopg.rows import TupleRow

from human.config import Config, DatabaseConfig
from human.core.clock import Clock, RealClock, SimClock
from human.core.environment import ClockMode, Environment
from human.core.errors import ConfigError, HumanError
from human.core.events import EventType
from human.core.ids import new_id
from human.store.db import connect, connect_admin
from human.store.events import append_event
from human.store.migrate import migrate

TEST_PREFIX = "human_test_"
TEST_SUITE_LOCK = 0x48554D414E02
# Maintenance database session lock across role/database DDL, which cannot share a transaction.
_PROVISION_LOCK = 0x48554D414E01


async def _ensure_role(conn: AsyncConnection[TupleRow], config: Config) -> None:
    user = config.database.user
    role = await (
        await conn.execute(
            """
            SELECT rolcanlogin, rolsuper, rolcreatedb, rolcreaterole, rolreplication, rolbypassrls
            FROM pg_catalog.pg_roles WHERE rolname = %s
            """,
            (user,),
        )
    ).fetchone()
    if role is not None:
        if not role[0] or any(role[1:]):
            raise ConfigError("现有数据库账号缺少登录权限或权限过高。请使用独立的普通登录账号。")
        return

    password = config.require_database_password().get_secret_value()
    verifier = conn.pgconn.encrypt_password(
        password.encode(), user.encode(), b"scram-sha-256"
    ).decode()
    await conn.execute(
        sql.SQL("CREATE ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD {}").format(
            sql.Identifier(user), sql.Literal(verifier)
        )
    )


async def create_database(
    config: Config, *, confirm_production: bool = False, read_dotenv: bool = True
) -> None:
    if config.environment == Environment.PRODUCTION and not confirm_production:
        raise ConfigError("创建正式库需要显式传入 --confirm-production。")

    config.require_database_password()
    database = config.database
    target = sql.Identifier(database.name)
    owner = sql.Identifier(database.user)
    async with connect_admin(database, read_dotenv=read_dotenv) as admin:
        await admin.execute("SELECT pg_catalog.pg_advisory_lock(%s)", (_PROVISION_LOCK,))
        existing = await (
            await admin.execute(
                "SELECT 1 FROM pg_catalog.pg_database WHERE datname = %s", (database.name,)
            )
        ).fetchone()
        if existing is not None:
            raise HumanError("数据库已存在。请使用已有数据库或在配置中指定新的库名。")

        await _ensure_role(admin, config)
        await admin.execute(
            sql.SQL("CREATE DATABASE {} OWNER {} ALLOW_CONNECTIONS false").format(target, owner)
        )
        await admin.execute(sql.SQL("REVOKE CONNECT ON DATABASE {} FROM PUBLIC").format(target))
        await admin.execute(sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS true").format(target))

        async with connect_admin(database, dbname=database.name, read_dotenv=read_dotenv) as conn:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")

        clock: Clock = RealClock()
        if config.clock.mode == ClockMode.SIM:
            clock = SimClock(config.clock.start or clock.now())
        await _initialize(config, clock)


async def _initialize(config: Config, clock: Clock) -> None:
    async with connect(config) as conn:
        await migrate(conn)
        async with conn.transaction():
            await conn.execute(
                """
                INSERT INTO public.instance_identity (environment, clock_mode, created_by_version)
                VALUES (%s, %s, %s)
                """,
                (config.environment.value, config.clock.mode.value, version("human")),
            )
            character_id = new_id()
            world_time = clock.now()
            await conn.execute(
                "INSERT INTO public.characters (id, slug, display_name) VALUES (%s, %s, %s)",
                (character_id, config.character, "姜海怡"),
            )
            await conn.execute(
                "INSERT INTO public.character_state (character_id, life_progress_at) VALUES (%s, %s)",
                (character_id, world_time),
            )
            await append_event(
                conn,
                character_id=character_id,
                event_type=EventType.DB_CREATED,
                world_time=world_time,
                actor="system",
            )


async def clean_test_databases(database: DatabaseConfig) -> tuple[int, int]:
    async with connect_admin(database) as admin:
        acquired = await (
            await admin.execute("SELECT pg_catalog.pg_try_advisory_lock(%s)", (TEST_SUITE_LOCK,))
        ).fetchone()
        if not acquired or not acquired[0]:
            raise HumanError("数据库测试正在运行。请等测试结束后再清理残留。")
        await admin.execute("SELECT pg_catalog.pg_advisory_lock(%s)", (_PROVISION_LOCK,))
        databases = await (
            await admin.execute(
                "SELECT datname FROM pg_catalog.pg_database WHERE left(datname, %s) = %s",
                (len(TEST_PREFIX), TEST_PREFIX),
            )
        ).fetchall()
        for (name,) in databases:
            await admin.execute(
                sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name))
            )
        roles = await (
            await admin.execute(
                "SELECT rolname FROM pg_catalog.pg_roles WHERE left(rolname, %s) = %s",
                (len(TEST_PREFIX), TEST_PREFIX),
            )
        ).fetchall()
        for (name,) in roles:
            await admin.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(name)))
    return len(databases), len(roles)
