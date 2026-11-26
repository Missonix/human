"""Provision one isolated environment, or remove expired test databases."""

from importlib.metadata import version

from psycopg import AsyncConnection, sql
from psycopg.rows import TupleRow

from human.config import Config, DatabaseConfig
from human.core.clock import Clock, RealClock, SimClock
from human.core.environment import ClockMode, Environment
from human.core.errors import ConfigError, DatabaseUnavailable, HumanError
from human.core.events import EventType
from human.core.ids import new_id
from human.store.db import MAINTENANCE_DATABASE, connect, connect_admin
from human.store.events import append_event
from human.store.migrate import initialize_schema

TEST_PREFIX = "human_test_"
TEST_SUITE_LOCK = 0x48554D414E02
# Maintenance database session lock across role/database DDL, which cannot share a transaction.
_PROVISION_LOCK = 0x48554D414E01


async def _ensure_role(conn: AsyncConnection[TupleRow], config: Config) -> None:
    user = config.database.user
    role = await (
        await conn.execute(
            """
            SELECT oid, rolcanlogin, rolsuper, rolcreatedb, rolcreaterole, rolreplication, rolbypassrls
            FROM pg_catalog.pg_roles WHERE rolname = %s
            """,
            (user,),
        )
    ).fetchone()
    if role is not None:
        role_oid, can_login, *privileges = role
        if not can_login or any(privileges):
            raise ConfigError("现有数据库账号缺少登录权限或权限过高。请使用独立的普通登录账号。")
        await _check_role_isolation(conn, role_oid, config.database.name)
        try:
            async with connect(config, dbname=MAINTENANCE_DATABASE):
                pass
        except DatabaseUnavailable:
            raise ConfigError(
                "现有数据库账号无法登录 postgres。请检查配置的密码和该账号的连接权限。"
            ) from None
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


async def _check_role_isolation(
    conn: AsyncConnection[TupleRow], role_oid: int, target_database: str
) -> None:
    conflict = await (
        await conn.execute(
            """
            SELECT d.datname
            FROM pg_catalog.pg_database AS d
            WHERE d.datname NOT IN ('postgres', 'template0', 'template1', %s)
                AND EXISTS (
                    SELECT 1
                    FROM pg_catalog.pg_roles AS r
                    WHERE pg_catalog.pg_has_role(%s::oid, r.oid, 'MEMBER')
                        AND (
                            d.datdba = r.oid
                            OR (d.datallowconn AND pg_catalog.has_database_privilege(r.oid, d.oid, 'CONNECT'))
                        )
                )
            ORDER BY d.datname
            LIMIT 1
            """,
            (target_database, role_oid),
        )
    ).fetchone()
    if conflict is not None:
        raise ConfigError(f"该账号已用于数据库 {conflict[0]}。每个环境必须用独立账号。")
    membership = await (
        await conn.execute(
            """
            SELECT r.rolname
            FROM pg_catalog.pg_auth_members AS m
            JOIN pg_catalog.pg_roles AS r ON r.oid = m.roleid
            WHERE m.member = %s::oid
            ORDER BY r.rolname
            LIMIT 1
            """,
            (role_oid,),
        )
    ).fetchone()
    if membership is not None:
        raise ConfigError(f"该账号属于数据库角色 {membership[0]}。每个环境必须用独立账号。")


async def _preflight(admin: AsyncConnection[TupleRow], config: Config) -> None:
    vector_available = await (
        await admin.execute(
            "SELECT 1 FROM pg_catalog.pg_available_extensions WHERE name = 'vector'"
        )
    ).fetchone()
    if vector_available is None:
        raise ConfigError(
            "当前 PostgreSQL 未提供 vector 扩展。请检查配置是否指向项目的 pgvector 服务。"
        )
    await _ensure_role(admin, config)


async def _refuse_initialized(conn: AsyncConnection[TupleRow]) -> None:
    relation = await (
        await conn.execute("SELECT pg_catalog.to_regclass('public.instance_identity')")
    ).fetchone()
    if relation is not None and relation[0] is not None:
        identity = await (await conn.execute("SELECT 1 FROM public.instance_identity")).fetchone()
        if identity is not None:
            raise HumanError("数据库已存在且已初始化。请使用已有数据库或指定新的库名。")


async def create_database(
    config: Config,
    *,
    for_test: bool = False,
    confirm_production: bool = False,
    read_dotenv: bool = True,
) -> None:
    if config.environment == Environment.PRODUCTION and not confirm_production:
        raise ConfigError("创建正式库需要显式传入 --confirm-production。")

    database = config.database
    prefixed_names = [name.startswith(TEST_PREFIX) for name in (database.name, database.user)]
    if for_test and not all(prefixed_names):
        raise ConfigError("测试库名和账号都必须以 human_test_ 开头。")
    if not for_test and any(prefixed_names):
        raise ConfigError("human_test_ 是测试保留前缀，请为环境数据库和账号使用其他名字。")

    config.require_database_password()
    target = sql.Identifier(database.name)
    owner = sql.Identifier(database.user)
    async with connect_admin(database, read_dotenv=read_dotenv) as admin:
        await admin.execute("SELECT pg_catalog.pg_advisory_lock(%s)", (_PROVISION_LOCK,))
        existing = await (
            await admin.execute(
                """
                SELECT pg_catalog.pg_get_userbyid(datdba), datconnlimit, datallowconn
                FROM pg_catalog.pg_database WHERE datname = %s
                """,
                (database.name,),
            )
        ).fetchone()
        if existing is not None and existing[0] != database.user:
            raise ConfigError("数据库已存在，所有者与配置的账号不一致。请检查库名和账号。")
        if existing is None:
            await _preflight(admin, config)
            # Only superusers can connect until the isolation grants are in place.
            await admin.execute(
                sql.SQL("CREATE DATABASE {} OWNER {} CONNECTION LIMIT 0").format(target, owner)
            )

        disabled_limit = existing[1] if existing is not None and not existing[2] else None
        if disabled_limit is not None:
            # Older creates could stop before allowing connections. Inspect with admin access only.
            await admin.execute(
                sql.SQL("ALTER DATABASE {} CONNECTION LIMIT 0 ALLOW_CONNECTIONS true").format(
                    target
                )
            )
        try:
            async with connect_admin(
                database, dbname=database.name, read_dotenv=read_dotenv
            ) as conn:
                if existing is not None:
                    await _refuse_initialized(conn)
                    await _preflight(admin, config)

                async with admin.transaction():
                    await admin.execute(
                        sql.SQL("REVOKE CONNECT ON DATABASE {} FROM PUBLIC").format(target)
                    )
                    if existing is None or existing[1] == 0 or disabled_limit is not None:
                        await admin.execute(
                            sql.SQL("ALTER DATABASE {} CONNECTION LIMIT {}").format(
                                target, sql.Literal(disabled_limit or -1)
                            )
                        )
                disabled_limit = None
                await _initialize(conn, config)
        finally:
            if disabled_limit is not None:
                await admin.execute(
                    sql.SQL("ALTER DATABASE {} CONNECTION LIMIT {} ALLOW_CONNECTIONS false").format(
                        target, sql.Literal(disabled_limit)
                    )
                )


async def _initialize(conn: AsyncConnection[TupleRow], config: Config) -> None:
    clock: Clock = RealClock()
    if config.clock.mode == ClockMode.SIM:
        clock = SimClock(config.clock.start or clock.now())

    async with conn.transaction():
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await conn.execute(
            sql.SQL("SET LOCAL ROLE {}").format(sql.Identifier(config.database.user))
        )
        await initialize_schema(conn)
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
