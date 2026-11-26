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
from human.startup import read_instance_identity
from human.store.db import MAINTENANCE_DATABASE, connect, connect_admin
from human.store.events import append_event
from human.store.migrate import initialize_schema

TEST_PREFIX = "human_test_"
TEST_SUITE_LOCK = 0x48554D414E02
# Maintenance database session lock across role/database DDL, which cannot share a transaction.
_PROVISION_LOCK = 0x48554D414E01


def _database_marker(environment: Environment, user: str) -> str:
    return f"human:{environment.value}:{user}"


async def _ensure_role(conn: AsyncConnection[TupleRow], config: Config) -> None:
    user = config.database.user
    async with conn.transaction():
        role = await (
            await conn.execute(
                """
                SELECT rolcanlogin, rolsuper, rolcreatedb, rolcreaterole, rolreplication, rolbypassrls
                FROM pg_catalog.pg_roles WHERE rolname = %s
                """,
                (user,),
            )
        ).fetchone()
        if role is None:
            password = config.require_database_password().get_secret_value()
            verifier = conn.pgconn.encrypt_password(
                password.encode(), user.encode(), b"scram-sha-256"
            ).decode()
            await conn.execute(
                sql.SQL(
                    "CREATE ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD {}"
                ).format(sql.Identifier(user), sql.Literal(verifier))
            )
        elif not role[0] or any(role[1:]):
            raise ConfigError("现有数据库账号缺少登录权限或权限过高。请使用独立的普通登录账号。")
        await _check_role_isolation(conn, config.database)

    if role is not None:
        try:
            async with connect(config, dbname=MAINTENANCE_DATABASE):
                pass
        except DatabaseUnavailable:
            raise ConfigError(
                "现有数据库账号无法登录 postgres。请检查配置的密码和该账号的连接权限。"
            ) from None


async def _check_role_isolation(conn: AsyncConnection[TupleRow], database: DatabaseConfig) -> None:
    conflict = await (
        await conn.execute(
            """
            WITH checked AS (SELECT oid FROM pg_catalog.pg_roles WHERE rolname = %s)
            SELECT reason FROM (
                SELECT 1 AS priority, '关联了角色 ' || other.rolname AS reason
                FROM checked AS r
                JOIN pg_catalog.pg_auth_members AS m ON r.oid IN (m.roleid, m.member)
                JOIN pg_catalog.pg_roles AS other
                  ON other.oid = CASE WHEN m.roleid = r.oid THEN m.member ELSE m.roleid END
                UNION ALL
                SELECT 2, '可以连接数据库 ' || d.datname
                FROM checked AS r CROSS JOIN pg_catalog.pg_database AS d
                WHERE d.datname NOT IN ('postgres', 'template0', 'template1', %s)
                  AND pg_catalog.has_database_privilege(r.oid, d.oid, 'CONNECT')
                UNION ALL
                SELECT 3, '在数据库 ' || d.datname || ' 中拥有对象'
                FROM checked AS r
                JOIN pg_catalog.pg_shdepend AS dep ON dep.refobjid = r.oid
                JOIN pg_catalog.pg_database AS d ON d.oid = dep.dbid
                WHERE dep.refclassid = 'pg_catalog.pg_authid'::regclass
                  AND dep.deptype = 'o' AND d.datname <> %s
            ) AS conflicts
            ORDER BY priority, reason
            LIMIT 1
            """,
            (database.user, database.name, database.name),
        )
    ).fetchone()
    if conflict is not None:
        raise ConfigError(f"该账号{conflict[0]}。每个环境必须用独立账号。")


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


async def _refuse_unsafe_resume(conn: AsyncConnection[TupleRow]) -> None:
    tables = [
        name
        for (name,) in await (
            await conn.execute(
                """
                SELECT c.relname FROM pg_catalog.pg_class AS c
                JOIN pg_catalog.pg_namespace AS n ON n.oid = c.relnamespace
                WHERE n.nspname = 'public' AND c.relkind IN ('r', 'p', 'f')
                  AND c.relname <> 'schema_migrations'
                ORDER BY c.relname
                """
            )
        ).fetchall()
    ]
    if "instance_identity" in tables:
        identity = await read_instance_identity(conn)
        if identity in {
            (environment.value, environment.clock_mode.value) for environment in Environment
        }:
            raise HumanError("数据库已存在且已初始化。请使用已有数据库或指定新的库名。")
    if tables:
        raise ConfigError(f"public 中已有表，无法安全续建：{', '.join(tables)}。请手动核对目标库。")


async def _check_target_access(admin: AsyncConnection[TupleRow], database: DatabaseConfig) -> None:
    other_role = await (
        await admin.execute(
            """
            SELECT rolname FROM pg_catalog.pg_roles
            WHERE rolcanlogin AND NOT rolsuper AND rolname <> %s
              AND pg_catalog.has_database_privilege(oid, %s, 'CONNECT')
            ORDER BY rolname LIMIT 1
            """,
            (database.user, database.name),
        )
    ).fetchone()
    if other_role is not None:
        raise ConfigError(
            f"其他登录账号 {other_role[0]} 可以连接目标数据库。请先核对 CONNECT 权限。"
        )


async def _open_isolated_database(
    admin: AsyncConnection[TupleRow], database: DatabaseConfig
) -> None:
    target = sql.Identifier(database.name)
    async with admin.transaction():
        await admin.execute(sql.SQL("REVOKE CONNECT ON DATABASE {} FROM PUBLIC").format(target))
        await _check_target_access(admin, database)
        await admin.execute(
            sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS true CONNECTION LIMIT -1").format(target)
        )
        await _check_target_access(admin, database)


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
    marker = _database_marker(config.environment, database.user)
    async with connect_admin(database, read_dotenv=read_dotenv) as admin:
        await admin.execute("SELECT pg_catalog.pg_advisory_lock(%s)", (_PROVISION_LOCK,))
        existing = await (
            await admin.execute(
                """
                SELECT pg_catalog.pg_get_userbyid(datdba), datallowconn,
                       pg_catalog.shobj_description(oid, 'pg_database')
                FROM pg_catalog.pg_database WHERE datname = %s
                """,
                (database.name,),
            )
        ).fetchone()
        if existing is not None:
            owner, _, stored_marker = existing
            if stored_marker is None:
                raise ConfigError("数据库已存在但没有归属标记，归属不明。请手动核对并处理该库。")
            if stored_marker != marker:
                raise ConfigError("数据库归属标记与配置不一致。请核对环境和账号。")
            if owner != database.user:
                raise ConfigError("数据库已存在，所有者与配置的账号不一致。请检查库名和账号。")

        await _preflight(admin, config)
        if existing is None:
            await admin.execute(
                sql.SQL("CREATE DATABASE {} OWNER {} ALLOW_CONNECTIONS false").format(
                    target, sql.Identifier(database.user)
                )
            )
            await admin.execute(
                sql.SQL("COMMENT ON DATABASE {} IS {}").format(target, sql.Literal(marker))
            )

        already_open = existing is not None and existing[1]
        if not already_open:
            await _open_isolated_database(admin, database)
        async with connect_admin(database, dbname=database.name, read_dotenv=read_dotenv) as conn:
            if existing is not None:
                await _refuse_unsafe_resume(conn)
            if already_open:
                await _open_isolated_database(admin, database)
            await _initialize(conn, config)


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
        try:
            async with connect(config):
                pass
        except DatabaseUnavailable:
            raise DatabaseUnavailable(
                "无法使用配置账号登录目标数据库。初始化已回滚，请检查密码和目标库连接权限后重试。"
            ) from None


async def clean_test_databases(database: DatabaseConfig) -> tuple[int, int, tuple[str, ...]]:
    async with connect_admin(database) as admin:
        acquired = await (
            await admin.execute("SELECT pg_catalog.pg_try_advisory_lock(%s)", (TEST_SUITE_LOCK,))
        ).fetchone()
        if not acquired or not acquired[0]:
            raise HumanError("数据库测试正在运行。请等测试结束后再清理残留。")
        await admin.execute("SELECT pg_catalog.pg_advisory_lock(%s)", (_PROVISION_LOCK,))
        return await _clean_test_resources(admin)


async def _clean_test_resources(
    admin: AsyncConnection[TupleRow], *, prefix: str = TEST_PREFIX
) -> tuple[int, int, tuple[str, ...]]:
    if not prefix.startswith(TEST_PREFIX):
        raise ValueError("清理范围必须在测试前缀内。")
    databases = await (
        await admin.execute(
            """
            SELECT d.datname, pg_catalog.pg_get_userbyid(d.datdba),
                   pg_catalog.shobj_description(d.oid, 'pg_database')
            FROM pg_catalog.pg_database AS d
            WHERE left(d.datname, %s) = %s
            ORDER BY d.datname
            """,
            (len(prefix), prefix),
        )
    ).fetchall()
    skipped = []
    for name, owner, marker in databases:
        if not owner.startswith(TEST_PREFIX) or marker not in {
            _database_marker(environment, owner) for environment in Environment
        }:
            skipped.append(name)
            continue
        await admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))
    roles = await (
        await admin.execute(
            """
            SELECT r.rolname FROM pg_catalog.pg_roles AS r
            WHERE left(r.rolname, %s) = %s AND NOT EXISTS (
                SELECT 1 FROM pg_catalog.pg_shdepend AS dep
                WHERE dep.refclassid = 'pg_catalog.pg_authid'::regclass AND dep.refobjid = r.oid
            )
            """,
            (len(prefix), prefix),
        )
    ).fetchall()
    for (name,) in roles:
        await admin.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(name)))
    return len(databases) - len(skipped), len(roles), tuple(skipped)
