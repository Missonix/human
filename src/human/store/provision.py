"""Build an environment under its temporary name, then publish it by renaming."""

from asyncio import CancelledError
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timedelta
from importlib.metadata import version
from time import monotonic

from psycopg import AsyncConnection, Error, sql
from psycopg.rows import TupleRow

from human.config import CREATING_SUFFIX, Config, DatabaseConfig, validate_database_names
from human.config import TEST_PREFIX as TEST_PREFIX
from human.core.clock import RealClock
from human.core.environment import ClockMode, Environment
from human.core.errors import ConfigError, DatabaseUnavailable, HumanError
from human.core.events import EventType
from human.core.ids import new_id
from human.startup import read_instance_identity
from human.store.db import MAINTENANCE_DATABASE, connect, connect_admin
from human.store.events import append_event
from human.store.migrate import initialize_schema
from human.store.world import seed_world
from human.world.fast_forward import (
    WORLD_RULES_VERSION,
    AdvanceResult,
    advance_world,
    initial_world_state,
)
from human.world.seed import configured_world_seed

TEST_SUITE_LOCK = 0x48554D414E02
_PROVISION_LOCK = 0x48554D414E01
_PROJECT_DATABASES = {environment: f"human_{environment.value}" for environment in Environment}
_RECOVERY_RETRY_HINT = "重新运行 humanctl db create 会自动清理上次留下的临时库。"
_DISCONNECT_TIMEOUT = 5.0
_DISCONNECT_POLL_INTERVAL = 0.05
_RENAME_RETRIES = 3

type _StepHook = Callable[[str], Awaitable[None]]
type _Admin = AsyncConnection[TupleRow]


async def _notify(hook: _StepHook | None, step: str) -> None:
    if hook is not None:
        await hook(step)


async def _databases(admin: _Admin, *names: str) -> dict[str, tuple[str, int]]:
    rows = await (
        await admin.execute(
            """
            SELECT datname, pg_catalog.pg_get_userbyid(datdba), oid
            FROM pg_catalog.pg_database WHERE datname = ANY(%s)
            """,
            (list(names),),
        )
    ).fetchall()
    return {name: (owner, oid) for name, owner, oid in rows}


async def _role(admin: _Admin, user: str) -> TupleRow | None:
    return await (
        await admin.execute(
            """
            SELECT oid, rolcanlogin, rolsuper, rolcreatedb, rolcreaterole, rolreplication, rolbypassrls
            FROM pg_catalog.pg_roles WHERE rolname = %s
            """,
            (user,),
        )
    ).fetchone()


async def _validate_role(
    admin: _Admin, config: Config, role: TupleRow, temporary_name: str
) -> None:
    oid, can_login, *privileges = role
    if not can_login or any(privileges):
        raise ConfigError("现有数据库账号必须是无管理员权限的普通登录账号。")
    other_owned = await (
        await admin.execute(
            """
            SELECT datname FROM pg_catalog.pg_database
            WHERE datdba = %s AND datname <> %s
            ORDER BY datname LIMIT 1
            """,
            (oid, temporary_name),
        )
    ).fetchone()
    if other_owned is not None:
        raise ConfigError(f"现有数据库账号已拥有其他数据库 {other_owned[0]}，请使用独立账号。")

    try:
        async with connect(config, dbname=MAINTENANCE_DATABASE):
            pass
    except DatabaseUnavailable as error:
        raise ConfigError(f"现有数据库账号无法登录 postgres。{error}") from None

    membership = await (
        await admin.execute(
            """
            SELECT r.rolname FROM pg_catalog.pg_auth_members AS m
            JOIN pg_catalog.pg_roles AS r
              ON r.oid = CASE WHEN m.roleid = %s THEN m.member ELSE m.roleid END
            WHERE %s IN (m.roleid, m.member)
            ORDER BY r.rolname LIMIT 1
            """,
            (oid, oid),
        )
    ).fetchone()
    if membership is not None:
        raise ConfigError(f"现有数据库账号关联了角色 {membership[0]}，请使用独立账号。")

    await _validate_cross_environment_access(admin, config, oid)


async def _validate_cross_environment_access(admin: _Admin, config: Config, oid: int) -> None:
    other_databases = [
        name
        for environment, name in _PROJECT_DATABASES.items()
        if environment != config.environment
    ]
    cross_environment = await (
        await admin.execute(
            """
            SELECT d.datname FROM pg_catalog.pg_database AS d
            WHERE d.datname = ANY(%s) AND pg_catalog.has_database_privilege(%s::oid, d.oid, 'CONNECT')
            ORDER BY d.datname LIMIT 1
            """,
            (other_databases, oid),
        )
    ).fetchone()
    if cross_environment is not None:
        raise ConfigError(
            f"数据库账号可以连接其他环境数据库 {cross_environment[0]}，请检查 CONNECT 权限。"
        )


async def _create_role(admin: _Admin, config: Config) -> None:
    user = config.database.user
    password = config.require_database_password().get_secret_value()
    verifier = admin.pgconn.encrypt_password(
        password.encode(), user.encode(), b"scram-sha-256"
    ).decode()
    await admin.execute(
        sql.SQL("CREATE ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD {}").format(
            sql.Identifier(user), sql.Literal(verifier)
        )
    )


async def _published_identity(
    database: DatabaseConfig, *, read_dotenv: bool
) -> tuple[str, str] | None:
    async with connect_admin(database, dbname=database.name, read_dotenv=read_dotenv) as conn:
        return await read_instance_identity(conn)


@asynccontextmanager
async def _recovery_connection(
    admin: _Admin, database: DatabaseConfig, *, read_dotenv: bool
) -> AsyncIterator[_Admin]:
    # An idle, disconnected session can still appear open locally.
    with suppress(Exception):
        await admin.close()
    async with connect_admin(database, read_dotenv=read_dotenv) as replacement:
        await replacement.execute("SELECT pg_catalog.pg_advisory_lock(%s)", (_PROVISION_LOCK,))
        yield replacement


async def _drop_database(admin: _Admin, name: str) -> None:
    await admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


async def _compensate_before_rename(
    admin: _Admin,
    database: DatabaseConfig,
    temporary_name: str,
    created_database_oid: int | None,
    created_role_oid: int | None,
) -> None:
    databases = await _databases(admin, database.name, temporary_name)
    if database.name in databases:
        return
    temporary = databases.get(temporary_name)
    if temporary is not None and temporary[0] == database.user:
        if temporary[1] != created_database_oid:
            # A later create can rely on this role and database after lock recovery.
            return
        await _drop_database(admin, temporary_name)
    if created_role_oid is not None:
        role = await _role(admin, database.user)
        if role is not None and role[0] == created_role_oid:
            await admin.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(database.user)))


async def _disconnect_temporary_sessions(
    admin: _Admin, temporary_name: str, on_step: _StepHook | None
) -> None:
    started_at = monotonic()
    deadline = started_at + _DISCONNECT_TIMEOUT
    started_time = RealClock().now()
    clock = RealClock(
        time_source=lambda: started_time + timedelta(seconds=monotonic() - started_at)
    )
    while True:
        sessions = await (
            await admin.execute(
                """
                SELECT pid FROM pg_catalog.pg_stat_activity
                WHERE datname = %s AND pid <> pg_catalog.pg_backend_pid()
                """,
                (temporary_name,),
            )
        ).fetchall()
        if not sessions:
            return
        if monotonic() >= deadline:
            raise HumanError("等待临时数据库的会话断开超时。请重试建库。")

        await _notify(on_step, "sessions_enumerated")
        await admin.execute(
            """
            SELECT pg_catalog.pg_terminate_backend(pid) FROM pg_catalog.pg_stat_activity
            WHERE datname = %s AND pid <> pg_catalog.pg_backend_pid() AND pid = ANY(%s)
            """,
            (temporary_name, [pid for (pid,) in sessions]),
        )
        remaining = deadline - monotonic()
        if remaining > 0:
            await clock.sleep_until(
                clock.now() + timedelta(seconds=min(_DISCONNECT_POLL_INTERVAL, remaining))
            )


def _reason(error: BaseException) -> str:
    if isinstance(error, HumanError):
        return str(error)
    if isinstance(error, Error) and error.sqlstate:
        return f"PostgreSQL 错误（SQLSTATE {error.sqlstate}）"
    return type(error).__name__


def _rename_was_rejected(error: Error) -> bool:
    state = error.sqlstate
    # Connection failures, shutdowns, and unknown completion cannot confirm a rejection.
    return (
        state is not None
        and state != "40003"
        and not state.startswith(("08", "57P"))
        and error.diag.severity_nonlocalized not in {"FATAL", "PANIC"}
    )


async def _result_after_rename(
    admin: _Admin,
    config: Config,
    temporary_name: str,
    *,
    rename_confirmed: bool,
    login_verified: bool,
    read_dotenv: bool,
    error: BaseException,
) -> HumanError:
    database = config.database
    reason = _reason(error)
    try:
        async with _recovery_connection(admin, database, read_dotenv=read_dotenv) as inspection:
            databases = await _databases(inspection, database.name, temporary_name)
            if database.name in databases:
                identity = await _published_identity(database, read_dotenv=read_dotenv)
                if identity == (config.environment.value, config.clock.mode.value):
                    if login_verified:
                        return HumanError(f"数据库已建成并验证。收尾阶段遇到错误（{reason}）。")
                    if rename_confirmed:
                        return HumanError(
                            f"数据库已建成，但配置账号无法登录或核验身份（{reason}）。"
                        )
                    return HumanError(
                        f"数据库已建成，但未收到改名确认（{reason}）。请运行 humanctl status 核对。"
                    )
                return HumanError("存在一个无法核验的同名库，请人工检查。")
            if temporary_name in databases:
                return HumanError(f"改名未生效，临时库仍在（{reason}）。请重跑建库命令。")
    except (ConfigError, DatabaseUnavailable, Error) as recovery_error:
        return HumanError(
            f"无法核验改名结果（{reason}）。管理员恢复连接或查询失败"
            f"（{_reason(recovery_error)}）。{_RECOVERY_RETRY_HINT}"
        )
    return HumanError(f"无法核验改名结果（{reason}）。请重跑建库命令核对。")


async def create_database(
    config: Config,
    *,
    for_test: bool = False,
    confirm_production: bool = False,
    read_dotenv: bool = True,
    as_of: datetime | None = None,
    on_step: _StepHook | None = None,
) -> None:
    validate_database_names(config, for_test=for_test)
    if config.environment == Environment.PRODUCTION and not confirm_production:
        raise ConfigError("创建正式库需要显式传入 --confirm-production。")
    if on_step is not None and not for_test:
        raise ConfigError("建库阶段回调仅供测试使用。")
    world = _world_at_creation(config, as_of)

    database = config.database
    temporary_name = database.name + CREATING_SUFFIX
    temporary = sql.Identifier(temporary_name)
    async with connect_admin(database, read_dotenv=read_dotenv) as admin:
        await admin.execute("SELECT pg_catalog.pg_advisory_lock(%s)", (_PROVISION_LOCK,))
        databases = await _databases(admin, database.name, temporary_name)
        if database.name in databases:
            try:
                published = await _published_identity(database, read_dotenv=read_dotenv)
            except (DatabaseUnavailable, Error):
                published = None
            if published is not None:
                raise HumanError("数据库已存在。请运行 humanctl status 核对当前状态。")
            raise ConfigError("存在一个无法核验的同名库，请人工检查。")
        existing_temporary = databases.get(temporary_name)
        if existing_temporary is not None and existing_temporary[0] != database.user:
            raise ConfigError("临时库的所有者与配置账号不一致，请人工检查。")

        config.require_database_password()
        role = await _role(admin, database.user)
        if role is not None:
            await _validate_role(admin, config, role, temporary_name)

        created_role_oid: int | None = None
        created_database_oid: int | None = None
        rename_started = rename_confirmed = login_verified = False
        try:
            if role is None:
                async with admin.transaction():
                    await _create_role(admin, config)
                    created = await _role(admin, database.user)
                    assert created is not None
                    created_role_oid = created[0]
                    await _validate_cross_environment_access(admin, config, created_role_oid)
            await _notify(on_step, "role_ready")
            if existing_temporary is not None:
                await _drop_database(admin, temporary_name)
            await admin.execute(
                sql.SQL("CREATE DATABASE {} OWNER {} ALLOW_CONNECTIONS false").format(
                    temporary, sql.Identifier(database.user)
                )
            )
            created_database = (await _databases(admin, temporary_name)).get(temporary_name)
            if created_database is None or created_database[0] != database.user:
                raise HumanError("无法确认本轮创建的临时数据库。请重试建库。")
            created_database_oid = created_database[1]
            await _notify(on_step, "temporary_created")
            async with admin.transaction():
                await admin.execute(
                    sql.SQL("REVOKE CONNECT ON DATABASE {} FROM PUBLIC").format(temporary)
                )
                await admin.execute(
                    sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS true").format(temporary)
                )
            await _notify(on_step, "temporary_open")
            async with connect_admin(
                database, dbname=temporary_name, read_dotenv=read_dotenv
            ) as extension_admin:
                await extension_admin.execute("CREATE EXTENSION IF NOT EXISTS vector")
                await _notify(on_step, "extension_installed")
            async with connect(config, dbname=temporary_name) as owner:
                await _initialize(owner, config, world)
                await _notify(on_step, "initialized")
            await _notify(on_step, "connections_closed")
            for attempt in range(_RENAME_RETRIES + 1):
                await _disconnect_temporary_sessions(admin, temporary_name, on_step)
                await _notify(on_step, "before_rename")
                rename_started = True
                try:
                    await admin.execute(
                        sql.SQL("ALTER DATABASE {} RENAME TO {}").format(
                            temporary, sql.Identifier(database.name)
                        )
                    )
                except Error as error:
                    if _rename_was_rejected(error):
                        rename_started = False
                        if error.sqlstate == "55006" and attempt < _RENAME_RETRIES:
                            continue
                    raise
                break
            await _notify(on_step, "renamed")
            rename_confirmed = True
            async with connect(config) as conn:
                identity = await read_instance_identity(conn)
                if identity != (config.environment.value, config.clock.mode.value):
                    raise HumanError("正式库的身份记录缺失或与配置不一致。")
            login_verified = True
            await _notify(on_step, "verified")
        except (Exception, CancelledError) as error:
            if not rename_started:
                try:
                    async with _recovery_connection(
                        admin, database, read_dotenv=read_dotenv
                    ) as cleanup:
                        await _compensate_before_rename(
                            cleanup,
                            database,
                            temporary_name,
                            created_database_oid,
                            created_role_oid,
                        )
                except (ConfigError, DatabaseUnavailable, Error) as recovery_error:
                    if not isinstance(error, CancelledError):
                        raise HumanError(
                            f"建库失败（{_reason(error)}），未能清理临时资源"
                            f"（{_reason(recovery_error)}）。{_RECOVERY_RETRY_HINT}"
                        ) from None
                raise
            result = await _result_after_rename(
                admin,
                config,
                temporary_name,
                rename_confirmed=rename_confirmed,
                login_verified=login_verified,
                read_dotenv=read_dotenv,
                error=error,
            )
            if isinstance(error, CancelledError):
                raise
            raise result from None


def _world_at_creation(config: Config, as_of: datetime | None) -> AdvanceResult:
    sim = config.environment == Environment.SANDBOX and config.clock.mode == ClockMode.SIM
    if as_of is not None and not sim:
        raise ConfigError("--as-of 仅限使用模拟时钟的沙盒建库。")
    configured_start = config.clock.start if sim else None
    target = as_of or configured_start or RealClock().now()
    if target.utcoffset() is None:
        raise ConfigError("建库时刻必须带时区。")
    pack = config.character_pack
    if target < pack.origin_at:
        raise ConfigError(f"建库时刻不能早于角色起点 {pack.origin_at.isoformat()}。")
    base = initial_world_state(
        pack,
        world_seed=configured_world_seed(config.random.seed),
        rules_version=WORLD_RULES_VERSION,
    )
    return advance_world(base, target, pack=pack)


async def _initialize(conn: _Admin, config: Config, world: AdvanceResult) -> None:
    voice = config.character_pack.voice
    world_time = world.state.world_progress_at
    with RealClock().no_park("初始化环境数据库"):
        async with conn.transaction():
            await initialize_schema(conn)
            await conn.execute(
                """
                INSERT INTO public.instance_identity (environment, clock_mode, created_by_version)
                VALUES (%s, %s, %s)
                """,
                (config.environment.value, config.clock.mode.value, version("human")),
            )
            character_id = new_id()
            await conn.execute(
                "INSERT INTO public.characters (id, slug, display_name) VALUES (%s, %s, %s)",
                (character_id, voice.slug, voice.display_name),
            )
            await conn.execute(
                """
                INSERT INTO public.character_state (character_id, life_progress_at)
                VALUES (%s, %s)
                """,
                (character_id, world_time),
            )
            await seed_world(
                conn,
                character_id,
                world,
                config.character_pack,
                social_config=config.runtime.social,
            )
            await append_event(
                conn,
                character_id=character_id,
                world_time=world_time,
                event_type=EventType.DB_CREATED,
                actor="system",
            )


type _CleanupResult = tuple[int, int, tuple[str, ...], tuple[str, ...]]


async def clean_test_databases(database: DatabaseConfig) -> _CleanupResult:
    async with connect_admin(database) as admin:
        acquired = await (
            await admin.execute("SELECT pg_catalog.pg_try_advisory_lock(%s)", (TEST_SUITE_LOCK,))
        ).fetchone()
        if not acquired or not acquired[0]:
            raise HumanError("数据库测试正在运行。请等测试结束后再清理残留。")
        await admin.execute("SELECT pg_catalog.pg_advisory_lock(%s)", (_PROVISION_LOCK,))
        return await _clean_test_resources(admin)


async def _clean_test_resources(admin: _Admin, *, prefix: str = TEST_PREFIX) -> _CleanupResult:
    if not prefix.startswith(TEST_PREFIX):
        raise ValueError("清理范围必须在测试前缀内。")
    databases = await (
        await admin.execute(
            """
            SELECT d.datname, pg_catalog.pg_get_userbyid(d.datdba)
            FROM pg_catalog.pg_database AS d
            WHERE left(d.datname, %s) = %s
            ORDER BY d.datname
            """,
            (len(prefix), prefix),
        )
    ).fetchall()
    skipped_databases = []
    for name, owner in databases:
        if not owner.startswith(TEST_PREFIX):
            skipped_databases.append(name)
            continue
        await _drop_database(admin, name)

    roles = await (
        await admin.execute(
            """
            SELECT r.rolname FROM pg_catalog.pg_roles AS r
            WHERE left(r.rolname, %s) = %s AND NOT EXISTS (
                SELECT 1 FROM pg_catalog.pg_database AS d WHERE d.datdba = r.oid
            )
            ORDER BY r.rolname
            """,
            (len(prefix), prefix),
        )
    ).fetchall()
    skipped_roles = []
    for (name,) in roles:
        try:
            await admin.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(name)))
        except Error:
            skipped_roles.append(name)
    return (
        len(databases) - len(skipped_databases),
        len(roles) - len(skipped_roles),
        tuple(skipped_databases),
        tuple(skipped_roles),
    )
