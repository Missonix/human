import asyncio
import subprocess
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import pytest
from psycopg import AsyncConnection, sql
from psycopg.rows import TupleRow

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
from human.store import provision
from human.store.db import connect, connect_admin
from human.store.provision import clean_test_databases, create_database


async def _write_marker(
    admin: AsyncConnection[TupleRow], config: Config, marker: str | None
) -> None:
    await admin.execute(
        sql.SQL("COMMENT ON DATABASE {} IS {}").format(
            sql.Identifier(config.database.name), sql.Literal(marker)
        )
    )


async def _connection_policy(admin: AsyncConnection[TupleRow], config: Config) -> tuple[bool, int]:
    row = await (
        await admin.execute(
            """
            SELECT datallowconn, datconnlimit
            FROM pg_catalog.pg_database WHERE datname = %s
            """,
            (config.database.name,),
        )
    ).fetchone()
    assert row is not None
    return row[0], row[1]


async def _resources_exist(admin: AsyncConnection[TupleRow], config: Config) -> tuple[bool, bool]:
    row = await (
        await admin.execute(
            """
            SELECT EXISTS (SELECT FROM pg_catalog.pg_database WHERE datname = %s),
                EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = %s)
            """,
            (config.database.name, config.database.user),
        )
    ).fetchone()
    assert row is not None
    return row[0], row[1]


async def _check_startup(config: Config) -> None:
    async with check(config):
        pass


@pytest.mark.asyncio
async def test_provision_creates_paused_character_and_one_world_event(
    sandbox_database: Config,
) -> None:
    async with connect(sandbox_database) as conn:
        assert await (
            await conn.execute(
                "SELECT shobj_description(oid, 'pg_database') "
                "FROM pg_catalog.pg_database WHERE datname = current_database()"
            )
        ).fetchone() == (f"human:sandbox:{sandbox_database.database.user}",)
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
        await create_database(sandbox_database, for_test=True)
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
        await create_database(production, for_test=True)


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


@pytest.mark.asyncio
async def test_admin_uses_configured_server_and_maintenance_database(
    empty_database: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as context:
        context.setenv("HUMAN_PG_ADMIN_DSN", "host=127.0.0.1 port=1 dbname=template1 user=ignored")
        async with connect_admin(empty_database.database) as admin:
            assert await (
                await admin.execute("SELECT current_database(), session_user")
            ).fetchone() == ("postgres", "postgres")


@pytest.mark.asyncio
async def test_create_rejects_role_owned_by_another_environment(database_factory) -> None:
    sandbox = (await database_factory()).config
    other = (await database_factory(Environment.REHEARSAL, provision=False)).config
    reused = sandbox.model_copy(
        update={
            "environment": other.environment,
            "clock": other.clock,
            "database": sandbox.database.model_copy(update={"name": other.database.name}),
        }
    )
    with pytest.raises(ConfigError, match=f"{sandbox.database.name}.*每个环境必须用独立账号"):
        await create_database(reused, for_test=True)
    await _check_startup(sandbox)
    async with connect_admin(other.database) as admin:
        assert await _resources_exist(admin, other) == (False, False)


@pytest.mark.asyncio
async def test_create_preflights_existing_role_password(database_factory) -> None:
    config = (await database_factory(provision=False)).config
    role = sql.Identifier(config.database.user)
    async with connect_admin(config.database) as admin:
        await admin.execute(sql.SQL("CREATE ROLE {} LOGIN").format(role))

    with pytest.raises(ConfigError, match="现有数据库账号.*密码"):
        await create_database(config, for_test=True)
    async with connect_admin(config.database) as admin:
        assert await _resources_exist(admin, config) == (False, True)


@pytest.mark.asyncio
@pytest.mark.parametrize("environment_role_is_member", [False, True])
async def test_create_rejects_existing_role_membership(
    database_factory, environment_role_is_member: bool
) -> None:
    config = (await database_factory(provision=False)).config
    group = (await database_factory(provision=False)).config
    group_role = sql.Identifier(group.database.user)
    login_role = sql.Identifier(config.database.user)
    async with connect_admin(config.database) as admin:
        await admin.execute(sql.SQL("CREATE ROLE {} LOGIN").format(group_role))
        await admin.execute(sql.SQL("CREATE ROLE {} LOGIN NOINHERIT").format(login_role))
        granted, member = (
            (group_role, login_role) if environment_role_is_member else (login_role, group_role)
        )
        await admin.execute(sql.SQL("GRANT {} TO {}").format(granted, member))
        with pytest.raises(ConfigError, match=f"{group.database.user}.*每个环境必须用独立账号"):
            await create_database(config, for_test=True)
        assert await _resources_exist(admin, config) == (False, True)


@pytest.mark.asyncio
async def test_create_refuses_existing_database_owned_by_someone_else(
    database_factory, empty_database: Config
) -> None:
    other = (await database_factory(provision=False)).config
    wrong_owner = other.model_copy(
        update={
            "database": other.database.model_copy(update={"name": empty_database.database.name})
        }
    )
    async with connect_admin(empty_database.database) as admin:
        await _write_marker(
            admin,
            wrong_owner,
            f"human:{wrong_owner.environment.value}:{wrong_owner.database.user}",
        )
    with pytest.raises(ConfigError, match="所有者与配置的账号不一致"):
        await create_database(wrong_owner, for_test=True)
    async with connect(empty_database) as conn:
        assert await (
            await conn.execute("SELECT to_regclass('public.schema_migrations')")
        ).fetchone() == (None,)


@pytest.mark.asyncio
async def test_create_rolls_back_interrupted_initialization_and_resumes(
    database_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = await database_factory(provision=False)
    config = target.config
    append = provision.append_event

    async def fail_after_event(*args, **kwargs) -> None:
        await append(*args, **kwargs)
        raise RuntimeError("模拟初始化中断")

    with monkeypatch.context() as context:
        context.setattr(provision, "append_event", fail_after_event)
        with pytest.raises(RuntimeError, match="模拟初始化中断"):
            await create_database(config, for_test=True)

    await _assert_initialization_was_rolled_back(config, target.path)
    await create_database(config, for_test=True)
    await _check_startup(config)
    async with connect(config) as conn:
        before = await _initial_rows(conn)
        assert len(before[0]) == 1
        assert len(before[1]) == 1
        assert before[1][0][0] == "system.db_created"
        with pytest.raises(HumanError, match="数据库已存在且已初始化"):
            await create_database(config, for_test=True)
        assert await _initial_rows(conn) == before


async def _initial_rows(conn: AsyncConnection[TupleRow]) -> tuple[list[TupleRow], list[TupleRow]]:
    identity = await (await conn.execute("SELECT * FROM public.instance_identity")).fetchall()
    events = await (
        await conn.execute("SELECT event_type, event_id FROM public.domain_events ORDER BY seq")
    ).fetchall()
    return identity, events


def _humanctl(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(Path(sys.executable).with_name("humanctl")), *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )


async def _assert_initialization_was_rolled_back(config: Config, config_path: Path) -> None:
    result = _humanctl("status", "--config", str(config_path))
    assert result.returncode == 4, result.stderr
    assert "运行 humanctl db create 完成初始化" in result.stderr
    async with connect(config) as conn:
        assert await (
            await conn.execute(
                """
                SELECT to_regclass('public.schema_migrations'), EXISTS (
                    SELECT FROM pg_catalog.pg_extension WHERE extname = 'vector'
                )
                """
            )
        ).fetchone() == (None, False)


@pytest.mark.asyncio
async def test_business_create_rejects_reserved_prefix(database_factory) -> None:
    target = await database_factory(provision=False)
    result = _humanctl("db", "create", "--config", str(target.path))
    assert result.returncode == 1
    assert "human_test_ 是测试保留前缀" in result.stderr


@pytest.mark.asyncio
@pytest.mark.parametrize("marked", [False, True])
async def test_create_only_enables_connections_on_marked_database(
    empty_database: Config, marked: bool
) -> None:
    config = empty_database
    target = sql.Identifier(config.database.name)
    async with connect_admin(config.database) as admin:
        if not marked:
            await _write_marker(admin, config, None)
        await admin.execute(
            sql.SQL("ALTER DATABASE {} CONNECTION LIMIT 7 ALLOW_CONNECTIONS false").format(target)
        )
        assert await _connection_policy(admin, config) == (False, 7)
        if marked:
            await create_database(config, for_test=True)
            await _check_startup(config)
            assert await _connection_policy(admin, config) == (True, -1)
        else:
            with pytest.raises(ConfigError, match="归属不明|缺少.*标记"):
                await create_database(config, for_test=True)
            assert await _connection_policy(admin, config) == (False, 7)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prior_state", "reason"),
    [
        ("other_table", "public 中已有表"),
        ("other_environment", "归属标记与配置不一致"),
        ("no_marker", "归属不明"),
    ],
)
async def test_existing_database_is_only_resumed_with_matching_marker_and_schema(
    empty_database: Config, prior_state: str, reason: str
) -> None:
    config = empty_database
    if prior_state != "other_table":
        marker = (
            f"human:rehearsal:{config.database.user}"
            if prior_state == "other_environment"
            else None
        )
        async with connect_admin(config.database) as admin:
            await _write_marker(admin, config, marker)
    if prior_state == "other_table":
        async with connect(config) as conn:
            await conn.execute("CREATE TABLE public.unrelated (id integer)")

    with pytest.raises(ConfigError, match=reason):
        await create_database(config, for_test=True)
    async with connect(config) as conn:
        assert await (
            await conn.execute("SELECT to_regclass('public.schema_migrations')")
        ).fetchone() == (None,)


@pytest.mark.asyncio
async def test_two_creates_of_a_marked_half_created_database_are_serialized(
    empty_database: Config,
) -> None:
    config = empty_database
    async with connect(config) as conn:
        await conn.execute(
            """
            CREATE TABLE public.schema_migrations (
                version integer PRIMARY KEY,
                name text NOT NULL,
                checksum text NOT NULL,
                applied_at timestamptz NOT NULL DEFAULT now()
            )
            """
        )
    results = await asyncio.gather(
        create_database(config, for_test=True),
        create_database(config, for_test=True),
        return_exceptions=True,
    )
    assert results.count(None) == 1
    refused = next(result for result in results if result is not None)
    assert isinstance(refused, HumanError)
    assert "数据库已存在且已初始化" in str(refused)
    async with connect(config) as conn:
        identity, events = await _initial_rows(conn)
        assert len(identity) == 1
        assert [row[0] for row in events] == ["system.db_created"]


@pytest.mark.asyncio
async def test_cleanup_keeps_prefixed_databases_without_test_ownership(
    database_factory,
) -> None:
    candidate = (await database_factory()).config
    unmarked = (await database_factory(initialize=False)).config
    foreign = (await database_factory(provision=False)).config
    prefix = candidate.database.name.rsplit("_", 1)[0] + "_"
    async with connect_admin(candidate.database) as admin:
        await _write_marker(admin, unmarked, None)
        await admin.execute(
            sql.SQL("CREATE DATABASE {} OWNER postgres ALLOW_CONNECTIONS false").format(
                sql.Identifier(foreign.database.name)
            )
        )
        await _write_marker(admin, foreign, "human:sandbox:postgres")
        removed_databases, removed_roles, skipped = await provision._clean_test_resources(
            admin, prefix=prefix
        )
        assert (removed_databases, removed_roles) == (1, 1)
        assert set(skipped) == {unmarked.database.name, foreign.database.name}
        assert await (
            await admin.execute(
                "SELECT datname FROM pg_catalog.pg_database WHERE datname = ANY(%s) ORDER BY datname",
                ([candidate.database.name, unmarked.database.name, foreign.database.name],),
            )
        ).fetchall() == sorted([(unmarked.database.name,), (foreign.database.name,)])
        assert await (
            await admin.execute(
                "SELECT rolname FROM pg_catalog.pg_roles WHERE rolname = ANY(%s)",
                ([candidate.database.user, unmarked.database.user],),
            )
        ).fetchall() == [(unmarked.database.user,)]


@pytest.mark.asyncio
async def test_new_role_is_removed_if_another_database_accepts_public_connections(
    database_factory,
) -> None:
    other = (await database_factory(initialize=False)).config
    config = (await database_factory(provision=False)).config
    async with connect_admin(config.database) as admin:
        await admin.execute(
            sql.SQL("GRANT CONNECT ON DATABASE {} TO PUBLIC").format(
                sql.Identifier(other.database.name)
            )
        )
        with pytest.raises(ConfigError, match=f"{other.database.name}.*每个环境必须用独立账号"):
            await create_database(config, for_test=True)
        assert await _resources_exist(admin, config) == (False, False)


@pytest.mark.asyncio
async def test_existing_role_cannot_own_an_object_in_another_database_without_connect(
    database_factory,
) -> None:
    config = (await database_factory(provision=False)).config
    other = (await database_factory(initialize=False)).config
    user = sql.Identifier(config.database.user)
    async with connect_admin(config.database) as admin:
        password = config.require_database_password().get_secret_value()
        verifier = admin.pgconn.encrypt_password(
            password.encode(), config.database.user.encode(), b"scram-sha-256"
        ).decode()
        await admin.execute(
            sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(user, sql.Literal(verifier))
        )
        async with connect_admin(other.database, dbname=other.database.name) as conn:
            await conn.execute("CREATE TABLE public.foreign_table (id integer)")
            await conn.execute(sql.SQL("ALTER TABLE public.foreign_table OWNER TO {}").format(user))
        assert await (
            await admin.execute(
                "SELECT has_database_privilege(%s, %s, 'CONNECT')",
                (config.database.user, other.database.name),
            )
        ).fetchone() == (False,)
        with pytest.raises(ConfigError, match=f"{other.database.name}.*每个环境必须用独立账号"):
            await create_database(config, for_test=True)
        assert await _resources_exist(admin, config) == (False, True)


@pytest.mark.asyncio
async def test_create_checks_other_logins_before_enabling_its_database(
    database_factory,
) -> None:
    outsider = (await database_factory(initialize=False)).config
    config = (await database_factory(initialize=False)).config
    target = sql.Identifier(config.database.name)
    async with connect_admin(config.database) as admin:
        await admin.execute(
            sql.SQL("ALTER DATABASE {} CONNECTION LIMIT 7 ALLOW_CONNECTIONS false").format(target)
        )
        try:
            await admin.execute(
                sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(
                    target, sql.Identifier(outsider.database.user)
                )
            )
            with pytest.raises(ConfigError, match=outsider.database.user):
                await create_database(config, for_test=True)
            assert await _connection_policy(admin, config) == (False, 7)
        finally:
            await admin.execute(
                sql.SQL("REVOKE CONNECT ON DATABASE {} FROM {}").format(
                    target, sql.Identifier(outsider.database.user)
                )
            )


@pytest.mark.asyncio
async def test_target_login_failure_rolls_back_initialization_and_allows_retry(
    database_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = await database_factory(provision=False)
    config = target.config
    original = provision.connect
    failed_attempts: list[str] = []

    @asynccontextmanager
    async def fail_target_login(config: Config, *, dbname: str | None = None):
        if dbname in (None, config.database.name):
            failed_attempts.append(config.database.name)
            raise DatabaseUnavailable("模拟环境账号连接目标数据库失败")
        async with original(config, dbname=dbname) as conn:
            yield conn

    with monkeypatch.context() as context:
        context.setattr(provision, "connect", fail_target_login)
        with pytest.raises(DatabaseUnavailable, match="无法使用配置账号登录目标数据库"):
            await create_database(config, for_test=True)
    assert failed_attempts == [config.database.name]
    await _assert_initialization_was_rolled_back(config, target.path)
    await create_database(config, for_test=True)
    status = _humanctl("status", "--config", str(target.path))
    assert status.returncode == 0, status.stderr
    async with connect(config) as conn:
        identity, events = await _initial_rows(conn)
        assert len(identity) == 1
        assert [row[0] for row in events] == ["system.db_created"]
