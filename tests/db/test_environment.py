import asyncio
import subprocess
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime
from pathlib import Path

import pytest
from psycopg import AsyncConnection, Error, errors, sql
from psycopg.rows import TupleRow

from human.config import Config, load_config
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
from human.store.db import MAINTENANCE_DATABASE, connect, connect_admin
from human.store.provision import clean_test_databases, create_database


def _temporary(config: Config) -> str:
    return f"{config.database.name}__creating"


async def _catalog_database(admin: AsyncConnection[TupleRow], name: str) -> TupleRow | None:
    return await (
        await admin.execute(
            """
            SELECT oid, pg_get_userbyid(datdba), datallowconn, datconnlimit, datacl::text
            FROM pg_catalog.pg_database WHERE datname = %s
            """,
            (name,),
        )
    ).fetchone()


async def _resources(admin: AsyncConnection[TupleRow], config: Config) -> tuple[bool, bool, bool]:
    role = await (
        await admin.execute(
            "SELECT rolname FROM pg_catalog.pg_roles WHERE rolname = %s", (config.database.user,)
        )
    ).fetchone()
    return (
        await _catalog_database(admin, config.database.name) is not None,
        await _catalog_database(admin, _temporary(config)) is not None,
        role is not None,
    )


async def _create_role(admin: AsyncConnection[TupleRow], config: Config) -> None:
    user = config.database.user
    verifier = admin.pgconn.encrypt_password(
        config.require_database_password().get_secret_value().encode(),
        user.encode(),
        b"scram-sha-256",
    ).decode()
    await admin.execute(
        sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
            sql.Identifier(user), sql.Literal(verifier)
        )
    )


async def _create_temporary(
    admin: AsyncConnection[TupleRow], config: Config, *, owner: str | None = None
) -> None:
    await admin.execute(
        sql.SQL("CREATE DATABASE {} OWNER {} ALLOW_CONNECTIONS false").format(
            sql.Identifier(_temporary(config)), sql.Identifier(owner or config.database.user)
        )
    )


async def _published_state(config: Config) -> tuple[list[TupleRow], list[TupleRow]]:
    async with connect(config) as conn:
        identity = await (await conn.execute("SELECT * FROM public.instance_identity")).fetchall()
        events = await (
            await conn.execute("SELECT event_type, event_id FROM public.domain_events ORDER BY seq")
        ).fetchall()
        return identity, events


async def _check_startup(config: Config) -> None:
    async with check(config):
        pass


def _track_maintenance(monkeypatch) -> list[AsyncConnection[TupleRow]]:
    sessions: list[AsyncConnection[TupleRow]] = []

    @asynccontextmanager
    async def track(settings, *, dbname=MAINTENANCE_DATABASE, read_dotenv=True):
        async with connect_admin(settings, dbname=dbname, read_dotenv=read_dotenv) as admin:
            if dbname == MAINTENANCE_DATABASE:
                sessions.append(admin)
            yield admin

    monkeypatch.setattr(provision, "connect_admin", track)
    return sessions


async def _terminate_maintenance(config: Config, session: AsyncConnection[TupleRow]) -> None:
    pid = session.info.backend_pid
    async with connect_admin(config.database) as admin:
        assert pid != admin.info.backend_pid
        assert await (
            await admin.execute("SELECT pg_terminate_backend(%s, 2000)", (pid,))
        ).fetchone() == (True,)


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
@pytest.mark.parametrize("allow_connections", [False, True])
async def test_repeat_create_leaves_database_connection_settings_untouched(
    sandbox_database: Config, allow_connections: bool
) -> None:
    config = sandbox_database
    original = await _published_state(config)
    async with connect_admin(config.database) as admin:
        await admin.execute(
            sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS {} CONNECTION LIMIT 7").format(
                sql.Identifier(config.database.name), sql.Literal(allow_connections)
            )
        )
        before = await _catalog_database(admin, config.database.name)
        match = "数据库已存在" if allow_connections else "无法核验的同名库"
        with pytest.raises(HumanError, match=match):
            await create_database(config, for_test=True)
        assert await _catalog_database(admin, config.database.name) == before
        assert await _resources(admin, config) == (True, False, True)
    if allow_connections:
        assert await _published_state(config) == original


@pytest.mark.asyncio
async def test_create_rejects_role_that_owns_another_database(database_factory) -> None:
    existing = (await database_factory()).config
    unused = (await database_factory(provision=False)).config
    reused = existing.model_copy(
        update={"database": existing.database.model_copy(update={"name": unused.database.name})}
    )
    with pytest.raises(ConfigError, match=f"已拥有其他数据库.*{existing.database.name}"):
        await create_database(reused, for_test=True)
    await _check_startup(existing)
    async with connect_admin(unused.database) as admin:
        assert await _resources(admin, unused) == (False, False, False)


@pytest.mark.asyncio
async def test_create_preflights_existing_role_password(database_factory, monkeypatch) -> None:
    fixture = await database_factory(provision=False)
    wrong_password = "m0-preflight-wrong-test-password"
    monkeypatch.setenv("HUMAN_DB_PASSWORD_SANDBOX", wrong_password)
    config = load_config(fixture.path, read_dotenv=False, for_test=True)
    async with connect_admin(config.database) as admin:
        await _create_role(admin, fixture.config)
        with pytest.raises(
            ConfigError, match="现有数据库账号无法登录 postgres.*数据库认证失败"
        ) as exc:
            await create_database(config, for_test=True)
        assert wrong_password not in str(exc.value)
        assert fixture.config.require_database_password().get_secret_value() not in str(exc.value)
        assert await _resources(admin, config) == (False, False, True)


@pytest.mark.asyncio
async def test_create_preflight_keeps_the_existing_roles_connection_limit_error(
    database_factory,
) -> None:
    config = (await database_factory(provision=False)).config
    async with connect_admin(config.database) as admin:
        await _create_role(admin, config)
        await admin.execute(
            sql.SQL("ALTER ROLE {} CONNECTION LIMIT 0").format(sql.Identifier(config.database.user))
        )
        with pytest.raises(
            ConfigError, match="现有数据库账号无法登录 postgres.*数据库连接数已满"
        ) as exc:
            await create_database(config, for_test=True)
        assert config.require_database_password().get_secret_value() not in str(exc.value)
        assert await _resources(admin, config) == (False, False, True)


@pytest.mark.asyncio
async def test_connect_reports_authentication_failure_without_exposing_password(
    database_factory, monkeypatch
) -> None:
    fixture = await database_factory()
    wrong_password = "m0-not-the-test-db-password"
    monkeypatch.setenv("HUMAN_DB_PASSWORD_SANDBOX", wrong_password)
    config = load_config(fixture.path, read_dotenv=False, for_test=True)
    with pytest.raises(DatabaseUnavailable, match="数据库认证失败.*账号和密码") as exc:
        await _check_startup(config)
    assert wrong_password not in str(exc.value)
    assert "make db-up" not in str(exc.value)


@pytest.mark.asyncio
async def test_connect_reports_a_full_database(sandbox_database: Config) -> None:
    async with connect_admin(sandbox_database.database) as admin:
        await admin.execute(
            sql.SQL("ALTER DATABASE {} CONNECTION LIMIT 0").format(
                sql.Identifier(sandbox_database.database.name)
            )
        )
        with pytest.raises(DatabaseUnavailable, match="连接数已满"):
            await _check_startup(sandbox_database)


@pytest.mark.asyncio
@pytest.mark.parametrize("environment_role_is_member", [False, True])
async def test_create_refuses_role_membership_in_either_direction(
    database_factory, environment_role_is_member: bool
) -> None:
    config = (await database_factory(provision=False)).config
    group = (await database_factory(Environment.REHEARSAL, provision=False)).config
    group_role = sql.Identifier(group.database.user)
    login_role = sql.Identifier(config.database.user)
    async with connect_admin(config.database) as admin:
        await _create_role(admin, config)
        await _create_role(admin, group)
        granted, member = (
            (group_role, login_role) if environment_role_is_member else (login_role, group_role)
        )
        await admin.execute(sql.SQL("GRANT {} TO {}").format(granted, member))
        with pytest.raises(ConfigError, match=f"关联了角色.*{group.database.user}"):
            await create_database(config, for_test=True)
        assert await _resources(admin, config) == (False, False, True)


@pytest.mark.asyncio
async def test_existing_role_cannot_connect_to_another_project_database(
    database_factory, monkeypatch
) -> None:
    config = (await database_factory(provision=False)).config
    other = (await database_factory(Environment.REHEARSAL)).config
    # Exercise the real privilege check on a test stand-in for the rehearsal database.
    monkeypatch.setitem(provision._PROJECT_DATABASES, Environment.REHEARSAL, other.database.name)
    async with connect_admin(config.database) as admin:
        await _create_role(admin, config)
        await admin.execute(
            sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(
                sql.Identifier(other.database.name), sql.Identifier(config.database.user)
            )
        )
        with pytest.raises(ConfigError, match=f"可以连接其他环境数据库.*{other.database.name}"):
            await create_database(config, for_test=True)
        assert await _resources(admin, config) == (False, False, True)


@pytest.mark.asyncio
async def test_new_role_is_rolled_back_when_another_project_database_allows_public_connect(
    database_factory, monkeypatch
) -> None:
    config = (await database_factory(provision=False)).config
    other = (await database_factory(Environment.REHEARSAL)).config
    monkeypatch.setitem(provision._PROJECT_DATABASES, Environment.REHEARSAL, other.database.name)
    async with connect_admin(config.database) as admin:
        try:
            await admin.execute(
                sql.SQL("GRANT CONNECT ON DATABASE {} TO PUBLIC").format(
                    sql.Identifier(other.database.name)
                )
            )
            with pytest.raises(ConfigError, match=f"可以连接其他环境数据库.*{other.database.name}"):
                await create_database(config, for_test=True)
            assert await _resources(admin, config) == (False, False, False)
        finally:
            await admin.execute(
                sql.SQL("REVOKE CONNECT ON DATABASE {} FROM PUBLIC").format(
                    sql.Identifier(other.database.name)
                )
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("has_temporary", [False, True])
async def test_retry_rebuilds_its_own_interrupted_temporary_database(
    database_factory, has_temporary: bool
) -> None:
    config = (await database_factory(provision=False)).config
    async with connect_admin(config.database) as admin:
        await _create_role(admin, config)
        if has_temporary:
            await _create_temporary(admin, config)
            earlier = await _catalog_database(admin, _temporary(config))
            assert earlier
        await create_database(config, for_test=True)
        assert await _resources(admin, config) == (True, False, True)
        if has_temporary:
            published = await _catalog_database(admin, config.database.name)
            assert published and published[0] != earlier[0]
    identity, events = await _published_state(config)
    assert len(identity) == 1
    assert [event[0] for event in events] == ["system.db_created"]


@pytest.mark.asyncio
async def test_create_leaves_another_owners_temporary_database_alone(database_factory) -> None:
    config = (await database_factory(provision=False)).config
    other = (await database_factory(Environment.REHEARSAL, provision=False)).config
    async with connect_admin(config.database) as admin:
        await _create_role(admin, other)
        await _create_temporary(admin, config, owner=other.database.user)
        before = await _catalog_database(admin, _temporary(config))
        with pytest.raises(ConfigError, match="临时库的所有者与配置账号不一致"):
            await create_database(config, for_test=True)
        assert await _catalog_database(admin, _temporary(config)) == before
        assert await _resources(admin, config) == (False, True, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("role_preexisted", [False, True])
@pytest.mark.parametrize(
    "failure_stage",
    ["role_ready", "temporary_created", "temporary_open", "extension_installed", "initialized"],
)
async def test_failure_before_rename_cleans_up_only_new_resources(
    database_factory, role_preexisted: bool, failure_stage: str
) -> None:
    config = (await database_factory(provision=False)).config

    async def interrupt(step: str) -> None:
        if step == failure_stage:
            raise RuntimeError("测试注入初始化中断")

    async with connect_admin(config.database) as admin:
        if role_preexisted:
            await _create_role(admin, config)
        with pytest.raises(RuntimeError, match="测试注入初始化中断"):
            await create_database(config, for_test=True, on_step=interrupt)
        assert await _resources(admin, config) == (False, False, role_preexisted)
        await create_database(config, for_test=True)
        assert await _resources(admin, config) == (True, False, True)
        await _check_startup(config)


@pytest.mark.asyncio
async def test_disconnected_maintenance_session_is_replaced_to_clean_up_before_rename(
    database_factory, monkeypatch
) -> None:
    config = (await database_factory(provision=False)).config

    with monkeypatch.context() as context:
        sessions = _track_maintenance(context)

        async def interrupt(step: str) -> None:
            if step == "initialized":
                await _terminate_maintenance(config, sessions[0])
                raise RuntimeError("测试注入初始化中断")

        with pytest.raises(RuntimeError, match="测试注入初始化中断$"):
            await create_database(config, for_test=True, on_step=interrupt)

    assert len(sessions) == 2
    async with connect_admin(config.database) as admin:
        assert await _resources(admin, config) == (False, False, False)
        await create_database(config, for_test=True)
        assert await _resources(admin, config) == (True, False, True)
    await _check_startup(config)


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["before-create", "replaced-oid", "owned-oid"])
async def test_create_recovery_removes_only_the_temporary_oid_it_created(
    database_factory, monkeypatch, scenario: str
) -> None:
    config = (await database_factory(provision=False)).config
    temporary_name = _temporary(config)
    assert temporary_name.startswith("human_test_")
    async with connect_admin(config.database) as admin:
        await _create_role(admin, config)
    competitor: TupleRow | None = None

    with monkeypatch.context() as context:
        sessions = _track_maintenance(context)

        async def interrupt(step: str) -> None:
            nonlocal competitor
            target_step = "role_ready" if scenario == "before-create" else "temporary_created"
            if step != target_step:
                return
            if scenario != "owned-oid":
                await sessions[0].close()
            async with connect_admin(config.database) as admin:
                if scenario != "owned-oid":
                    await admin.execute(
                        "SELECT pg_catalog.pg_advisory_lock(%s)", (provision._PROVISION_LOCK,)
                    )
                original = await _catalog_database(admin, temporary_name)
                if scenario == "before-create":
                    assert original is None
                else:
                    assert original is not None
                if scenario == "replaced-oid":
                    await admin.execute(
                        sql.SQL("DROP DATABASE {}").format(sql.Identifier(temporary_name))
                    )
                if scenario != "owned-oid":
                    await _create_temporary(admin, config)
                    competitor = await _catalog_database(admin, temporary_name)
                    assert competitor is not None and competitor[1] == config.database.user
                    if original is not None:
                        assert competitor[0] != original[0]
            raise RuntimeError("测试注入临时库创建中断")

        with pytest.raises(RuntimeError, match="测试注入临时库创建中断$"):
            await create_database(config, for_test=True, on_step=interrupt)

    assert len(sessions) == 2
    async with connect_admin(config.database) as admin:
        assert await _catalog_database(admin, temporary_name) == competitor
        assert await _resources(admin, config) == (False, competitor is not None, True)
    await create_database(config, for_test=True)
    await _check_startup(config)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["rename_ack", "rename_ack_disconnected", "login"])
async def test_failure_after_rename_preserves_the_published_database(
    database_factory, monkeypatch, failure: str
) -> None:
    config = (await database_factory(provision=False)).config
    recorded: list[tuple[TupleRow | None, tuple[list[TupleRow], list[TupleRow]]]] = []
    sessions: list[AsyncConnection[TupleRow]] = []

    async def on_step(step: str) -> None:
        if step == "renamed":
            async with connect_admin(config.database) as admin:
                recorded.append(
                    (
                        await _catalog_database(admin, config.database.name),
                        await _published_state(config),
                    )
                )
            if failure == "rename_ack_disconnected":
                await _terminate_maintenance(config, sessions[0])
            if failure != "login":
                raise OSError("测试注入改名回执丢失")

    @asynccontextmanager
    async def fail_final_login(settings: Config, *, dbname: str | None = None):
        if dbname in {None, config.database.name}:
            raise DatabaseUnavailable("测试注入正式库连接失败")
        async with connect(settings, dbname=dbname) as conn:
            yield conn

    with monkeypatch.context() as context:
        if failure == "rename_ack_disconnected":
            sessions = _track_maintenance(context)
        if failure == "login":
            context.setattr(provision, "connect", fail_final_login)
        message = "已建成，但配置账号无法登录" if failure == "login" else "已建成，但未收到改名确认"
        with pytest.raises(HumanError, match=message) as exc:
            await create_database(config, for_test=True, on_step=on_step)
        if failure == "login":
            assert "测试注入正式库连接失败" in str(exc.value)

    if failure == "rename_ack_disconnected":
        assert len(sessions) == 2
    assert len(recorded) == 1
    original_catalog, original_rows = recorded[0]
    assert len(original_rows[0]) == 1
    assert [event[0] for event in original_rows[1]] == ["system.db_created"]
    async with connect_admin(config.database) as admin:
        assert await _resources(admin, config) == (True, False, True)
        assert await _catalog_database(admin, config.database.name) == original_catalog
        with pytest.raises(HumanError, match="数据库已存在"):
            await create_database(config, for_test=True)
        assert await _catalog_database(admin, config.database.name) == original_catalog
    assert await _published_state(config) == original_rows
    await _check_startup(config)


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmed_rejection", [False, True], ids=["lost-reply", "sqlstate"])
async def test_create_can_be_retried_after_rename_errors(
    database_factory, monkeypatch, confirmed_rejection: bool
) -> None:
    config = (await database_factory(provision=False)).config
    temporary_name = _temporary(config)
    assert temporary_name.startswith("human_test_")
    connections: list[AsyncConnection[TupleRow]] = []
    rename_attempts = 0

    async with AsyncExitStack() as stack:
        context = stack.enter_context(monkeypatch.context())
        sessions = _track_maintenance(context)

        async def inject_rename_error(step: str) -> None:
            if step == "before_rename" and confirmed_rejection:
                conn = await stack.enter_async_context(connect(config, dbname=temporary_name))
                connections.append(conn)
            if step == "connections_closed":
                admin = sessions[0]
                execute = admin.execute

                async def execute_until_rename(query, *args, **kwargs):
                    nonlocal rename_attempts
                    if isinstance(query, sql.Composable) and " RENAME TO " in query.as_string():
                        rename_attempts += 1
                        if confirmed_rejection:
                            # Keep reconnects real, but avoid PostgreSQL's internal wait on all retries.
                            pid = connections[-1].info.backend_pid
                            current = await execute(
                                "SELECT datname FROM pg_catalog.pg_stat_activity WHERE pid = %s",
                                (pid,),
                            )
                            assert await current.fetchone() == (temporary_name,)
                            raise errors.ObjectInUse("测试注入 PostgreSQL 拒绝改名")
                        await admin.close()
                    return await execute(query, *args, **kwargs)

                context.setattr(admin, "execute", execute_until_rename)

        expected_error, message = (
            (errors.ObjectInUse, "测试注入 PostgreSQL 拒绝改名")
            if confirmed_rejection
            else (HumanError, "改名未生效，临时库仍在")
        )
        with pytest.raises(expected_error, match=message):
            await create_database(config, for_test=True, on_step=inject_rename_error)

    assert rename_attempts == (4 if confirmed_rejection else 1)
    assert len(connections) == (4 if confirmed_rejection else 0)
    assert len(sessions) == 2  # Recovery reacquires the lock on a new session.
    async with connect_admin(config.database) as admin:
        assert await _resources(admin, config) == (
            False,
            not confirmed_rejection,
            not confirmed_rejection,
        )
        await create_database(config, for_test=True)
        assert await _resources(admin, config) == (True, False, True)
    identity, events = await _published_state(config)
    assert len(identity) == len(events) == 1


@pytest.mark.asyncio
async def test_create_terminates_an_idle_temporary_owner_connection_before_rename(
    database_factory,
) -> None:
    config = (await database_factory(provision=False)).config
    temporary_name = _temporary(config)
    assert temporary_name.startswith("human_test_")
    sessions: list[AsyncConnection[TupleRow]] = []
    async with AsyncExitStack() as stack:

        async def add_idle_connection(step: str) -> None:
            if step == "connections_closed":
                owner = await stack.enter_async_context(connect(config, dbname=temporary_name))
                assert owner.info.dbname == temporary_name
                assert (await (await owner.execute("SELECT 1")).fetchone()) == (1,)
                sessions.append(owner)

        await create_database(config, for_test=True, on_step=add_idle_connection)
        assert len(sessions) == 1
        with pytest.raises(Error):
            await sessions[0].execute("SELECT 1")
    await _check_startup(config)


@pytest.mark.asyncio
async def test_create_can_rename_after_an_enumerated_session_exits_on_its_own(
    database_factory,
) -> None:
    config = (await database_factory(provision=False)).config
    temporary_name = _temporary(config)
    assert temporary_name.startswith("human_test_")
    owner: AsyncConnection[TupleRow] | None = None
    exited_after_enumeration = False

    async with AsyncExitStack() as stack:

        async def close_after_enumeration(step: str) -> None:
            nonlocal owner, exited_after_enumeration
            if step == "connections_closed":
                owner = await stack.enter_async_context(connect(config, dbname=temporary_name))
            if step == "sessions_enumerated" and not exited_after_enumeration:
                assert owner is not None
                pid = owner.info.backend_pid
                await owner.close()
                async with connect_admin(config.database) as admin:
                    async with asyncio.timeout(1):
                        while await (
                            await admin.execute(
                                "SELECT pid FROM pg_catalog.pg_stat_activity WHERE pid = %s", (pid,)
                            )
                        ).fetchone():
                            await asyncio.sleep(0.01)
                exited_after_enumeration = True

        await create_database(config, for_test=True, on_step=close_after_enumeration)

    assert exited_after_enumeration
    await _check_startup(config)


@pytest.mark.asyncio
async def test_create_cleans_up_if_reconnecting_sessions_do_not_drain(
    database_factory, monkeypatch
) -> None:
    config = (await database_factory(provision=False)).config
    temporary_name = _temporary(config)
    assert temporary_name.startswith("human_test_")
    connections = 0
    monkeypatch.setattr(provision, "_DISCONNECT_TIMEOUT", 0.25)

    async with AsyncExitStack() as stack:

        async def reconnect_after_enumeration(step: str) -> None:
            nonlocal connections
            if step == "before_rename":
                pytest.fail("临时库仍有会话时不应尝试改名")
            if step in {"connections_closed", "sessions_enumerated"}:
                await stack.enter_async_context(connect(config, dbname=temporary_name))
                connections += 1

        with pytest.raises(HumanError, match="等待临时数据库的会话断开超时"):
            await asyncio.wait_for(
                create_database(config, for_test=True, on_step=reconnect_after_enumeration),
                timeout=3,
            )

    assert connections > 1
    async with connect_admin(config.database) as admin:
        assert await _resources(admin, config) == (False, False, False)
    await create_database(config, for_test=True)
    await _check_startup(config)


@pytest.mark.asyncio
async def test_other_account_cannot_connect_before_or_after_temporary_database_opens(
    database_factory,
) -> None:
    config = (await database_factory(provision=False)).config
    outsider = (await database_factory(Environment.REHEARSAL)).config
    verified: list[str] = []

    async def verify_isolation(step: str) -> None:
        if step in {"temporary_created", "temporary_open"}:
            async with connect_admin(config.database) as admin:
                info = await _catalog_database(admin, _temporary(config))
                assert info is not None and info[2] == (step == "temporary_open")
            with pytest.raises(DatabaseUnavailable):
                async with connect(outsider, dbname=_temporary(config)):
                    pytest.fail("其他环境账号可以进入临时库")
            verified.append(step)

    await create_database(config, for_test=True, on_step=verify_isolation)
    assert verified == ["temporary_created", "temporary_open"]


@pytest.mark.asyncio
async def test_cleanup_skips_unowned_database_and_role_with_other_objects(database_factory) -> None:
    protected = (await database_factory(provision=False)).config
    dependent = (await database_factory(provision=False)).config
    removable = (await database_factory()).config
    protected_name = sql.Identifier(protected.database.name)
    async with connect_admin(protected.database) as admin:
        await admin.execute(sql.SQL("CREATE DATABASE {} OWNER postgres").format(protected_name))
        await _create_role(admin, dependent)
        async with connect_admin(protected.database, dbname=protected.database.name) as conn:
            await conn.execute("CREATE TABLE public.cleanup_dependency (id integer)")
            await conn.execute(
                sql.SQL("ALTER TABLE public.cleanup_dependency OWNER TO {}").format(
                    sql.Identifier(dependent.database.user)
                )
            )
        prefix = protected.database.name.rsplit("_", 1)[0] + "_"
        before = await _catalog_database(admin, protected.database.name)
        result = await provision._clean_test_resources(admin, prefix=prefix)
        assert result == (1, 1, (protected.database.name,), (dependent.database.user,))
        assert await _catalog_database(admin, protected.database.name) == before
        assert await _resources(admin, removable) == (False, False, False)
        assert await _resources(admin, dependent) == (False, False, True)


@pytest.mark.asyncio
async def test_business_cli_rejects_test_names(database_factory) -> None:
    target = await database_factory(provision=False)
    result = subprocess.run(
        [
            str(Path(sys.executable).with_name("humanctl")),
            "db",
            "create",
            "--config",
            str(target.path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert result.returncode == 1
    assert "human_test_" in result.stderr
    async with connect_admin(target.config.database) as admin:
        assert await _resources(admin, target.config) == (False, False, False)


@pytest.mark.asyncio
async def test_concurrent_create_publishes_exactly_one_database(database_factory) -> None:
    config = (await database_factory(provision=False)).config
    results = await asyncio.gather(
        create_database(config, for_test=True),
        create_database(config, for_test=True),
        return_exceptions=True,
    )
    assert results.count(None) == 1
    rejected = next(result for result in results if result is not None)
    assert isinstance(rejected, HumanError) and "数据库已存在" in str(rejected)
    identity, events = await _published_state(config)
    assert len(identity) == 1
    assert len(events) == 1
