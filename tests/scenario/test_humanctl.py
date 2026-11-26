import asyncio
from functools import partial
from importlib.resources import as_file, files
from pathlib import Path
from shutil import copytree

import pytest
from psycopg import AsyncConnection
from psycopg.rows import TupleRow
from typer.testing import CliRunner

from human.cli import main as cli
from human.cli.main import app
from human.config import load_config
from human.core.environment import Environment
from human.store import migrate
from human.store.db import connect


@pytest.fixture(autouse=True)
def use_test_database_configs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "load_config", partial(load_config, read_dotenv=False, for_test=True))


def _add_pending_migration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[int, int]:
    resources = tmp_path / "package"
    directory = resources / "store" / "migrations"
    with as_file(files("human").joinpath("store", "migrations")) as source:
        copytree(source, directory)
    versions = [int(path.name.partition("_")[0]) for path in directory.glob("*.sql")]
    next_version = max(versions) + 1
    (directory / f"{next_version:04d}_pending_test.sql").write_text(
        "CREATE TABLE public.test_pending_migration (id int PRIMARY KEY);"
    )
    monkeypatch.setattr(migrate, "files", lambda _: resources)
    return len(versions), next_version


async def _migration_state(conn: AsyncConnection[TupleRow]) -> TupleRow | None:
    return await (
        await conn.execute(
            """
            SELECT
                ARRAY(SELECT tablename FROM pg_catalog.pg_tables
                      WHERE schemaname = 'public' ORDER BY tablename),
                ARRAY(SELECT version FROM public.schema_migrations ORDER BY version),
                ARRAY(SELECT event_id FROM public.domain_events ORDER BY seq)
            """
        )
    ).fetchone()


@pytest.mark.asyncio
async def test_status_exit_codes_and_no_passwords(database_factory, tmp_path, monkeypatch) -> None:
    production = await database_factory(Environment.PRODUCTION)
    password = production.config.require_database_password().get_secret_value()

    runner = CliRunner()
    normal = await asyncio.to_thread(
        runner.invoke, app, ["--config", str(production.path), "status"]
    )
    assert normal.exit_code == 0, normal.output
    assert "数据库：正常" in normal.output
    assert "当前北京时间" in normal.output
    assert "她的模式：暂停" in normal.output
    assert "最后心跳：无" in normal.output

    mismatch = production.path.with_name("mismatch.toml")
    mismatch.write_text(
        production.path.read_text().replace(
            'environment = "production"', 'environment = "rehearsal"'
        )
    )
    monkeypatch.setenv("HUMAN_DB_PASSWORD_REHEARSAL", password)
    refused = await asyncio.to_thread(runner.invoke, app, ["status", "--config", str(mismatch)])
    assert refused.exit_code == 3, refused.output
    assert "数据库环境与配置不一致" in refused.output

    uninitialized = await database_factory(initialize=False)
    monkeypatch.setenv("HUMAN_CONFIG", str(uninitialized.path))
    missing = await asyncio.to_thread(runner.invoke, app, ["status"])
    assert missing.exit_code == 4, missing.output
    assert "数据库尚未初始化" in missing.output

    existing, _ = _add_pending_migration(tmp_path, monkeypatch)
    async with connect(production.config) as conn:
        assert await migrate.migration_status(conn) == (existing, existing + 1)
        before = await _migration_state(conn)
        refused_migration = await asyncio.to_thread(
            runner.invoke, app, ["db", "migrate", "--config", str(mismatch)]
        )
        assert refused_migration.exit_code == 3, refused_migration.output
        assert "数据库环境与配置不一致" in refused_migration.output
        assert await _migration_state(conn) == before

    for output in (normal.output, refused.output, missing.output, refused_migration.output):
        assert password not in output
        assert uninitialized.config.require_database_password().get_secret_value() not in output


@pytest.mark.asyncio
async def test_migrate_event_is_recorded_once_and_status_shows_pending(
    database_factory, tmp_path, monkeypatch
) -> None:
    sandbox = await database_factory()
    existing, next_version = _add_pending_migration(tmp_path, monkeypatch)
    runner = CliRunner()

    status = await asyncio.to_thread(runner.invoke, app, ["status", "--config", str(sandbox.path)])
    assert status.exit_code == 0, status.output
    assert f"迁移 {existing}/{existing + 1}，待执行 1" in status.output

    args = ["db", "migrate", "--config", str(sandbox.path)]
    for expected in ("已执行 1 项迁移", "没有待执行的迁移"):
        result = await asyncio.to_thread(runner.invoke, app, args)
        assert result.exit_code == 0, result.output
        assert expected in result.output

    async with connect(sandbox.config) as conn:
        assert await (
            await conn.execute(
                "SELECT event_type, world_time, payload FROM public.domain_events ORDER BY seq"
            )
        ).fetchall() == [
            ("system.db_created", sandbox.config.clock.start, {}),
            ("system.migrated", sandbox.config.clock.start, {"version": next_version}),
        ]
