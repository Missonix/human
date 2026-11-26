import asyncio
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import pytest
from typer.testing import CliRunner

from human.cli.main import app
from human.core.environment import Environment
from human.store import migrate
from human.store.db import connect


def _humanctl(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(Path(sys.executable).with_name("humanctl")), *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )


@pytest.mark.asyncio
async def test_status_exit_codes_and_no_passwords(database_factory, monkeypatch) -> None:
    production = await database_factory(Environment.PRODUCTION)
    password = production.config.require_database_password().get_secret_value()

    normal = _humanctl("--config", str(production.path), "status")
    assert normal.returncode == 0, normal.stderr
    assert "数据库：正常" in normal.stdout
    assert "当前北京时间" in normal.stdout
    assert "她的模式：暂停" in normal.stdout
    assert "最后心跳：无" in normal.stdout

    mismatch = production.path.with_name("mismatch.toml")
    mismatch.write_text(
        production.path.read_text().replace(
            'environment = "production"', 'environment = "rehearsal"'
        )
    )
    monkeypatch.setenv("HUMAN_DB_PASSWORD_REHEARSAL", password)
    refused = _humanctl("status", "--config", str(mismatch))
    assert refused.returncode == 3, refused.stderr
    assert "数据库环境与配置不一致" in refused.stderr
    refused_migration = _humanctl("db", "migrate", "--config", str(mismatch))
    assert refused_migration.returncode == 3, refused_migration.stderr
    assert "数据库环境与配置不一致" in refused_migration.stderr

    uninitialized = await database_factory(initialize=False)
    monkeypatch.setenv("HUMAN_CONFIG", str(uninitialized.path))
    missing = _humanctl("status")
    assert missing.returncode == 4, missing.stderr
    assert "数据库尚未初始化" in missing.stderr
    for result in (normal, refused, refused_migration, missing):
        assert password not in result.stdout + result.stderr
        assert uninitialized.config.require_database_password().get_secret_value() not in (
            result.stdout + result.stderr
        )

    async with connect(production.config) as conn:
        assert await (
            await conn.execute("SELECT event_type FROM public.domain_events ORDER BY seq")
        ).fetchall() == [("system.db_created",)]


@pytest.mark.asyncio
async def test_migrate_event_is_recorded_once_and_status_shows_pending(
    database_factory, tmp_path, monkeypatch
) -> None:
    sandbox = await database_factory()
    resources = tmp_path / "package"
    directory = resources / "store" / "migrations"
    directory.mkdir(parents=True)
    first = files("human").joinpath("store", "migrations", "0001_init.sql")
    (directory / first.name).write_bytes(first.read_bytes())
    (directory / "0002_example.sql").write_text("CREATE TABLE public.example (id int PRIMARY KEY);")
    monkeypatch.setattr(migrate, "files", lambda _: resources)
    runner = CliRunner()

    status = await asyncio.to_thread(runner.invoke, app, ["status", "--config", str(sandbox.path)])
    assert status.exit_code == 0, status.output
    assert "迁移 1/2，待执行 1" in status.output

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
            ("system.migrated", sandbox.config.clock.start, {"version": 2}),
        ]
