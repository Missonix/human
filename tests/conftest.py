from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime
from importlib import import_module
from itertools import count
from pathlib import Path
from secrets import token_hex
from shutil import copyfile
from typing import Protocol

import pytest
import pytest_asyncio
from psycopg import sql

from human.config import Config, DatabaseConfig, load_config
from human.core.environment import ClockMode, Environment
from human.core.errors import DatabaseUnavailable
from human.store.db import connect_admin
from human.store.provision import (
    _PROVISION_LOCK,
    TEST_PREFIX,
    TEST_SUITE_LOCK,
    create_database,
)

_LAYERS = {"unit", "db", "scenario", "live"}
_SIM_START = "2026-11-26T08:00:00+08:00"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    tests = Path(__file__).parent
    for item in items:
        layer = item.path.relative_to(tests).parts[0]
        if layer in _LAYERS:
            item.add_marker(getattr(pytest.mark, layer))


@pytest.fixture(scope="session")
def native_onnx_error() -> type[Exception]:
    try:
        return import_module("onnxruntime.capi.onnxruntime_pybind11_state").EPFail
    except ImportError:
        return type(
            "EPFail", (Exception,), {"__module__": "onnxruntime.capi.onnxruntime_pybind11_state"}
        )


@dataclass(frozen=True)
class TestDatabase:
    path: Path
    config: Config


class DatabaseFactory(Protocol):
    async def __call__(
        self,
        environment: Environment = Environment.SANDBOX,
        *,
        character: str = "jiang-haiyi",
        initialize: bool = True,
        provision: bool = True,
        as_of: datetime | None = None,
        seed: int = 42,
    ) -> TestDatabase: ...


@pytest.fixture(scope="session")
def test_database_suffix() -> str:
    return token_hex(12)


@pytest.fixture(scope="session")
def test_database_numbers() -> count[int]:
    return count()


def _check_test_names(config: Config) -> None:
    assert config.database.name.startswith(TEST_PREFIX), "测试库名必须以 human_test_ 开头"
    assert config.database.user.startswith(TEST_PREFIX), "测试账号必须以 human_test_ 开头"


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def active_database_tests() -> AsyncIterator[None]:
    maintenance = DatabaseConfig(
        host="127.0.0.1",
        port=55432,
        name=f"{TEST_PREFIX}maintenance",
        user=f"{TEST_PREFIX}maintenance",
    )
    try:
        async with connect_admin(maintenance) as admin:
            await admin.execute("SELECT pg_catalog.pg_advisory_lock_shared(%s)", (TEST_SUITE_LOCK,))
            yield
    except DatabaseUnavailable as error:
        pytest.fail(str(error), pytrace=False)


@pytest_asyncio.fixture
async def database_factory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    test_database_suffix: str,
    test_database_numbers: count[int],
    active_database_tests: None,
) -> AsyncIterator[DatabaseFactory]:
    created: list[Config] = []
    config_dir = Path(__file__).resolve().parents[1] / "config"
    for filename in ("llm.toml", "runtime.toml"):
        copyfile(config_dir / filename, tmp_path / filename)

    async def create(
        environment: Environment = Environment.SANDBOX,
        *,
        character: str = "jiang-haiyi",
        initialize: bool = True,
        provision: bool = True,
        as_of: datetime | None = None,
        seed: int = 42,
    ) -> TestDatabase:
        name = f"{TEST_PREFIX}{test_database_suffix}_{next(test_database_numbers)}"
        password = token_hex(24)
        monkeypatch.setenv(f"HUMAN_DB_PASSWORD_{environment.value.upper()}", password)
        path = tmp_path / f"{name}.toml"
        start = f'start = "{_SIM_START}"\n' if environment.clock_mode == ClockMode.SIM else ""
        random_section = (
            f"[random]\nseed = {seed}\n" if environment.clock_mode == ClockMode.SIM else ""
        )
        path.write_text(
            f'environment = "{environment.value}"\n'
            f'character = "{character}"\n'
            f'[clock]\nmode = "{environment.clock_mode.value}"\n{start}{random_section}'
            f'[database]\nhost = "127.0.0.1"\nport = 55432\nname = "{name}"\nuser = "{name}"\n',
            encoding="utf-8",
        )
        character_root = (
            Path(__file__).parent / "fixtures/characters" if character != "jiang-haiyi" else None
        )
        config = load_config(path, read_dotenv=False, for_test=True, character_root=character_root)
        _check_test_names(config)
        created.append(config)
        if not provision:
            return TestDatabase(path, config)
        try:
            if not initialize:
                ident = sql.Identifier(name)
                async with connect_admin(config.database) as admin:
                    await admin.execute(
                        "SELECT pg_catalog.pg_advisory_lock(%s)", (_PROVISION_LOCK,)
                    )
                    verifier = admin.pgconn.encrypt_password(
                        password.encode(), name.encode(), b"scram-sha-256"
                    ).decode()
                    await admin.execute(
                        sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                            ident, sql.Literal(verifier)
                        )
                    )
                    await admin.execute(
                        sql.SQL("CREATE DATABASE {} OWNER {} ALLOW_CONNECTIONS false").format(
                            ident, ident
                        )
                    )
                    async with admin.transaction():
                        await admin.execute(
                            sql.SQL("REVOKE CONNECT ON DATABASE {} FROM PUBLIC").format(ident)
                        )
                        await admin.execute(
                            sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS true").format(ident)
                        )
                    async with connect_admin(config.database, dbname=name) as extension_admin:
                        await extension_admin.execute("CREATE EXTENSION IF NOT EXISTS vector")
            else:
                await create_database(
                    config,
                    for_test=True,
                    confirm_production=environment == Environment.PRODUCTION,
                    as_of=as_of,
                )
        except DatabaseUnavailable as error:
            pytest.fail(str(error), pytrace=False)
        return TestDatabase(path, config)

    yield create

    if created:
        async with connect_admin(created[0].database) as admin:
            for config in created:
                _check_test_names(config)
                for name in (config.database.name, f"{config.database.name}__creating"):
                    await admin.execute(
                        sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(
                            sql.Identifier(name)
                        )
                    )
            for config in created:
                await admin.execute(
                    sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(config.database.user))
                )


@pytest_asyncio.fixture
async def empty_database(database_factory: DatabaseFactory) -> Config:
    return (await database_factory(initialize=False)).config


@pytest_asyncio.fixture
async def sandbox_database(database_factory: DatabaseFactory) -> Config:
    return (await database_factory()).config
