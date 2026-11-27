from pathlib import Path
from shutil import copyfile

import pytest

from human.config import load_config
from human.core.environment import Environment
from human.core.errors import ConfigError

_TEMPLATE = """environment = "{environment}"
character = "jiang-haiyi"
[clock]
mode = "{clock}"
{clock_fields}
[database]
host = "127.0.0.1"
port = 55432
name = "human_{environment}"
user = "human_{environment}"
{database_fields}
{extra}
"""


@pytest.mark.parametrize(
    ("environment", "clock", "options", "message"),
    [
        ("sandbox", "real", {}, "必须使用 sim 时钟"),
        ("production", "sim", {}, "必须使用 real 时钟"),
        (
            "rehearsal",
            "real",
            {"extra": '[channels.qq]\nenabled = true\ncredential_dir = "qq"'},
            "只有 QQ 验收和正式环境",
        ),
        ("production", "real", {"extra": "[channels.qq]\nenabled = true"}, "credential_dir"),
        (
            "production",
            "real",
            {"clock_fields": 'start = "2026-11-26T08:00:00+08:00"'},
            "真实时钟不能设置",
        ),
        ("rehearsal", "real", {"extra": "[random]\nseed = 4"}, "真实时钟不能设置"),
        ("sandbox", "sim", {"database_fields": "typo = 1"}, "未知字段"),
    ],
)
def test_invalid_config(
    tmp_path: Path,
    environment: str,
    clock: str,
    options: dict[str, str],
    message: str,
) -> None:
    values = {"clock_fields": "", "database_fields": "", "extra": ""} | options
    path = tmp_path / "config.toml"
    path.write_text(_TEMPLATE.format(environment=environment, clock=clock, **values))
    with pytest.raises(ConfigError, match=message):
        load_config(path, read_dotenv=False)


def test_password_is_only_available_explicitly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "use-only-for-this-test"
    monkeypatch.setenv("HUMAN_DB_PASSWORD_SANDBOX", secret)
    path = tmp_path / "config.toml"
    copyfile("config/llm.toml", tmp_path / "llm.toml")
    copyfile("config/runtime.toml", tmp_path / "runtime.toml")
    path.write_text(
        _TEMPLATE.format(
            environment="sandbox", clock="sim", clock_fields="", database_fields="", extra=""
        )
    )
    monkeypatch.setenv("HUMAN_CONFIG", str(path))
    config = load_config(read_dotenv=False)
    assert config.environment == Environment.SANDBOX
    assert config.require_database_password().get_secret_value() == secret
    assert all(
        secret not in exported
        for exported in (
            repr(config),
            str(config),
            repr(config.model_dump()),
            config.model_dump_json(),
        )
    )
    assert "password" not in config.model_dump_json()


@pytest.mark.parametrize("field", ["name", "user"])
def test_business_database_requires_the_environment_name(tmp_path: Path, field: str) -> None:
    path = tmp_path / "config.toml"
    config = _TEMPLATE.format(
        environment="sandbox", clock="sim", clock_fields="", database_fields="", extra=""
    )
    path.write_text(config.replace(f'{field} = "human_sandbox"', f'{field} = "human_rehearsal"'))
    with pytest.raises(ConfigError, match="human_sandbox"):
        load_config(path, read_dotenv=False)


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("human_test_" + 14 * "界" + "a", "53"),
        ("human_test_example__creating", "__creating"),
    ],
)
def test_final_database_name_rejects_long_or_reserved_names(
    tmp_path: Path, name: str, message: str
) -> None:
    path = tmp_path / "config.toml"
    content = _TEMPLATE.format(
        environment="sandbox", clock="sim", clock_fields="", database_fields="", extra=""
    )
    path.write_text(
        content.replace('name = "human_sandbox"', f'name = "{name}"').replace(
            'user = "human_sandbox"', 'user = "human_test_config"'
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match=message):
        load_config(path, read_dotenv=False, for_test=True)
