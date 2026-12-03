from json import dumps
from pathlib import Path
from shutil import copyfile
from tomllib import loads

import pytest
from pydantic import ValidationError

from human.config import RuntimeConfig, SocialConfig, load_config
from human.core.environment import Environment
from human.core.errors import ConfigError
from human.social.models import SignalKind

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
    "route",
    [
        "https://others.example/rss",
        "//others.example/rss",
        "/foo/../bar",
        "/%2e%2e/bar",
        "/news#top",
        "/news\\items",
        "?q=news",
        "/",
    ],
)
def test_load_config_rejects_an_invalid_rsshub_route(tmp_path: Path, route: str) -> None:
    path = _rsshub_config(tmp_path, rsshub_route=route)
    with pytest.raises(ConfigError, match="rsshub_route"):
        load_config(path, read_dotenv=False)


def test_load_config_accepts_a_relative_rsshub_route_with_query(tmp_path: Path) -> None:
    route = "/zhihu/hot?limit=5"
    config = load_config(_rsshub_config(tmp_path, rsshub_route=route), read_dotenv=False)
    assert config.runtime.rsshub_route == route


@pytest.mark.parametrize(
    "base_url",
    [
        "rsshub.local:1200",
        "http:///rss",
        "ftp://rsshub.local",
        "http://[::1",
        "http://rsshub.local:bad",
        "http://rsshub.local:65536",
        "https://rsshub.local/base?limit=5",
        "https://rsshub.local/base#",
    ],
)
def test_load_config_rejects_an_invalid_rsshub_base_url(tmp_path: Path, base_url: str) -> None:
    path = _rsshub_config(tmp_path, rsshub_base_url=base_url)
    with pytest.raises(ConfigError, match="rsshub_base_url"):
        load_config(path, read_dotenv=False)


def test_load_config_accepts_a_rsshub_base_url_with_path_prefix(tmp_path: Path) -> None:
    base_url = "https://rsshub.local:1200/feeds"
    config = load_config(_rsshub_config(tmp_path, rsshub_base_url=base_url), read_dotenv=False)
    assert config.runtime.rsshub_base_url == base_url


def test_social_defaults_match_the_explicit_runtime_configuration() -> None:
    data = loads(Path("config/runtime.toml").read_text())
    social = load_config(Path("config/sandbox.toml"), read_dotenv=False).runtime.social
    assert social == SocialConfig()
    assert social.model_dump(exclude_unset=True) == SocialConfig().model_dump()
    assert RuntimeConfig.model_validate(data).social == social
    assert set(social.signal_scores.model_dump()) == {kind.value for kind in SignalKind}
    with pytest.raises(ValidationError, match="frozen_instance"):
        setattr(social.proactive, "unanswered_decay", 0.8)


@pytest.mark.parametrize(
    ("toml", "message"),
    [
        ("[social.mood]\nenergy_half_life_hour = 8", "Extra inputs"),
        ('[social.neglect]\nratio = "2.0"', "valid number"),
        ("[social.offense]\ntimeout_seconds = inf", "finite number"),
        ("[social.offense]\nmax_attempts = 3", "less than or equal to 2"),
        (
            "[social.stages.friend]\n"
            "promote = { familiarity = 42, affection = 20, trust = 36 }\n"
            "retain = { familiarity = 33, affection = 20, trust = 30 }",
            "晋升门槛",
        ),
        ("[social.stages]\ncold_exit_affection = -18", "负向关系"),
        ("[social.betrayal]\npost_ratio = 0.60", "保护期上限"),
        ("[social.betrayal]\nguarded_ratio = 0.75", "保护期上限"),
        ("[social.betrayal]\nguarded_days = 29", "greater than or equal to 30"),
        ("[social.neglect]\ndaily_affection_penalty = 0", "greater than 0"),
        ("[social.neglect]\nratio = 7", "7 天冷落"),
        (
            "[social.neglect]\n"
            "friend = { min_hours = 72, weight = 0.4 }\n"
            "close_friend = { min_hours = 36, weight = 0.4 }",
            "7 天冷落",
        ),
        (
            "[social.neglect]\n"
            "acquaintance = { min_hours = 96, weight = 1.0 }\n"
            "friend = { min_hours = 96, weight = 1.0 }\n"
            "close_friend = { min_hours = 96, weight = 1.0 }",
            "7 天冷落",
        ),
        ("[social.signal_scores.promise_broken]\ntrust = -101", "greater than or equal to -100"),
        ("[social.signal_scores.promise_broken]\ntrust = '-8'", "valid number"),
        ("[social.signal_scores.promise_broken]\nextra = 2", "Extra inputs"),
        ("[social.mood]\nenergy_half_life_hours = 0", "greater than 0"),
        (
            "[social.mood.reply_low]\npreferred_min = 1\npreferred_max = 3\nmax_messages = 2",
            "硬上限",
        ),
        ("[social.proactive]\nglobal_daily_limit = 0", "全局日上限"),
    ],
)
def test_social_config_rejects_invalid_nested_values(toml: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        RuntimeConfig.model_validate(loads(toml))


def test_social_config_accepts_the_same_initial_and_guarded_ceiling() -> None:
    config = RuntimeConfig.model_validate(loads("[social.betrayal]\npost_ratio = 0.50"))
    assert config.social.betrayal.post_ratio == config.social.betrayal.guarded_ratio == 0.50


def test_load_config_reports_invalid_social_parameters(tmp_path: Path) -> None:
    path = _rsshub_config(tmp_path)
    (tmp_path / "runtime.toml").write_text("[social.neglect]\nratio = 7\n")
    with pytest.raises(ConfigError, match=r"\[social\]"):
        load_config(path, read_dotenv=False)


def _rsshub_config(tmp_path: Path, **values: str) -> Path:
    copyfile("config/llm.toml", tmp_path / "llm.toml")
    (tmp_path / "runtime.toml").write_text(
        "".join(f"{key} = {dumps(value)}\n" for key, value in values.items())
    )
    path = tmp_path / "sandbox.toml"
    path.write_text(
        _TEMPLATE.format(
            environment="sandbox", clock="sim", clock_fields="", database_fields="", extra=""
        )
    )
    return path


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
