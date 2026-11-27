from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import SecretStr

from human import config
from human.core.errors import ConfigError

_ENVIRONMENT = Path("config/sandbox.toml")
_LLM = Path("config/llm.toml")
_RUNTIME = Path("config/runtime.toml")


def test_environment_uses_local_default_or_relative_override(tmp_path: Path) -> None:
    environment = tmp_path / "sandbox.toml"
    environment_content = _ENVIRONMENT.read_text(encoding="utf-8")
    llm_content = _LLM.read_text(encoding="utf-8")
    environment.write_text(environment_content, encoding="utf-8")
    (tmp_path / "llm.toml").write_text(llm_content, encoding="utf-8")
    (tmp_path / "runtime.toml").write_bytes(_RUNTIME.read_bytes())
    override_directory = tmp_path / "overrides"
    override_directory.mkdir()
    (override_directory / "llm.toml").write_text(
        llm_content.replace("[budget]", "[budget]\ndaily_soft = 0.012345"), encoding="utf-8"
    )

    shared = config.load_config(environment, read_dotenv=False).llm
    assert shared.budget.daily_soft is None
    assert shared.embedder.dimension == 1024
    assert shared.routes["chat"].model == "deepseek-v4.1-flash"
    assert shared.routes["schedule"].fallback is not None
    assert shared.routes["schedule"].fallback.reasoning_effort == "low"
    assert shared.models["glm-5.3-flash"].cached_input_per_mtok == Decimal("0.23")

    environment.write_text(
        'llm_config = "overrides/llm.toml"\n' + environment_content, encoding="utf-8"
    )
    assert config.load_config(environment, read_dotenv=False).llm.budget.daily_soft == Decimal(
        "0.012345"
    )

    (override_directory / "llm.toml").unlink()
    with pytest.raises(ConfigError, match="无法读取 LLM TOML"):
        config.load_config(environment, read_dotenv=False)


@pytest.mark.parametrize(
    ("original", "replacement", "error"),
    [
        ("[provider]", '[provider]\nOPENDESIGN_API_KEY = "wrong-place"', "未知字段"),
        (
            '[routes.chat]\nmodel = "deepseek-v4.1-flash"',
            '[routes.chat]\nmodel = "missing"',
            "不存在",
        ),
        ('fallback = { model = "glm-5.3-flash"', 'fallback = { model = "missing"', "不存在"),
        ("[routes.schedule]", '[routes.schedule]\nsoft_limit_model = "missing"', "不存在"),
        ("[routes.chat]", "[routes.chat]\ntemperature = { glm = 1.1 }", "temperature"),
        ("[routes.chat]", "[routes.chat]\ntemperature = { deepseek = -0.1 }", "temperature"),
        ("[routes.chat]", "[routes.chat]\ntemperature = { deepseek = nan }", "temperature"),
        (
            '[routes.vision]\nmodel = "deepseek-v4.1-flash"',
            '[routes.vision]\nmodel = "deepseek-v4-flash"',
            "必须支持图片",
        ),
        (
            'model = "glm-5.3-flash", reasoning_effort',
            'model = "glm-5.2", reasoning_effort',
            "必须支持图片",
        ),
        ("[budget]", "[budget]\nmonthly_soft = -0.01", "无效值"),
        ("[budget]", "[budget]\nmonthly_soft = 2\nmonthly_hard = 1", "软上限"),
        ("[routes.chat]", "[routes.chat]\ndaily_soft = 2\ndaily_hard = 1", "软上限"),
        ("max_tokens = 1024", "max_tokens = 32769", "输出上限"),
    ],
)
def test_invalid_llm_config(tmp_path: Path, original: str, replacement: str, error: str) -> None:
    environment = tmp_path / "sandbox.toml"
    environment.write_bytes(_ENVIRONMENT.read_bytes())
    content = _LLM.read_text(encoding="utf-8")
    assert original in content
    (tmp_path / "llm.toml").write_text(content.replace(original, replacement), encoding="utf-8")
    with pytest.raises(ConfigError, match=error) as raised:
        config.load_config(environment, read_dotenv=False)
    assert "wrong-place" not in str(raised.value)


def test_opendesign_key_is_lazy_and_uses_process_first(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = []

    def mock_credentials(settings: type[config._SecretSettings], read_dotenv: bool) -> object:
        assert settings is config._OpenDesignCredentials
        requests.append(read_dotenv)
        return config._OpenDesignCredentials(env_file=None).model_copy(
            update={"OPENDESIGN_API_KEY": SecretStr("test-only-file-key")}
        )

    monkeypatch.setenv("HUMAN_DB_PASSWORD_SANDBOX", "test-only-db-key")
    monkeypatch.delenv("OPENDESIGN_API_KEY", raising=False)
    monkeypatch.setattr(config, "_load_credentials", mock_credentials)
    offline = config.load_config(_ENVIRONMENT, read_dotenv=False)
    live = config.load_config(_ENVIRONMENT)
    with pytest.raises(ConfigError, match="OPENDESIGN_API_KEY"):
        offline.require_opendesign_api_key()
    assert requests == []
    assert live.require_opendesign_api_key().get_secret_value() == "test-only-file-key"
    assert requests == [True]

    monkeypatch.setenv("OPENDESIGN_API_KEY", "test-only-process-key")
    key = live.require_opendesign_api_key()
    assert key.get_secret_value() == "test-only-process-key"
    assert requests == [True]
    for text in (repr(live), live.model_dump_json(), repr(key)):
        assert "test-only-file-key" not in text
        assert "test-only-process-key" not in text
