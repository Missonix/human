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
    override_content = llm_content.replace("[budget]", "[budget]\ndaily_soft = 0.012345").replace(
        '[models."deepseek-v4-pro"]',
        '[models."deepseek-v4-pro"]\nmin_reasoning_effort = "minimal"',
    )
    (override_directory / "llm.toml").write_text(override_content, encoding="utf-8")

    shared = config.load_config(environment, read_dotenv=False).llm
    assert shared.budget.daily_soft is None
    assert shared.embedder.dimension == 1024
    assert shared.routes["chat"].model == "deepseek-v4-pro"
    assert shared.routes["chat"].fallback is not None
    assert shared.routes["chat"].fallback.model == "mimo-v2.6-flash"
    assert shared.routes["schedule"].fallback is not None
    assert shared.routes["schedule"].fallback.reasoning_effort == "low"
    assert shared.models["glm-5.3-flash"].cached_input_per_mtok == Decimal("0.23")

    environment.write_text(
        'llm_config = "overrides/llm.toml"\n' + environment_content, encoding="utf-8"
    )
    override = config.load_config(environment, read_dotenv=False).llm
    assert override.budget.daily_soft == Decimal("0.012345")
    assert override.models["deepseek-v4-pro"].min_reasoning_effort == "minimal"

    (override_directory / "llm.toml").unlink()
    with pytest.raises(ConfigError, match="无法读取 LLM TOML"):
        config.load_config(environment, read_dotenv=False)


def test_loads_original_models() -> None:
    models = config.load_config(_ENVIRONMENT, read_dotenv=False).llm.models
    assert {
        "deepseek-v4-flash",
        "deepseek-v4.1-flash",
        "deepseek-v4.1-flash-eco",
        "glm-5.3-flash",
        "glm-5.3-flashx",
        "glm-5.2",
    } <= models.keys()


@pytest.mark.parametrize(
    ("name", "vendor", "prices", "max_tokens", "supports_images", "minimum"),
    [
        ("deepseek-v4-pro", "deepseek", ("4.0", "0.5", "16.0"), 128000, False, None),
        ("hy4", "hunyuan", ("4.0", "1.0", "16.0"), 64000, False, None),
        ("hy4-flash", "hunyuan", ("1.0", "0.25", "4.0"), 64000, False, None),
        ("kimi-k2.7-code", "moonshot", ("4.0", "1.0", "16.0"), 32000, False, None),
        ("mimo-v2.6-flash", "xiaomi", ("1.0", "0.2", "4.0"), 32000, False, None),
    ],
)
def test_loads_new_blind_models(
    name: str,
    vendor: config.Vendor,
    prices: tuple[str, str, str],
    max_tokens: int,
    supports_images: bool,
    minimum: str | None,
) -> None:
    model = config.load_config(_ENVIRONMENT, read_dotenv=False).llm.models[name]
    assert model.vendor == vendor
    assert (model.input_per_mtok, model.cached_input_per_mtok, model.output_per_mtok) == tuple(
        map(Decimal, prices)
    )
    assert model.max_output_tokens == max_tokens
    assert model.supports_images is supports_images
    assert model.min_reasoning_effort == minimum


def test_does_not_load_eliminated_blind_models() -> None:
    models = config.load_config(_ENVIRONMENT, read_dotenv=False).llm.models
    assert {
        "minimax-m3.1-flash",
        "hy4-preview",
        "claude-haiku-5.5",
        "gpt-6-luna",
        "deepseek-v4-flash-vision-exp",
        "mimo-v2.6-pro",
    }.isdisjoint(models)


@pytest.mark.parametrize(
    ("vendor", "maximum"),
    [
        ("minimax", 1),
        ("hunyuan", 2),
        ("anthropic", 1),
        ("openai", 2),
        ("moonshot", 1),
        ("xiaomi", 2),
    ],
)
def test_new_vendor_temperature_bounds(vendor: config.Vendor, maximum: int) -> None:
    llm = config.load_config(_ENVIRONMENT, read_dotenv=False).llm
    chat = llm.routes["chat"].model_dump()
    for allowed in (0, maximum):
        route = config.RouteConfig.model_validate({**chat, "temperature": {vendor: allowed}})
        assert route.temperature[vendor] == allowed

    for rejected in (-0.1, maximum + 0.1):
        with pytest.raises(ConfigError, match=rf"{vendor} temperature.*0–{maximum}"):
            config.RouteConfig.model_validate({**chat, "temperature": {vendor: rejected}})


@pytest.mark.parametrize(
    ("minimum", "requested", "expected"),
    [
        (None, "none", "none"),
        ("none", "minimal", "minimal"),
        ("minimal", "none", "minimal"),
        ("minimal", "minimal", "minimal"),
        ("minimal", "low", "low"),
        ("low", "none", "low"),
        ("low", "minimal", "low"),
        ("low", "medium", "medium"),
        ("low", "high", "high"),
        ("minimal", "provider-specific", "provider-specific"),
    ],
)
def test_effective_reasoning_effort(minimum: str | None, requested: str, expected: str) -> None:
    model = config.load_config(_ENVIRONMENT, read_dotenv=False).llm.models["deepseek-v4-pro"]
    model = model.model_copy(update={"min_reasoning_effort": minimum})
    assert model.effective_reasoning_effort(requested) == expected


@pytest.mark.parametrize(
    ("original", "replacement", "error"),
    [
        ("[provider]", '[provider]\nOPENDESIGN_API_KEY = "wrong-place"', "未知字段"),
        (
            '[routes.chat]\nmodel = "deepseek-v4-pro"',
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
