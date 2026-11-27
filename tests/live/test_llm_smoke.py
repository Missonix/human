from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from json import dumps
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from human.config import load_config
from human.core.errors import HumanError
from human.llm.provider import (
    Message,
    OpenDesignProvider,
    RecordingProvider,
    Request,
    Response,
    provider_error_body,
)

_ROOT = Path(__file__).resolve().parents[2]
_CONFIG = _ROOT / "config/rehearsal.toml"
_CASSETTE = _ROOT / "tests/cassettes/live_smoke.json"
_SYSTEM: Message = {
    "role": "system",
    "content": '只输出一个 JSON 对象，例如 {"reply": "你好"}。',
}


class SmokeReply(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {"reply": "你好"}})

    reply: str = Field(min_length=1)


def _configured_pairs() -> list[tuple[str, str]]:
    combinations = {("glm-5.3-flash", "none")}
    for name, route in load_config(_CONFIG, read_dotenv=False).llm.routes.items():
        combinations.add((route.model, route.reasoning_effort))
        if route.fallback is not None:
            combinations.add((route.fallback.model, route.fallback.reasoning_effort))
        if name != "chat" and route.soft_limit_model is not None:
            effort = route.reasoning_effort
            if route.fallback is not None and route.soft_limit_model == route.fallback.model:
                effort = route.fallback.reasoning_effort
            combinations.add((route.soft_limit_model, effort))
    return sorted(combinations)


def _observed_usage_fields(response: Response) -> list[str]:
    usage = response.stored_body().get("usage")
    if not isinstance(usage, dict):
        return []
    fields = list(usage)
    for name, details in usage.items():
        if isinstance(details, dict):
            fields.extend(f"{name}.{field}" for field in details)
    return sorted(fields)


@asynccontextmanager
async def _probe(request: Request) -> AsyncIterator[Response]:
    config = load_config(_CONFIG)
    settings = config.llm.provider
    provider = OpenDesignProvider(
        config.require_opendesign_api_key(),
        base_url=settings.base_url,
        request_timeout_seconds=settings.request_timeout_seconds,
    )
    label = f"{request.model}/{request.reasoning_effort} max_tokens={request.max_tokens}"
    try:
        try:
            response = await provider.complete(request)
        except HumanError as error:
            details = provider_error_body(error) or {}
            status = details.get("status_code")
            pytest.fail(f"{label} {type(error).__name__} HTTP={status}", pytrace=False)

        usage = response.usage
        print(
            f"{label} finish={response.finish_reason!r} "
            f"tokens={usage.input_tokens}/{usage.cached_input_tokens}/"
            f"{usage.output_tokens}/{usage.reasoning_tokens} "
            f"platform_cost={usage.platform_cost is not None} "
            f"usage_fields={dumps(_observed_usage_fields(response))}"
        )
        RecordingProvider(provider, _CASSETTE).record(request, response)
        yield response
    finally:
        await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "effort"), _configured_pairs())
async def test_configured_efforts_return_json(model: str, effort: str) -> None:
    request = Request(
        model,
        [_SYSTEM, {"role": "user", "content": "请在 reply 中用一句话打招呼。"}],
        effort,
        max_tokens=1024,
    )
    async with _probe(request) as response:
        try:
            SmokeReply.model_validate_json(response.content or "")
        except ValidationError:
            pytest.fail("真实回复未通过 JSON 结构校验。", pytrace=False)
        if (model, effort) == ("deepseek-v4.1-flash", "none"):
            assert response.usage.reasoning_tokens == 0


@pytest.mark.asyncio
async def test_max_tokens_reaches_gateway() -> None:
    request = Request(
        "glm-5.2",
        [_SYSTEM, {"role": "user", "content": "用 reply 写一篇至少一百字的小猫故事。"}],
        "none",
        max_tokens=5,
    )
    async with _probe(request) as response:
        assert response.finish_reason == "length"
