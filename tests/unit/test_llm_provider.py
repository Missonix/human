import json
import logging
from base64 import b64encode
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from math import hypot
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from human.core.clock import SimClock
from human.core.errors import CassetteMiss, LLMAuthError
from human.llm.embedder import Embedder, FakeEmbedder
from human.llm.provider import (
    FakeProvider,
    FakeStep,
    GatewayError,
    Message,
    OpenDesignProvider,
    RecordingProvider,
    ReplayProvider,
    Request,
    RequestRejected,
    Response,
    Usage,
    provider_error_body,
)

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]
KEY = "mock-key-thats-safe-for-tests"
REQUEST = Request(
    "deepseek-v4.1-flash", [{"role": "user", "content": "给一个 json 对象"}], "none", 20
)


def provider(handler: httpx.MockTransport) -> OpenDesignProvider:
    return OpenDesignProvider(
        SecretStr(KEY),
        base_url="https://model.invalid/v1",
        request_timeout_seconds=1.25,
        http_client=httpx.AsyncClient(transport=handler),
    )


@pytest.mark.parametrize("cache_key", ["cached_tokens", "cached_read_tokens"])
async def test_wire_request_and_usage(cache_key: str) -> None:
    response_body = {
        "choices": [{"finish_reason": "stop", "message": {"content": '{"reply":"好"}'}}],
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 8,
            "prompt_tokens_details": {cache_key: 9},
            "completion_tokens_details": {"reasoning_tokens": 2},
            "cost": "0.000109",
        },
    }
    sent: list[dict[str, object]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == f"Bearer {KEY}"
        assert set(request.extensions["timeout"].values()) == {1.25}
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=response_body)

    client = provider(httpx.MockTransport(handle))
    warmer = replace(REQUEST, temperature=0.7)
    try:
        result = await client.complete(REQUEST)
        assert await client.complete(warmer) == result
    finally:
        await client.close()

    assert sent == [
        {
            "model": "deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": "给一个 json 对象"}],
            "response_format": {"type": "json_object"},
            "reasoning_effort": "none",
            "max_tokens": 20,
        },
        {**sent[0], "temperature": 0.7},
    ]
    assert result.content == '{"reply":"好"}'
    assert result.finish_reason == "stop"
    assert result.usage == Usage(12, 9, 8, 2, Decimal("0.000109"))
    assert result.stored_body() == response_body


@pytest.mark.parametrize(
    ("status", "expected", "retry_after"),
    [
        (400, RequestRejected, None),
        (404, RequestRejected, None),
        (401, LLMAuthError, None),
        (403, LLMAuthError, None),
        (429, GatewayError, "7"),
        (500, GatewayError, None),
        (200, GatewayError, None),
    ],
)
async def test_http_errors_are_classified_and_never_sdk_retried(
    status: int,
    expected: type[Exception],
    retry_after: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    attempts = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        headers = {"x-request-id": KEY}
        if retry_after is not None:
            headers["Retry-After"] = retry_after
        return httpx.Response(
            status, json={"error": {"message": f"credential was {KEY}"}}, headers=headers
        )

    client = provider(httpx.MockTransport(handle))
    caplog.set_level(logging.DEBUG, logger="openai._base_client")
    try:
        with pytest.raises(expected) as caught:
            await client.complete(REQUEST)
    finally:
        await client.close()

    error = caught.value
    assert attempts == 1
    if isinstance(error, GatewayError):
        assert error.retry_after == retry_after
    assert provider_error_body(error) == {
        "status_code": status,
        "body": {"error": {"message": "credential was [redacted]"}},
    }
    assert error.__context__ is None
    assert KEY not in repr(error)
    assert KEY not in caplog.text


@pytest.mark.parametrize(
    ("exception", "timed_out"), [(httpx.ConnectError, False), (httpx.ReadTimeout, True)]
)
async def test_transport_errors_without_reply(
    exception: type[httpx.TransportError], timed_out: bool
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        raise exception("private transport diagnostics", request=request)

    client = provider(httpx.MockTransport(handle))
    try:
        with pytest.raises(GatewayError) as caught:
            await client.complete(REQUEST)
    finally:
        await client.close()

    assert caught.value.timeout is timed_out
    assert provider_error_body(caught.value) is None


async def test_record_and_replay_fake_using_canonical_payload(tmp_path: Path) -> None:
    clock = SimClock(datetime(2026, 11, 26, tzinfo=UTC))
    result = Response('{"reply":"好"}', "stop", Usage(12, 3, 8, 0))
    recorder = RecordingProvider(
        FakeProvider(clock, [FakeStep(result, 3)]), tmp_path / "sample.json"
    )

    await clock.advance(timedelta(0))
    handle = clock.spawn(recorder.complete(REQUEST), name="record")
    try:
        await clock.advance(timedelta(seconds=2))
        assert not handle.done()
        await clock.advance(timedelta(seconds=1))
        assert handle.result() == result
    finally:
        await recorder.close()
        await clock.close()

    replay = ReplayProvider(tmp_path / "sample.json")
    assert await replay.complete(REQUEST) == result
    assert await replay.complete(REQUEST) == result
    canonical = json.dumps(
        REQUEST.body(), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    cassette = json.loads((tmp_path / "sample.json").read_text(encoding="utf-8"))
    assert cassette[sha256(canonical.encode()).hexdigest()] == {
        "request": REQUEST.body(),
        "response": result.stored_body(),
    }


async def test_recording_redacts_key_and_image_and_misses_without_http(tmp_path: Path) -> None:
    image = b"example image bytes"
    url = f"data:image/png;base64,{b64encode(image).decode()}"
    messages: list[Message] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"看图，{KEY}"},
                {"type": "image_url", "image_url": {"url": url, "detail": "low"}},
            ],
        }
    ]
    request = replace(REQUEST, messages=messages)
    mock_requests = 0

    def handle(sent: httpx.Request) -> httpx.Response:
        nonlocal mock_requests
        mock_requests += 1
        body = json.loads(sent.content)
        assert KEY not in str(body)
        assert body["messages"][0]["content"][1]["image_url"]["url"] == url
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": f'{{"reply":"{KEY}"}}'}}
                ],
                "request_headers": {"ignored": "transport"},
            },
        )

    path = tmp_path / "redacted.json"
    client = provider(httpx.MockTransport(handle))
    recorder = RecordingProvider(client, path)
    try:
        response = await recorder.complete(request)
    finally:
        await recorder.close()

    assert response.content == '{"reply":"[redacted]"}'
    assert KEY not in repr(client) + repr(request) + repr(response)
    cassette = path.read_text(encoding="utf-8")
    assert all(value not in cassette for value in (KEY, url, "request_headers"))
    stored = next(iter(json.loads(cassette).values()))["request"]
    assert stored["messages"][0]["content"][1]["image_url"] == {
        "sha256": sha256(image).hexdigest(),
        "bytes": len(image),
    }

    replay = ReplayProvider(path)
    assert await replay.complete(request) == response
    changed = replace(request, max_tokens=request.max_tokens + 1)
    with pytest.raises(CassetteMiss):
        await replay.complete(changed)
    assert mock_requests == 1


async def test_fake_embedder_is_normalized_and_depends_on_text() -> None:
    embedder: Embedder = FakeEmbedder(dimension=24)
    first, second, again = await embedder.embed(["下雨", "晴天", "下雨"])
    assert first == again
    assert first != second
    assert len(first) == len(second) == embedder.dimension == 24
    assert hypot(*first) == pytest.approx(1)
    assert hypot(*second) == pytest.approx(1)
    assert await embedder.embed([]) == []
