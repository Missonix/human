import asyncio
import json
import logging
from base64 import b64encode
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from math import hypot
from pathlib import Path

import httpcore
import httpx
import pytest
from httpcore._trace import Trace
from pydantic import SecretStr

from human.core.clock import SimClock
from human.core.errors import CassetteMiss, LLMAuthError
from human.llm.embedder import Embedder, FakeEmbedder
from human.llm.provider import (
    FakeProvider,
    FakeResponseMissing,
    FakeStep,
    GatewayError,
    ImagePart,
    Message,
    OpenDesignProvider,
    RecordingProvider,
    ReplayProvider,
    Request,
    RequestRejected,
    Response,
    TextPart,
    Usage,
    provider_error_body,
)

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]
KEY = "mock-key-thats-safe-for-tests"
REQUEST = Request(
    "deepseek-v4.1-flash", [{"role": "user", "content": "给一个 json 对象"}], "none", 20
)


async def test_matched_fake_dispatches_interleaved_purposes_without_taking_chat() -> None:
    clock = SimClock(datetime(2026, 11, 26, tzinfo=UTC))
    detail = Response('{"detail":"复习答辩"}', "stop")
    summary = Response('{"summary":"复习完了"}', "stop")
    chat = Response('{"reply":"好"}', "stop")
    scripted = FakeProvider(
        clock,
        [chat],
        by_request={
            ("life_detail", "elaborate_block"): [FakeStep(detail, delay_seconds=3)],
            ("life_detail", "block_summary"): [summary],
        },
    )
    slow = replace(REQUEST, route="life_detail", purpose="elaborate_block")
    quick = replace(REQUEST, route="life_detail", purpose="block_summary")
    try:
        await clock.advance(timedelta(0))
        first = clock.spawn(scripted.complete(slow), name="detail fixture")
        second = clock.spawn(scripted.complete(quick), name="summary fixture")
        await clock.advance(timedelta(0))
        assert second.result() == summary and not first.done()
        with pytest.raises(FakeResponseMissing):
            await scripted.complete(replace(REQUEST, route="browse", purpose="browse"))
        with pytest.raises(AssertionError, match="block_summary"):
            await scripted.complete(quick)
        assert await scripted.complete(replace(REQUEST, route="chat", purpose="chat")) == chat
        await clock.advance(timedelta(seconds=3))
        assert first.result() == detail
        assert slow.body() == quick.body() == REQUEST.body()
    finally:
        await clock.close()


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
    warmer = replace(REQUEST, temperature=0.7, route="chat", purpose="chat")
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
    ("usage", "has_token_counts", "platform_cost"),
    [
        (None, False, None),
        ({"prompt_tokens": 5, "completion_tokens": False}, False, None),
        ({"prompt_tokens": 0, "completion_tokens": 0}, True, None),
        ({"cost_cny": "0.000013"}, False, Decimal("0.000013")),
    ],
)
async def test_transport_distinguishes_missing_usage_from_zero(
    usage: dict[str, object] | None, has_token_counts: bool, platform_cost: Decimal | None
) -> None:
    reply: dict[str, object] = {
        "choices": [{"finish_reason": "stop", "message": {"content": '{"reply":"好"}'}}],
    }
    if usage is not None:
        reply["usage"] = usage
    client = provider(httpx.MockTransport(lambda _: httpx.Response(200, json=reply)))
    try:
        response = await client.complete(REQUEST)
    finally:
        await client.close()

    assert response.usage.has_token_counts is has_token_counts
    assert response.usage.platform_cost == platform_cost
    assert response.stored_body() == reply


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


@pytest.mark.parametrize(("status", "expected"), [(400, RequestRejected), (200, GatewayError)])
async def test_gateway_diagnostics_replace_inline_and_sent_image_references(
    status: int, expected: type[Exception]
) -> None:
    picture = b"mock image content"
    url = f"data:image/png;base64,{b64encode(picture).decode()}"
    external = "https://images.invalid/cat.png?signature=private"
    parts: list[TextPart | ImagePart] = [
        {"type": "image_url", "image_url": {"url": external}},
    ]
    request = replace(REQUEST, messages=[{"role": "user", "content": parts}])
    message = f"Cannot process {url} or {external}, please resubmit."
    client = provider(
        httpx.MockTransport(lambda _: httpx.Response(status, json={"error": {"message": message}}))
    )
    try:
        with pytest.raises(expected) as caught:
            await client.complete(request)
    finally:
        await client.close()

    assert provider_error_body(caught.value) == {
        "status_code": status,
        "body": {
            "error": {
                "message": (
                    f"Cannot process [image sha256={sha256(picture).hexdigest()[:12]} "
                    f"bytes={len(picture)}] or "
                    f"[image reference_sha256={sha256(external.encode()).hexdigest()[:12]} "
                    f"reference_bytes={len(external.encode())}], please resubmit."
                ),
            },
        },
    }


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


async def test_transport_diagnostics_are_private_only_in_active_requests(
    caplog: pytest.LogCaptureFixture,
) -> None:
    trace_logger = logging.getLogger("httpcore.http11")
    http_logger = logging.getLogger("httpx")
    original_filters = (tuple(trace_logger.filters), tuple(http_logger.filters))
    caplog.set_level(logging.DEBUG, logger=trace_logger.name)
    caplog.set_level(logging.DEBUG, logger=http_logger.name)
    first_entered = asyncio.Event()
    finish_first = asyncio.Event()

    async def handle(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["max_tokens"] == REQUEST.max_tokens:
            first_entered.set()
            await finish_first.wait()
        core_request = httpcore.Request(
            request.method, str(request.url), extensions=request.extensions
        )
        async with Trace("receive_response_headers", trace_logger, core_request) as trace:
            trace.return_value = (b"HTTP/1.1", 200, b"OK", [(b"x-reflected-key", KEY.encode())])
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"reply":"ok"}'}}]},
            extensions={"reason_phrase": KEY.encode()},
        )

    client = provider(httpx.MockTransport(handle))
    first = asyncio.create_task(client.complete(REQUEST))
    try:
        async with asyncio.timeout(2):
            await first_entered.wait()
            trace_logger.debug("unrelated HTTP trace during an OpenDesign request")
            await client.complete(replace(REQUEST, max_tokens=REQUEST.max_tokens + 1))
    finally:
        finish_first.set()
        try:
            await first
        finally:
            await client.close()

    assert KEY not in caplog.text
    assert "unrelated HTTP trace during an OpenDesign request" in caplog.text
    assert (tuple(trace_logger.filters), tuple(http_logger.filters)) == original_filters


async def test_record_and_replay_fake_using_canonical_payload(tmp_path: Path) -> None:
    clock = SimClock(datetime(2026, 11, 26, tzinfo=UTC))
    result = Response('{"reply":"好"}', "stop", Usage(12, 3, 8, 0))
    path = tmp_path / "sample.json"
    recorder = RecordingProvider(FakeProvider(clock, [FakeStep(result, 3)]), path)

    await clock.advance(timedelta(0))
    handle = clock.spawn(recorder.complete(REQUEST), name="record")
    try:
        await clock.advance(timedelta(seconds=2))
        assert not handle.done()
        await clock.advance(timedelta(seconds=1))
        assert handle.result() == result
        assert not path.exists()
        recorder.record(REQUEST, handle.result())
    finally:
        await recorder.close()
        await clock.close()

    replay = ReplayProvider(path)
    assert await replay.complete(REQUEST) == result
    assert await replay.complete(REQUEST) == result
    canonical = json.dumps(
        REQUEST.body(), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    cassette = json.loads(path.read_text(encoding="utf-8"))
    assert cassette[sha256(canonical.encode()).hexdigest()] == {
        "request": REQUEST.body(),
        "response": result.stored_body(),
    }


@pytest.mark.parametrize(
    "text",
    [
        "[image sha256=示例]",
        "[image sha256=abcdef012345]",
        "[image sha256=abcdef012345 bytes=12",
        "[image sha256=abcdef012345 bytes=some]",
        "[image reference_sha256=abcdef01234g reference_bytes=12]",
        "[image field sha256=abcdef012345 bytes=12]",
    ],
)
async def test_replay_accepts_text_resembling_an_image_summary(tmp_path: Path, text: str) -> None:
    result = Response(json.dumps({"reply": text}, ensure_ascii=False), "stop")
    path = tmp_path / "image-summary-text.json"
    clock = SimClock(datetime(2026, 11, 26, tzinfo=UTC))
    recorder = RecordingProvider(FakeProvider(clock, [result]), path)
    try:
        recorder.record(REQUEST, await recorder.complete(REQUEST))
    finally:
        await recorder.close()
        await clock.close()

    replay = ReplayProvider(path)
    assert await replay.complete(REQUEST) == result


async def test_recording_redacts_key_and_image_and_misses_without_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = b"example image bytes"
    url = f"data:image/png;base64,{b64encode(image).decode()}"
    image_references = [
        "https://images.invalid/cat.png?signature=private",
        "data:image/png;base64,@@",
    ]
    parts: list[TextPart | ImagePart] = [
        {"type": "text", "text": f"看图，{KEY}"},
        {"type": "image_url", "image_url": {"url": url, "detail": "low"}},
    ]
    parts.extend(
        {"type": "image_url", "image_url": {"url": reference}} for reference in image_references
    )
    messages: list[Message] = [{"role": "user", "content": parts}]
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
        recorder.record(request, response)
    finally:
        await recorder.close()

    assert response.content == '{"reply":"[redacted]"}'
    assert KEY not in repr(client) + repr(request) + repr(response)
    cassette = path.read_text(encoding="utf-8")
    assert all(value not in cassette for value in (KEY, url, "request_headers", *image_references))
    stored = next(iter(json.loads(cassette).values()))["request"]
    stored_parts = stored["messages"][0]["content"]
    assert stored_parts[1]["image_url"] == {
        "sha256": sha256(image).hexdigest(),
        "bytes": len(image),
    }
    assert [part["image_url"] for part in stored_parts[2:]] == [
        {"reference_sha256": sha256(reference.encode()).hexdigest()}
        for reference in image_references
    ]

    replay = ReplayProvider(path)
    assert await replay.complete(request) == response
    changed = replace(request, max_tokens=request.max_tokens + 1)

    async def unexpected_send(*args: object, **kwargs: object) -> httpx.Response:
        pytest.fail("回放缺失时发出了 HTTP 请求")

    monkeypatch.setattr(httpx.AsyncClient, "send", unexpected_send)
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
