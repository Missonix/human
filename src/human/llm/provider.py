"""OpenDesign transport, deterministic providers, and the wire payloads they share."""

from __future__ import annotations

import json
from base64 import b64decode
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import timedelta
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from logging import Filter, LogRecord, getLogger
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Any, Literal, NotRequired, Protocol, TypedDict, cast

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, omit
from openai.types.chat import ChatCompletionMessageParam
from pydantic import SecretStr

from human.core.clock import Clock
from human.core.errors import CassetteMiss, HumanError, LLMAuthError

_transport_loggers = tuple(
    getLogger(name)
    for name in (
        "httpcore.connection",
        "httpcore.http11",
        "httpcore.http2",
        "httpcore.proxy",
        "httpcore.socks",
        "httpx",
        "openai._base_client",
    )
)
_inside_opendesign_request = ContextVar("inside_opendesign_request", default=False)
_transport_filter_lock = Lock()
_active_transport_requests = 0


class _TransportLogFilter(Filter):
    def filter(self, record: LogRecord) -> bool:
        return not _inside_opendesign_request.get()


_transport_log_filter = _TransportLogFilter()


@contextmanager
def _private_transport_logs() -> Iterator[None]:
    """Suppress raw transport logs before HTTPX or SDK response hooks can run."""
    global _active_transport_requests
    with _transport_filter_lock:
        if not _active_transport_requests:
            for logger in _transport_loggers:
                logger.addFilter(_transport_log_filter)
        _active_transport_requests += 1
    token = _inside_opendesign_request.set(True)
    try:
        yield
    finally:
        _inside_opendesign_request.reset(token)
        with _transport_filter_lock:
            _active_transport_requests -= 1
            if not _active_transport_requests:
                for logger in _transport_loggers:
                    logger.removeFilter(_transport_log_filter)


class TextPart(TypedDict):
    type: Literal["text"]
    text: str


class ImageURL(TypedDict):
    url: str
    detail: NotRequired[Literal["auto", "low", "high"]]


class ImagePart(TypedDict):
    type: Literal["image_url"]
    image_url: ImageURL


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str | list[TextPart | ImagePart]


def _image_metadata(url: str) -> dict[str, str | int]:
    mime, separator, encoded = url.partition(",")
    mime = mime.casefold()
    if separator and mime.startswith("data:image/") and mime.endswith(";base64"):
        try:
            data = b64decode(encoded, validate=True)
        except ValueError:
            pass
        else:
            if data:
                return {"sha256": sha256(data).hexdigest(), "bytes": len(data)}
    # An external or unsupported inline reference has no available image bytes.
    return {"reference_sha256": sha256(url.encode("utf-8")).hexdigest()}


def _without_images(value: Any) -> Any:
    if isinstance(value, list):
        return [_without_images(item) for item in value]
    if isinstance(value, dict):
        image = value.get("image_url")
        if value.get("type") == "image_url" and isinstance(image, dict):
            url = image.get("url")
            if isinstance(url, str):
                return {"type": "image_url", "image_url": _image_metadata(url)}
        return {name: _without_images(item) for name, item in value.items()}
    return value


def _without_secret(value: Any, secret: str) -> Any:
    if isinstance(value, str):
        return value.replace(secret, "[redacted]") if secret else value
    if isinstance(value, list):
        return [_without_secret(item, secret) for item in value]
    if isinstance(value, dict):
        return {
            _without_secret(name, secret): _without_secret(item, secret)
            for name, item in value.items()
            if name.lower()
            not in {"authorization", "proxy-authorization", "request_headers", "headers"}
        }
    return value


@dataclass(frozen=True, slots=True)
class Request:
    model: str
    messages: Sequence[Message] = field(repr=False)
    reasoning_effort: str
    max_tokens: int
    temperature: float | None = None

    def body(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": list(self.messages),
            "response_format": {"type": "json_object"},
            "reasoning_effort": self.reasoning_effort,
            "max_tokens": self.max_tokens,
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        return body

    def stored_body(self) -> dict[str, Any]:
        return cast(dict[str, Any], _without_images(self.body()))


def _object(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _tokens(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _platform_cost(usage: dict[str, Any]) -> Decimal | None:
    for field_name in ("cost_cny", "total_cost_cny", "platform_cost", "cost", "total_cost"):
        value = usage.get(field_name)
        if not isinstance(value, (str, int, float)) or isinstance(value, bool):
            continue
        try:
            cost = Decimal(str(value))
        except InvalidOperation:
            continue
        if cost.is_finite() and cost >= 0:
            return cost
    return None


@dataclass(frozen=True, slots=True)
class Usage:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    platform_cost: Decimal | None = None

    @classmethod
    def from_body(cls, body: object) -> Usage:
        usage = _object(body)
        prompt_details = _object(usage.get("prompt_tokens_details"))
        completion_details = _object(usage.get("completion_tokens_details"))
        return cls(
            input_tokens=_tokens(usage.get("prompt_tokens")),
            cached_input_tokens=max(
                _tokens(prompt_details.get("cached_tokens")),
                _tokens(prompt_details.get("cached_read_tokens")),
                _tokens(usage.get("cached_read_tokens")),
            ),
            output_tokens=_tokens(usage.get("completion_tokens")),
            reasoning_tokens=_tokens(completion_details.get("reasoning_tokens")),
            platform_cost=_platform_cost(usage),
        )

    def body(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "prompt_tokens": self.input_tokens,
            "prompt_tokens_details": {"cached_tokens": self.cached_input_tokens},
            "completion_tokens": self.output_tokens,
            "completion_tokens_details": {"reasoning_tokens": self.reasoning_tokens},
        }
        if self.platform_cost is not None:
            body["cost_cny"] = str(self.platform_cost)
        return body


@dataclass(frozen=True, slots=True)
class Response:
    content: str | None
    finish_reason: str | None
    usage: Usage = Usage()
    body: dict[str, Any] | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_body(cls, body: dict[str, Any]) -> Response:
        choices = body.get("choices")
        choice = _object(choices[0]) if isinstance(choices, list) and choices else {}
        content = _object(choice.get("message")).get("content")
        reason = choice.get("finish_reason")
        return cls(
            content=content if isinstance(content, str) else None,
            finish_reason=reason if isinstance(reason, str) else None,
            usage=Usage.from_body(body.get("usage")),
            body=body,
        )

    def stored_body(self) -> dict[str, Any]:
        body = self.body
        if body is None:
            body = {
                "choices": [
                    {"message": {"content": self.content}, "finish_reason": self.finish_reason}
                ],
                "usage": self.usage.body(),
            }
        return cast(dict[str, Any], _without_images(body))


class _ProviderFailure(HumanError):
    def __init__(self, response_body: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.response_body = response_body


class GatewayError(_ProviderFailure):
    default_message = "OpenDesign 网关暂不可用。"

    def __init__(
        self,
        retry_after: str | None = None,
        *,
        timeout: bool = False,
        response_body: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(response_body)
        self.retry_after = retry_after
        self.timeout = timeout


class RequestRejected(_ProviderFailure):
    default_message = "OpenDesign 拒绝了请求参数或模型。"


class _ProviderAuthError(LLMAuthError, _ProviderFailure):
    pass


def provider_error_body(error: BaseException) -> dict[str, Any] | None:
    return error.response_body if isinstance(error, _ProviderFailure) else None


def _decode_body(text: str, secret: str) -> Any:
    try:
        body = json.loads(text, parse_constant=str)
    except ValueError:
        body = text
    return _without_secret(body, secret)


def _is_completion(reply: object) -> bool:
    choices = _object(reply).get("choices")
    return bool(
        isinstance(choices, list)
        and choices
        and isinstance(_object(choices[0]).get("message"), dict)
    )


class Provider(Protocol):
    async def complete(self, request: Request) -> Response: ...

    def stored_request(self, request: Request) -> dict[str, Any]: ...

    async def close(self) -> None: ...


class OpenDesignProvider:
    def __init__(
        self,
        api_key: SecretStr,
        *,
        base_url: str,
        request_timeout_seconds: float,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        client = http_client if http_client is not None else httpx.AsyncClient()
        self._client = AsyncOpenAI(
            api_key=api_key.get_secret_value(),
            base_url=base_url,
            timeout=request_timeout_seconds,
            max_retries=0,
            # OpenAI also accepts the classic httpx client at runtime.
            http_client=cast(Any, client),
        )

    def stored_request(self, request: Request) -> dict[str, Any]:
        return cast(
            dict[str, Any], _without_secret(request.stored_body(), self._api_key.get_secret_value())
        )

    async def complete(self, request: Request) -> Response:
        secret = self._api_key.get_secret_value()
        body = _without_secret(request.body(), secret)
        failure: HumanError
        try:
            with _private_transport_logs():
                raw = await self._client.chat.completions.with_raw_response.create(
                    model=body["model"],
                    messages=cast(list[ChatCompletionMessageParam], body["messages"]),
                    response_format={"type": "json_object"},
                    max_tokens=body["max_tokens"],
                    temperature=body.get("temperature", omit),
                    extra_body={"reasoning_effort": body["reasoning_effort"]},
                )
            reply = _decode_body(raw.text, secret)
            if _is_completion(reply):
                return Response.from_body(reply)
            failure = GatewayError(
                response_body={"status_code": raw.status_code, "body": _without_images(reply)}
            )
        except APITimeoutError:
            failure = GatewayError(timeout=True)
        except (APIConnectionError, ValueError):
            failure = GatewayError()
        except APIStatusError as exc:
            failure = self._status_failure(exc)
        # SDK exceptions can contain the raw request or reflected credentials.
        raise failure

    def _status_failure(self, exc: APIStatusError) -> HumanError:
        status = exc.status_code
        secret = self._api_key.get_secret_value()
        reply = _without_images(_decode_body(exc.response.text, secret))
        response = {"status_code": status, "body": reply}
        if status in (401, 403):
            return _ProviderAuthError(response)
        if status == 429:
            retry_after = exc.response.headers.get("Retry-After")
            return GatewayError(_without_secret(retry_after, secret), response_body=response)
        if status == 408 or status >= 500:
            return GatewayError(timeout=status == 408, response_body=response)
        return RequestRejected(response)

    async def close(self) -> None:
        await self._client.close()


@dataclass(frozen=True, slots=True)
class FakeStep:
    outcome: Response | BaseException
    delay_seconds: float = 0


class FakeProvider:
    def __init__(
        self, clock: Clock, outcomes: Iterable[Response | BaseException | FakeStep]
    ) -> None:
        self._clock = clock
        self._outcomes = deque(outcomes)
        self.requests: list[Request] = []

    async def complete(self, request: Request) -> Response:
        self.requests.append(request)
        if not self._outcomes:
            raise AssertionError("假模型脚本已用尽。")
        step = self._outcomes.popleft()
        if isinstance(step, FakeStep):
            if step.delay_seconds:
                await self._clock.sleep_until(
                    self._clock.now() + timedelta(seconds=step.delay_seconds)
                )
            step = step.outcome
        if isinstance(step, BaseException):
            raise step
        return step

    def stored_request(self, request: Request) -> dict[str, Any]:
        return request.stored_body()

    async def close(self) -> None:
        pass


def _key(body: dict[str, Any]) -> str:
    canonical = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode("utf-8")).hexdigest()


def _read_cassette(path: Path) -> dict[str, Any]:
    try:
        cassette = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (ValueError, OSError):
        raise ValueError("无法读取录制文件。") from None
    if not isinstance(cassette, dict):
        raise ValueError("录制文件必须是对象。")
    return cassette


class RecordingProvider:
    def __init__(self, provider: Provider, path: Path) -> None:
        self._provider = provider
        self._path = path
        self._cassette = _read_cassette(path)

    async def complete(self, request: Request) -> Response:
        response = await self._provider.complete(request)
        self.record(request, response)
        return response

    def record(self, request: Request, response: Response) -> None:
        body = self.stored_request(request)
        self._cassette[_key(request.body())] = {
            "request": body,
            "response": response.stored_body(),
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temp_path: Path | None = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self._path.parent, delete=False
            ) as file:
                temp_path = Path(file.name)
                json.dump(self._cassette, file, ensure_ascii=False, sort_keys=True, indent=2)
                file.write("\n")
            temp_path.replace(self._path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def stored_request(self, request: Request) -> dict[str, Any]:
        return self._provider.stored_request(request)

    async def close(self) -> None:
        await self._provider.close()


class ReplayProvider:
    def __init__(self, path: Path) -> None:
        self._cassette = _read_cassette(path)

    async def complete(self, request: Request) -> Response:
        entry = _object(self._cassette.get(_key(request.body())))
        reply = entry.get("response")
        if not isinstance(reply, dict):
            raise CassetteMiss()
        return Response.from_body(reply)

    def stored_request(self, request: Request) -> dict[str, Any]:
        return request.stored_body()

    async def close(self) -> None:
        pass
