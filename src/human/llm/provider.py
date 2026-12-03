"""OpenDesign transport, deterministic providers, and the wire payloads they share."""

from __future__ import annotations

import json
from base64 import b64decode
from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import timedelta
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from hashlib import sha256
from html import unescape
from html.entities import html5
from logging import Filter, LogRecord, getLogger
from pathlib import Path
from re import IGNORECASE, Match, escape
from re import compile as compile_pattern
from string import ascii_letters, digits, hexdigits
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Any, Literal, NotRequired, Protocol, TypedDict, cast
from urllib.parse import unquote_to_bytes

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, omit
from openai.types.chat import ChatCompletionMessageParam
from pydantic import SecretStr

from human.core.clock import Clock
from human.core.errors import (
    CassetteMiss,
    CassetteUnfaithful,
    HumanError,
    LLMAuthError,
    LLMUnavailable,
)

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
_inline_image = compile_pattern(
    r"""data:image\\*/[a-z0-9.+_-]+(?:;[^;,\s"'<>]+)*;base64,(?:[a-z0-9+/=_-]|\\+/|%[0-9a-f]{2})+""",
    IGNORECASE,
)
_escaped_slash = compile_pattern(r"\\+/")
_inline_image_start = compile_pattern(r"data(?::image\\*/|%3aimage%2f)", IGNORECASE)
_image_field_limit = 32 * 1024
_remote_reference_limit = 4096
_image_entities = {"&": "amp;", "<": "lt;", ">": "gt;", '"': "quot;", "'": "#39;"}
_url_alphanumeric = frozenset(ascii_letters + digits)
_url_continuation = _url_alphanumeric.union("-_~/?#=&%+@:")
_json_url_escape = compile_pattern(r"""\\+(?:u([0-9a-fA-F]{4})|([ntrbf"\\/%]))""")
_json_url_whitespace = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f"}
_html_entity_tail = compile_pattern(
    r"(?:amp;)?(?:([a-zA-Z][a-zA-Z0-9]{0,31};)|#(?:0*([0-9]{1,7})|[xX]0*([0-9a-fA-F]{1,6}));)"
)
_hex_digits = frozenset(hexdigits)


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
            data = b64decode(unquote_to_bytes(encoded), validate=True)
        except ValueError:
            pass
        else:
            if data:
                return {"sha256": sha256(data).hexdigest(), "bytes": len(data)}
    # An external or unsupported inline reference has no available image bytes.
    return {"reference_sha256": sha256(url.encode("utf-8")).hexdigest()}


def _image_summary(url: str) -> str:
    metadata = _image_metadata(url)
    if "sha256" in metadata:
        return f"[image sha256={str(metadata['sha256'])[:12]} bytes={metadata['bytes']}]"
    reference_bytes = len(url.encode("utf-8"))
    return f"[image reference_sha256={str(metadata['reference_sha256'])[:12]} reference_bytes={reference_bytes}]"


def _image_references(messages: Sequence[Message], secret: str = "") -> dict[str, str]:
    urls = {
        part["image_url"]["url"]
        for message in messages
        if not isinstance(content := message["content"], str)
        for part in content
        if part["type"] == "image_url"
    }
    references: dict[str, str] = {}
    for url in urls:
        if not url[:8].lower().startswith(("http://", "https://")):
            continue
        sent = url.replace(secret, "[redacted]") if secret else url
        references[url] = _image_summary(url)
        if sent != url:
            references[sent] = _image_summary(sent)
    return dict(sorted(references.items(), key=lambda item: (-len(item[0]), item[0])))


@lru_cache(maxsize=256)
def _reference_char_pattern(character: str) -> str:
    units = character.encode("utf-16-be")
    unicode_escapes = "".join(
        rf"\\+u(?i:{units[index : index + 2].hex()})" for index in range(0, len(units), 2)
    )
    percent_escapes = "".join(f"%{byte:02x}" for byte in character.encode("utf-8"))
    alternatives = [unicode_escapes, f"(?i:{percent_escapes})"]
    if entity := _image_entities.get(character):
        alternatives.append(f"&(?:amp;)?{escape(entity)}")
    alternatives.append(r"\\*" + escape(character))
    return "(?:" + "|".join(alternatives) + ")"


def _json_character_at(value: str, start: int) -> tuple[str, int]:
    if start == len(value):
        return "", start
    if value[start] == "\\" and (match := _json_url_escape.match(value, start)):
        codepoint, character = match.groups()
        if codepoint is not None:
            return chr(int(codepoint, 16)), match.end()
        return _json_url_whitespace.get(character, character), match.end()
    return value[start], start + 1


def _url_character_at(value: str, start: int) -> tuple[str, int]:
    character, end = _json_character_at(value, start)
    if character == "&" and (entity := _html_entity_tail.match(value, end)):
        name, decimal, hexadecimal = entity.groups()
        decoded = html5.get(name) if name else unescape(f"&#{decimal or 'x' + hexadecimal};")
        if decoded:
            return decoded[0], entity.end()
    if character == "%":
        # A single UTF-8 character can span up to four percent-encoded bytes.
        encoded_bytes = bytearray()
        position = end
        for _ in range(4):
            high, position = _json_character_at(value, position)
            low, position = _json_character_at(value, position)
            if high not in _hex_digits or low not in _hex_digits:
                break
            encoded_bytes.append(int(high + low, 16))
            try:
                return encoded_bytes.decode("utf-8"), position
            except UnicodeDecodeError as error:
                if error.reason != "unexpected end of data":
                    break
            separator, position = _json_character_at(value, position)
            if separator != "%":
                break
    return character, end


def _url_continues(value: str, end: int) -> bool:
    character, position = _url_character_at(value, end)
    if character in {".", ","}:
        following, _ = _url_character_at(value, position)
        return following in _url_alphanumeric
    return character in _url_continuation


def _without_image_text(value: str, references: Mapping[str, str]) -> str:
    # Structured image parts are digested separately. In free text, use tolerant
    # matching for sent HTTP(S) references up to 4096 characters. Longer remote
    # references have only raw and JSON slash-escaped spellings matched. Inline
    # data uses the syntax match and whole-field bound below. Unsent lookalikes and
    # re-signed links stay unchanged. A truncated echo can retain a partial signature.
    original = value
    for reference, summary in references.items():
        if len(reference) > len(value) or not reference[:8].lower().startswith(
            ("http://", "https://")
        ):
            continue
        if len(reference) <= _remote_reference_limit:
            pattern = "".join(map(_reference_char_pattern, reference))
        else:
            slash_escaped = reference.replace("/", r"\/")
            pattern = f"(?:{escape(reference)}|{escape(slash_escaped)})"

        def redact(match: Match[str], summary: str = summary) -> str:
            return match.group() if _url_continues(match.string, match.end()) else summary

        value = compile_pattern(pattern).sub(redact, value)

    # Bound fields containing inline data URLs even when folded or percent-encoded
    # content defeats the inline syntax matcher. Hash the entire original field.
    value = _inline_image.sub(
        lambda match: _image_summary(_escaped_slash.sub("/", match.group())), value
    )
    if _inline_image_start.search(original) and len(value.encode()) > _image_field_limit:
        raw = original.encode()
        return f"[image field sha256={sha256(raw).hexdigest()} bytes={len(raw)}]"
    return value


def _without_images(
    value: Any, references: Mapping[str, str], *, replace_parts: bool = True
) -> Any:
    if isinstance(value, list):
        return [_without_images(item, references, replace_parts=replace_parts) for item in value]
    if isinstance(value, dict):
        image = value.get("image_url")
        if value.get("type") == "image_url" and isinstance(image, dict):
            url = image.get("url")
            if isinstance(url, str):
                return (
                    {"type": "image_url", "image_url": _image_metadata(url)}
                    if replace_parts
                    else value
                )
        return {
            _without_images(name, references, replace_parts=replace_parts): _without_images(
                item, references, replace_parts=replace_parts
            )
            for name, item in value.items()
        }
    if isinstance(value, str):
        return _without_image_text(value, references)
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
    route: str | None = None
    purpose: str | None = None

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
        return cast(dict[str, Any], _without_images(self.body(), _image_references(self.messages)))


def _object(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _tokens(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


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
    has_token_counts: bool = True

    @classmethod
    def from_body(cls, body: object) -> Usage:
        usage = _object(body)
        input_tokens = _tokens(usage.get("prompt_tokens"))
        output_tokens = _tokens(usage.get("completion_tokens"))
        prompt_details = _object(usage.get("prompt_tokens_details"))
        completion_details = _object(usage.get("completion_tokens_details"))
        return cls(
            input_tokens=input_tokens or 0,
            cached_input_tokens=max(
                _tokens(prompt_details.get("cached_tokens")) or 0,
                _tokens(prompt_details.get("cached_read_tokens")) or 0,
                _tokens(usage.get("cached_read_tokens")) or 0,
            ),
            output_tokens=output_tokens or 0,
            reasoning_tokens=_tokens(completion_details.get("reasoning_tokens")) or 0,
            platform_cost=_platform_cost(usage),
            has_token_counts=input_tokens is not None and output_tokens is not None,
        )

    def body(self) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if self.has_token_counts:
            body.update(
                prompt_tokens=self.input_tokens,
                prompt_tokens_details={"cached_tokens": self.cached_input_tokens},
                completion_tokens=self.output_tokens,
                completion_tokens_details={"reasoning_tokens": self.reasoning_tokens},
            )
        if self.platform_cost is not None:
            body["cost_cny"] = str(self.platform_cost)
        return body


@dataclass(frozen=True, slots=True)
class Response:
    content: str | None
    finish_reason: str | None
    usage: Usage = Usage(has_token_counts=False)
    body: dict[str, Any] | None = field(default=None, repr=False, compare=False)
    sent_image_references: Mapping[str, str] | None = field(default=None, repr=False, compare=False)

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

    def stored_body(self, request: Request | None = None) -> dict[str, Any]:
        body = self.body
        if body is None:
            body = {
                "choices": [
                    {"message": {"content": self.content}, "finish_reason": self.finish_reason}
                ],
            }
            if usage := self.usage.body():
                body["usage"] = usage
        references = self.sent_image_references
        if references is None:
            references = _image_references(request.messages) if request is not None else {}
        return cast(dict[str, Any], _without_images(body, references))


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


def _decode_body(text: str) -> Any:
    try:
        return json.loads(text, parse_constant=str)
    except ValueError:
        return text


def _stored_error(reply: Any, request: Request, secret: str) -> Any:
    return _without_secret(
        _without_images(reply, _image_references(request.messages, secret)), secret
    )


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
        secret = self._api_key.get_secret_value()
        return cast(
            dict[str, Any],
            _without_images(
                _without_secret(request.body(), secret), _image_references(request.messages, secret)
            ),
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
            reply = _decode_body(raw.text)
            if _is_completion(reply):
                return replace(
                    Response.from_body(_without_secret(reply, secret)),
                    sent_image_references=_image_references(request.messages, secret),
                )
            failure = GatewayError(
                response_body={
                    "status_code": raw.status_code,
                    "body": _stored_error(reply, request, secret),
                }
            )
        except APITimeoutError:
            failure = GatewayError(timeout=True)
        except (APIConnectionError, ValueError):
            failure = GatewayError()
        except APIStatusError as exc:
            failure = self._status_failure(exc, request)
        # SDK exceptions can contain the raw request or reflected credentials.
        raise failure

    def _status_failure(self, exc: APIStatusError, request: Request) -> HumanError:
        status = exc.status_code
        secret = self._api_key.get_secret_value()
        reply = _stored_error(_decode_body(exc.response.text), request, secret)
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


type FakeOutcome = Response | BaseException | FakeStep
type RequestMatch = tuple[str | None, str | None]


class FakeResponseMissing(LLMUnavailable):
    """The fixture has no scripted response for this optional request."""


class FakeProvider:
    def __init__(
        self,
        clock: Clock,
        outcomes: Iterable[FakeOutcome] = (),
        *,
        by_request: Mapping[RequestMatch, Iterable[FakeOutcome]] | None = None,
    ) -> None:
        self._clock = clock
        self._outcomes = deque(outcomes)
        self._by_request = {key: deque(steps) for key, steps in (by_request or {}).items()}
        self.requests: list[Request] = []

    async def complete(self, request: Request) -> Response:
        self.requests.append(request)
        key = request.route, request.purpose
        steps = self._by_request.get(key)
        if steps is None:
            if (
                self.is_world_request(request)
                or self.is_memory_request(request)
                or self.is_offense_request(request)
            ):
                raise FakeResponseMissing(f"假模型没有 {request.route}/{request.purpose} 的脚本。")
            steps = self._outcomes
        if not steps and (self.is_memory_request(request) or self.is_offense_request(request)):
            raise FakeResponseMissing(f"假模型没有剩余的 {request.route}/{request.purpose} 脚本。")
        if not steps:
            raise AssertionError(f"假模型脚本已用尽：{request.route}/{request.purpose}。")
        step = steps.popleft()
        if isinstance(step, FakeStep):
            if step.delay_seconds:
                await self._clock.sleep_until(
                    self._clock.now() + timedelta(seconds=step.delay_seconds)
                )
            step = step.outcome
        if isinstance(step, BaseException):
            raise step
        return step

    @staticmethod
    def is_world_request(request: Request) -> bool:
        return request.route in ("schedule", "life_detail", "browse")

    @staticmethod
    def is_memory_request(request: Request) -> bool:
        return (request.route, request.purpose) in (
            ("digest", "digest"),
            ("consolidate", "consolidate"),
        )

    @staticmethod
    def is_offense_request(request: Request) -> bool:
        return (request.route, request.purpose) == ("offense_check", "offense_check")

    def has_script(self, route: str | None, purpose: str | None) -> bool:
        return (route, purpose) in self._by_request

    def stored_request(self, request: Request) -> dict[str, Any]:
        return request.stored_body()

    async def close(self) -> None:
        pass


def _key(body: dict[str, Any]) -> str:
    canonical = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode("utf-8")).hexdigest()


def _cassette_key(request: Request, references: Mapping[str, str] | None = None) -> str:
    # A replayed repair uses the sanitized reply as history. Match that text while
    # keeping the full structured image reference and options in the digest.
    if references is None:
        references = _image_references(request.messages)
    body = cast(dict[str, Any], _without_images(request.body(), references, replace_parts=False))
    messages = cast(list[Message], body["messages"])
    if len(messages) >= 2:
        previous, repair = messages[-2:]
        previous_content, repair_content = previous["content"], repair["content"]
        if (
            previous["role"] == "assistant"
            and isinstance(previous_content, str)
            and (
                "[image sha256=" in previous_content
                or "[image reference_sha256=" in previous_content
                or "[image field sha256=" in previous_content
            )
            and repair["role"] == "user"
            and isinstance(repair_content, str)
            and repair_content.startswith("上条回复校验失败（")
            and repair_content.endswith("）。请修正并只返回一个 json 对象。")
        ):
            # Redaction can change JSON error positions or schema validation details.
            repair["content"] = "上条回复校验失败。请修正并只返回一个 json 对象。"
    return _key(body)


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
        return await self._provider.complete(request)

    def record(self, request: Request, response: Response) -> None:
        """Publish a response to the cassette after the caller has settled its ledger."""
        body = self.stored_request(request)
        self._cassette[_cassette_key(request, response.sent_image_references)] = {
            "request": body,
            "response": response.stored_body(request),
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


# Business output models must not ask the model to echo image references.
# A digest in the recorded reply means it cannot be replayed faithfully.
_image_summary_marker = compile_pattern(
    r"\[image (?:"
    r"sha256=[0-9a-f]{12} bytes=[0-9]+|"
    r"reference_sha256=[0-9a-f]{12} reference_bytes=[0-9]+|"
    r"field sha256=[0-9a-f]{64} bytes=[0-9]+"
    r")\]"
)


class ReplayProvider:
    """Replay offline. Business output models must not require echoed image references."""

    def __init__(self, path: Path) -> None:
        self._cassette = _read_cassette(path)

    async def complete(self, request: Request) -> Response:
        entry = _object(self._cassette.get(_cassette_key(request)))
        if not entry:
            entry = _object(self._cassette.get(_key(request.body())))
        reply = entry.get("response")
        if not isinstance(reply, dict):
            raise CassetteMiss()
        response = Response.from_body(reply)
        if response.content is not None and _image_summary_marker.search(response.content):
            raise CassetteUnfaithful()
        return response

    def stored_request(self, request: Request) -> dict[str, Any]:
        return request.stored_body()

    async def close(self) -> None:
        pass
