import html
import json
import re
from base64 import b64encode, encodebytes
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from urllib.parse import quote

import httpx
import pytest
from pydantic import SecretStr

from human.core.errors import CassetteUnfaithful
from human.llm import provider as provider_module
from human.llm.provider import (
    Message,
    OpenDesignProvider,
    RecordingProvider,
    ReplayProvider,
    Request,
    RequestRejected,
    Response,
    provider_error_body,
)

_SIGNATURE = "TESTSIGVALUE"
_REFERENCE = (
    f"https://multimedia.nt.qq.com.cn/download/猫🐱(1)?appid=1407&fileid=A<b>&rkey={_SIGNATURE}"
)
_UNSENT = "https://cdn.invalid/image.png?X-Amz-Signature=UNSENT"


def _request(*references: str) -> Request:
    messages: list[Message] = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": reference}} for reference in references
            ],
        }
    ]
    return Request("mock-model", messages, "none", 100)


def _reference_summary(reference: str) -> str:
    raw = reference.encode()
    return f"[image reference_sha256={sha256(raw).hexdigest()[:12]} reference_bytes={len(raw)}]"


def _go(text: str) -> str:
    return (
        json.dumps(text, ensure_ascii=False)[1:-1]
        .replace("&", r"\u0026")
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
    )


def _php(text: str) -> str:
    return json.dumps(text)[1:-1].replace("/", r"\/")


def _nest(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)[1:-1]


def _percent(text: str) -> str:
    return quote(text, safe=":/?&=()")


def _forms(reference: str) -> list[tuple[str, str]]:
    return [
        ("raw", reference),
        ("escaped-slash", reference.replace("/", r"\/")),
        ("go", _go(reference)),
        (
            "uppercase-hex",
            _go(reference).replace(r"\u003c", r"\u003C").replace(r"\u003e", r"\u003E"),
        ),
        ("unicode", json.dumps(reference)[1:-1]),
        ("php", _php(reference)),
        ("go-and-slash", _go(reference).replace("/", r"\/")),
        ("nested-go", _nest(_go(reference))),
        ("nested-php", _nest(_php(reference))),
        ("html", html.escape(reference, quote=False)),
        ("percent", _percent(reference)),
        (
            "lowercase-percent",
            re.sub(r"%[0-9A-F]{2}", lambda match: match.group().lower(), _percent(reference)),
        ),
        ("percent-entire-url", quote(reference, safe="")),
        ("percent-and-go", _go(_percent(reference))),
    ]


_FORMS = _forms(_REFERENCE)


@pytest.mark.asyncio
@pytest.mark.parametrize("echoed", [form for _, form in _FORMS], ids=[name for name, _ in _FORMS])
async def test_sent_image_echo_is_replaced_across_storage_paths(
    echoed: str, tmp_path: Path
) -> None:
    request = _request(_REFERENCE)
    original = f"before {echoed} after {_UNSENT}"
    stored_text = f"before {_reference_summary(_REFERENCE)} after {_UNSENT}"
    calls = 0

    def handle(outbound: httpx.Request) -> httpx.Response:
        nonlocal calls
        assert json.loads(outbound.content)["messages"] == request.body()["messages"]
        calls += 1
        if calls == 1:
            return httpx.Response(400, json={"error": {"message": original}})
        return httpx.Response(200, json={"choices": [{"message": {"content": original}}]})

    client = OpenDesignProvider(
        SecretStr("mock-key"),
        base_url="https://mock.invalid/v1",
        request_timeout_seconds=3,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )
    cassette = tmp_path / "images.json"
    recorder = RecordingProvider(client, cassette)
    try:
        with pytest.raises(RequestRejected) as caught:
            await recorder.complete(request)
        assert provider_error_body(caught.value) == {
            "status_code": 400,
            "body": {"error": {"message": stored_text}},
        }
        response = await recorder.complete(request)
        assert response.content == original
        assert response.stored_body(request)["choices"][0]["message"]["content"] == stored_text

        repair_messages: list[Message] = [
            *request.messages,
            {"role": "assistant", "content": original},
            {"role": "user", "content": "修复 JSON"},
        ]
        repair = replace(request, messages=repair_messages)
        assert client.stored_request(repair)["messages"][-2]["content"] == stored_text
        recorder.record(repair, response)
    finally:
        await recorder.close()

    persisted = cassette.read_text(encoding="utf-8")
    assert _SIGNATURE not in persisted
    entry = next(iter(json.loads(persisted).values()))
    assert entry["request"]["messages"][-2]["content"] == stored_text
    assert entry["response"]["choices"][0]["message"]["content"] == stored_text


def test_truncated_echo_is_a_known_limit() -> None:
    original = f"echo {_REFERENCE[:-4]} ended"
    request = _request(_REFERENCE)
    assert (
        Response(original, "stop").stored_body(request)["choices"][0]["message"]["content"]
        == original
    )


def test_uses_longest_exact_reference_and_does_not_fold_url_case() -> None:
    longer = _REFERENCE + "&other=2"
    unsent_with_different_case = _REFERENCE.replace(_SIGNATURE, _SIGNATURE.lower())
    request = _request(_REFERENCE, longer)
    double_escaped = html.escape(html.escape(longer, quote=False), quote=False)
    original = f"{double_escaped} {unsent_with_different_case}"
    assert Response(original, "stop").stored_body(request)["choices"][0]["message"]["content"] == (
        f"{_reference_summary(longer)} {unsent_with_different_case}"
    )


@pytest.mark.parametrize(
    "suffix",
    [
        "0",
        "%30",
        r"\%30",
        r"\u0030",
        r"\u002530",
        r"\u0025\u0033\u0030",
        r"\\u0061",
        "&y=2",
        "&notit;",
        "&amp;type=full",
        r"\u0026type=full",
        "/x",
        r"\/suffix",
        ".5",
        ",next",
        r"\u002e%35",
        "%2C&#110;ext",
        "&#x30;",
    ],
)
def test_image_reference_prefix_does_not_redact_another_url(suffix: str) -> None:
    reference = "https://images.invalid/fetch?id=1"
    original = f"{reference}{suffix}"
    request = _request(reference)
    assert (
        Response(original, "stop").stored_body(request)["choices"][0]["message"]["content"]
        == original
    )


@pytest.mark.parametrize(
    "suffix",
    [
        "",
        r"\n",
        r"\t",
        r"\r",
        r"\\",
        ")",
        ")。 ",
        ", please",
        ", ",
        ".",
        ". ",
        ";",
        ">",
        "]",
        "!",
        "中文",
        '"',
        "'",
        r"\"",
        r"\\u0022",
        "&quot;",
        "&amp;quot;",
        "&#39;",
        "&#x27;",
        "&apos;",
        "&#34;",
        "&#000000034;",
        "&amp;#x000000027;",
        r"\u0026quot;",
        r"\u4E2D",
        "%E4%B8%AD",
        "%22",
        "%2C%20please",
        "%2E",
    ],
)
def test_image_reference_is_redacted_before_delimiters(suffix: str) -> None:
    reference = f"https://images.invalid/fetch?rkey={_SIGNATURE}"
    request = _request(reference)
    assert (
        Response(f"{reference}{suffix}", "stop").stored_body(request)["choices"][0]["message"][
            "content"
        ]
        == f"{_reference_summary(reference)}{suffix}"
    )


@pytest.mark.parametrize("escaped", [False, True], ids=["literal", "slash-escaped"])
def test_long_image_reference_exact_matching_checks_url_boundary(escaped: bool) -> None:
    reference = f"https://images.invalid/{'a' * 4096}?id=1"
    echoed = reference.replace("/", r"\/") if escaped else reference
    original = f'{echoed}0 "{echoed}"'
    request = _request(reference)
    assert Response(original, "stop").stored_body(request)["choices"][0]["message"]["content"] == (
        f'{echoed}0 "{_reference_summary(reference)}"'
    )


@pytest.mark.parametrize(
    "style",
    ["continuous", "folded", "slash-escaped", "percent-encoded", "percent-encoded-lowercase"],
)
def test_large_sent_inline_image_storage_is_bounded(style: str, monkeypatch) -> None:
    tail = b"unique image tail"
    data = b"x" * (500 * 1024 - len(tail)) + tail
    reference = f"data:image/png;base64,{b64encode(data).decode()}"
    if style == "folded":
        original = f"data:image/png;base64,{encodebytes(data).decode()}"
    elif style == "slash-escaped":
        original = reference.replace("/", r"\/", 1)
    elif style in {"percent-encoded", "percent-encoded-lowercase"}:
        original = quote(reference, safe="")
        if style == "percent-encoded-lowercase":
            original = re.sub(r"%[0-9A-F]{2}", lambda match: match.group().lower(), original)
    else:
        original = reference

    def unexpected_character_pattern(character: str) -> str:
        pytest.fail("500 KB 的 data URL 不应展开逐字符正则")

    monkeypatch.setattr(provider_module, "_reference_char_pattern", unexpected_character_pattern)
    request = _request(reference)
    started = perf_counter()
    stored = Response(original, "stop").stored_body(request)["choices"][0]["message"]["content"]
    elapsed = perf_counter() - started
    assert elapsed < 5, f"{style}: {elapsed:.3f} 秒"
    assert len(stored.encode()) < 32 * 1024
    if style in {"folded", "percent-encoded", "percent-encoded-lowercase"}:
        raw = original.encode()
        assert stored == f"[image field sha256={sha256(raw).hexdigest()} bytes={len(raw)}]"
    else:
        assert stored == f"[image sha256={sha256(data).hexdigest()[:12]} bytes={len(data)}]"
    assert original.splitlines()[-1][-16:] not in stored


def _sized_reference(length: int) -> str:
    prefix, query = _REFERENCE.split("?", 1)
    return prefix + "x" * (length - len(_REFERENCE)) + "?" + query


def test_remote_link_at_length_limit_handles_all_echo_forms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = _sized_reference(4096)
    request = _request(reference)
    forms = _forms(reference)
    expected = _reference_summary(reference)
    char_pattern = provider_module._reference_char_pattern
    pattern_calls = 0

    def count_character_pattern(character: str) -> str:
        nonlocal pattern_calls
        pattern_calls += 1
        return char_pattern(character)

    monkeypatch.setattr(provider_module, "_reference_char_pattern", count_character_pattern)
    re.purge()
    started = perf_counter()
    for variant, echoed in forms:
        stored = Response(echoed, "stop").stored_body(request)
        assert stored["choices"][0]["message"]["content"] == expected, variant
    elapsed = perf_counter() - started
    assert 0 < pattern_calls <= len(forms) * 4096
    assert elapsed < 5, f"14 种回显合计 {elapsed:.3f} 秒"


def test_remote_link_over_length_limit_uses_only_two_literal_spellings(monkeypatch) -> None:
    reference = _sized_reference(4097)
    slash_escaped = reference.replace("/", r"\/")
    go_escaped = _go(reference)
    summary = _reference_summary(reference)

    def unexpected_character_pattern(character: str):
        pytest.fail("超长链接不应展开逐字符正则")

    monkeypatch.setattr(provider_module, "_reference_char_pattern", unexpected_character_pattern)
    original = f"{reference}\n{slash_escaped}\n{go_escaped}"
    stored = Response(original, "stop").stored_body(_request(reference))
    assert stored["choices"][0]["message"]["content"] == f"{summary}\n{summary}\n{go_escaped}"


@pytest.mark.asyncio
async def test_storage_tracks_image_reference_after_provider_credential_redaction(tmp_path) -> None:
    credential = "not-a-real-provider-key"
    reference = f"https://images.invalid/file?debug={credential}&rkey={_SIGNATURE}"
    sent_reference = reference.replace(credential, "[redacted]")
    request = _request(reference)

    def handle(outbound: httpx.Request) -> httpx.Response:
        sent = json.loads(outbound.content)["messages"][0]["content"][0]["image_url"]["url"]
        assert sent == sent_reference
        text = json.dumps({"image": sent})
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})

    client = OpenDesignProvider(
        SecretStr(credential),
        base_url="https://mock.invalid/v1",
        request_timeout_seconds=3,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )
    cassette = tmp_path / "outbound-image.json"
    recorder = RecordingProvider(client, cassette)
    try:
        response = await recorder.complete(request)
        assert json.loads(response.content) == {"image": sent_reference}
        summary = _reference_summary(sent_reference)
        body = response.stored_body(request)
        assert json.loads(body["choices"][0]["message"]["content"]) == {"image": summary}
        recorder.record(request, response)
        repair = replace(
            request,
            messages=[*request.messages, {"role": "assistant", "content": response.content}],
        )
        stored_history = recorder.stored_request(repair)["messages"][-1]["content"]
        assert json.loads(stored_history) == {"image": summary}
        recorder.record(repair, response)
    finally:
        await recorder.close()

    persisted = cassette.read_text()
    assert _SIGNATURE not in persisted and credential not in persisted
    with pytest.raises(CassetteUnfaithful):
        await ReplayProvider(cassette).complete(request)
