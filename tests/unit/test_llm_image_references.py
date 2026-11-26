import html
import json
import re
from base64 import b64encode, encodebytes
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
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


_FORMS = [
    ("raw", _REFERENCE),
    ("escaped-slash", _REFERENCE.replace("/", r"\/")),
    ("go", _go(_REFERENCE)),
    ("uppercase-hex", _go(_REFERENCE).replace(r"\u003c", r"\u003C").replace(r"\u003e", r"\u003E")),
    ("unicode", json.dumps(_REFERENCE)[1:-1]),
    ("php", _php(_REFERENCE)),
    ("go-and-slash", _go(_REFERENCE).replace("/", r"\/")),
    ("nested-go", _nest(_go(_REFERENCE))),
    ("nested-php", _nest(_php(_REFERENCE))),
    ("html", html.escape(_REFERENCE, quote=False)),
    ("percent", _percent(_REFERENCE)),
    (
        "lowercase-percent",
        re.sub(r"%[0-9A-F]{2}", lambda match: match.group().lower(), _percent(_REFERENCE)),
    ),
    ("percent-entire-url", quote(_REFERENCE, safe="")),
    ("percent-and-go", _go(_percent(_REFERENCE))),
]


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


@pytest.mark.parametrize("folded", [False, True], ids=["continuous", "folded"])
def test_large_inline_image_storage_is_bounded(folded: bool) -> None:
    data = b"x" * 96_000 + b"unique image tail"
    encoded = (encodebytes(data) if folded else b64encode(data)).decode()
    original = f"data:image/png;base64,{encoded}"
    stored = Response(original, "stop").stored_body()["choices"][0]["message"]["content"]
    if folded:
        raw = original.encode()
        assert stored == f"[image field sha256={sha256(raw).hexdigest()} bytes={len(raw)}]"
    else:
        assert stored == f"[image sha256={sha256(data).hexdigest()[:12]} bytes={len(data)}]"
    assert len(stored.encode()) < 32 * 1024
    assert encoded.splitlines()[-1][-16:] not in stored


def test_large_slash_escaped_sent_image_uses_exact_inline_fast_path(monkeypatch) -> None:
    data = b"x" * 60_000
    reference = f"data:image/png;base64,{b64encode(data).decode()}"
    original = reference.replace("/", r"\/", 1)
    compile_pattern = provider_module.compile_pattern

    def bounded_pattern(pattern: str):
        assert len(pattern) < 1024, "不能为大图回显展开整张图的正则"
        return compile_pattern(pattern)

    monkeypatch.setattr(provider_module, "compile_pattern", bounded_pattern)
    stored = Response(original, "stop").stored_body(_request(reference))
    assert stored["choices"][0]["message"]["content"] == (
        f"[image sha256={sha256(data).hexdigest()[:12]} bytes={len(data)} "
        f"reference_sha256={sha256(reference.encode()).hexdigest()}]"
    )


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
