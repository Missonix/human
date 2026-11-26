import json
from base64 import b64encode
from hashlib import sha256
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, HttpUrl, SecretStr

from human.config import Config
from human.core.clock import RealClock
from human.core.errors import CassetteUnfaithful, LLMUnavailable
from human.llm.provider import Message, OpenDesignProvider, RecordingProvider, ReplayProvider
from human.llm.service import LLM
from human.store.db import connect


class Reply(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"reply": "好"}})
    reply: str


class ImageReply(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"example": {"image": "https://example.invalid/image", "caption": "好"}}
    )
    image: HttpUrl
    caption: str


@pytest.mark.asyncio
async def test_gateway_error_stores_only_image_digests(sandbox_database: Config) -> None:
    image = b"image bytes to remove from gateway diagnostics"
    encoded = b64encode(image).decode()
    url = f"data:image/png;base64,{encoded}"
    external = "https://images.invalid/cat.png?signature=private"
    messages: list[Message] = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "image_url", "image_url": {"url": external}},
            ],
        },
    ]

    def respond(request: httpx.Request) -> httpx.Response:
        images = json.loads(request.content)["messages"][-1]["content"]
        assert [part["image_url"]["url"] for part in images] == [url, external]
        return httpx.Response(
            400, json={"error": {"message": f"Invalid image {url} at {external}"}}
        )

    provider = OpenDesignProvider(
        SecretStr("mock-token"),
        base_url="https://mock.invalid/v1",
        request_timeout_seconds=3,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    clock = RealClock()
    llm = await LLM.open(sandbox_database, clock, provider=provider)
    try:
        with pytest.raises(LLMUnavailable):
            await llm.probe(route="vision", messages=messages, output=Reply)
    finally:
        await llm.close()
        await clock.close()

    async with connect(sandbox_database) as conn:
        row = await (
            await conn.execute(
                """
                SELECT status, response FROM public.llm_calls
                JOIN public.llm_call_payloads USING (call_id)
                """
            )
        ).fetchone()
    assert row is not None
    status, payload = row
    assert status == "error"
    assert payload == {
        "status_code": 400,
        "body": {
            "error": {
                "message": (
                    f"Invalid image [image sha256={sha256(image).hexdigest()[:12]} bytes={len(image)} "
                    f"reference_sha256={sha256(url.encode()).hexdigest()}] at "
                    f"[image reference_sha256={sha256(external.encode()).hexdigest()[:12]} "
                    f"reference_bytes={len(external.encode())}]"
                ),
            },
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("malformed_json", [True, False], ids=["syntax", "schema"])
async def test_invalid_completion_sanitizes_stored_reply_and_repair_history(
    sandbox_database: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, malformed_json: bool
) -> None:
    image = b"inline png payload returned only by the gateway"
    encoded = b64encode(image).decode()
    inline = f"data:image/png;base64,{encoded}"
    supplied = "https://images.invalid/opaque/another?image_key=private"
    signed = f"{supplied}&X-Amz-Signature=private"
    supplied_with_parentheses = "https://images.invalid/fetch?sig=HEAD(TAIL)"
    signed_path = "https://images.invalid/cat(1).png?X-Amz-Signature=PRIVATE"
    ordinary_link = "https://docs.invalid/usage"
    unsent_lookalike = "https://docs.invalid/reference.png?signature=not-the-sent-image"
    escaped_signed = signed.replace("/", r"\/")
    references = (
        f"{inline}, {escaped_signed}, {supplied}, {supplied_with_parentheses}. "
        f"[图片]({signed_path})。 See {ordinary_link} and {unsent_lookalike}."
    )
    output_model: type[BaseModel]
    if malformed_json:
        output_model, original, repair_reply = Reply, references, '{"reply":"好"}'
    else:
        output_model = ImageReply
        original = json.dumps({"image": signed_path, "notes": references}, ensure_ascii=False)
        repair_reply = json.dumps({"image": ordinary_link, "caption": "好"}, ensure_ascii=False)
    messages: list[Message] = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": url}}
                for url in (supplied, signed, supplied_with_parentheses, signed_path)
            ],
        }
    ]
    requests: list[dict[str, object]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        text = original if len(requests) == 1 else repair_reply
        if len(requests) > 1:
            assert body["messages"][-2] == {"role": "assistant", "content": original}
        return httpx.Response(
            200, json={"choices": [{"finish_reason": "stop", "message": {"content": text}}]}
        )

    cassette = tmp_path / "vision.json"
    provider = RecordingProvider(
        OpenDesignProvider(
            SecretStr("mock-token"),
            base_url="https://mock.invalid/v1",
            request_timeout_seconds=3,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        ),
        cassette,
    )
    clock = RealClock()
    llm = await LLM.open(sandbox_database, clock, provider=provider)
    try:
        result = await llm.call(route="vision", messages=messages, output=output_model)
        assert (
            result.output == output_model.model_validate_json(repair_reply) and len(requests) == 2
        )
    finally:
        await llm.close()
        await clock.close()

    async with connect(sandbox_database) as conn:
        rows = await (
            await conn.execute(
                """
                SELECT status, request, response FROM public.llm_calls
                JOIN public.llm_call_payloads USING (call_id)
                ORDER BY attempt
                """
            )
        ).fetchall()
    assert [row[0] for row in rows] == ["invalid_output", "ok"]
    stored_reply = rows[0][2]["choices"][0]["message"]["content"]
    assert rows[1][1]["messages"][-2] == {"role": "assistant", "content": stored_reply}
    assert f"[image sha256={sha256(image).hexdigest()[:12]} bytes={len(image)}]" in stored_reply
    assert all(
        sha256(url.encode()).hexdigest()[:12] in stored_reply
        for url in (signed, supplied, signed_path, supplied_with_parentheses)
    )
    assert ordinary_link in stored_reply and unsent_lookalike in stored_reply
    persisted = json.dumps(rows) + cassette.read_text()
    assert all(
        raw not in persisted
        for raw in (inline, encoded, "X-Amz-Signature", signed, supplied, "(TAIL)", "cat(1).png")
    )

    async def unexpected_send(*args: object, **kwargs: object) -> httpx.Response:
        pytest.fail("修复回放发出了 HTTP 请求")

    monkeypatch.setattr(httpx.AsyncClient, "send", unexpected_send)
    replay_clock = RealClock()
    replay_llm = await LLM.open(sandbox_database, replay_clock, provider=ReplayProvider(cassette))
    try:
        with pytest.raises(CassetteUnfaithful):
            await replay_llm.call(route="vision", messages=messages, output=output_model)
    finally:
        await replay_llm.close()
        await replay_clock.close()

    async with connect(sandbox_database) as conn:
        statuses = await (
            await conn.execute("SELECT status FROM public.llm_calls ORDER BY call_id")
        ).fetchall()
    assert statuses == [("invalid_output",), ("ok",), ("error",)]
