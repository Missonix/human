import json
from base64 import b64encode
from hashlib import sha256

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, SecretStr

from human.config import Config
from human.core.clock import RealClock
from human.core.errors import LLMUnavailable
from human.llm.provider import Message, OpenDesignProvider
from human.llm.service import LLM
from human.store.db import connect


class Reply(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"reply": "好"}})
    reply: str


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
                    f"Invalid image [image sha256={sha256(image).hexdigest()[:12]} bytes={len(image)}] at "
                    f"[image reference_sha256={sha256(external.encode()).hexdigest()[:12]} "
                    f"reference_bytes={len(external.encode())}]"
                ),
            },
        },
    }
