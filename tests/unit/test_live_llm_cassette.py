import json
from pathlib import Path

import pytest

from human.llm.provider import ReplayProvider, Request

_CASSETTE = Path(__file__).resolve().parents[1] / "cassettes/live_smoke.json"


@pytest.mark.asyncio
async def test_replays_live_json_and_truncation() -> None:
    cassette = json.loads(_CASSETTE.read_text(encoding="utf-8"))
    replay = ReplayProvider(_CASSETTE)
    parsed_pairs = set()
    truncated = False
    for entry in cassette.values():
        request = entry["request"]
        response = await replay.complete(
            Request(
                model=request["model"],
                messages=request["messages"],
                reasoning_effort=request["reasoning_effort"],
                max_tokens=request["max_tokens"],
                temperature=request.get("temperature"),
            )
        )
        if request["max_tokens"] == 5:
            if (request["model"], request["reasoning_effort"]) == ("glm-5.2", "none"):
                assert response.finish_reason == "length"
                assert response.usage.output_tokens >= request["max_tokens"]
                truncated = True
            continue
        reply = json.loads(response.content or "")
        assert isinstance(reply["reply"], str) and reply["reply"]
        parsed_pairs.add((request["model"], request["reasoning_effort"]))
        if (request["model"], request["reasoning_effort"]) == ("deepseek-v4.1-flash", "none"):
            assert response.usage.reasoning_tokens == 0
    assert truncated
    assert {
        ("deepseek-v4.1-flash", "none"),
        ("deepseek-v4.1-flash", "low"),
        ("glm-5.3-flash", "low"),
        ("glm-5.3-flash", "none"),
    } <= parsed_pairs
