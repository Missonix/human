from datetime import datetime, timedelta

import pytest

from human.core.clock import TZ, SimClock
from human.core.rng import Rng
from human.llm.provider import Request
from human.mind.chat import ChatLine, PromiseSnapshot, build_chat_prompt, chat_output_for
from human.promises.dates import PromiseDateRules
from human.runtime.fake import TerminalFakeProvider


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("day", "text", "evening", "expected_when"),
    [
        (1, "我上周四有个面试", 20, None),
        (1, "我上星期四有个面试", 20, None),
        (1, "我上礼拜四有个面试", 20, None),
        (1, "我上个周四有个面试", 20, None),
        (4, "这周四的面试刚结束", 20, None),
        (3, "这周四我有个面试", 18, None),
        (3, "这周四我有个面试", 20, "这周四晚上"),
    ],
    ids=[
        "last-week",
        "last-week-xingqi",
        "last-week-libai",
        "previous-week",
        "last-day",
        "past-configured-evening",
        "upcoming-evening",
    ],
)
async def test_terminal_fake_promises_only_resolvable_interview_times(
    day: int, text: str, evening: int, expected_when: str | None
) -> None:
    now = datetime(2026, 12, day, 19, tzinfo=TZ)
    clock = SimClock(now)
    rules = PromiseDateRules(evening_minute_of_day=evening * 60)
    provider = TerminalFakeProvider(clock, Rng(1), date_rules=rules)
    request = Request(
        "fake",
        build_chat_prompt(now, "空闲", "小周", [ChatLine(now, text, 1)], read_watermark_seq=1),
        "none",
        256,
    )
    try:
        response = await provider.complete(request)
    finally:
        await clock.close()

    assert response.content is not None
    snapshot = PromiseSnapshot(due_promises=[], validation_basis=now, date_rules=rules)
    result = chat_output_for(snapshot).model_validate_json(response.content)
    if expected_when is None:
        assert result.reply == "now"
        assert not result.promises
    else:
        assert [promise.when_text for promise in result.promises] == [expected_when]


@pytest.mark.asyncio
async def test_terminal_fake_reads_latest_inbound_promise_in_weekday_history() -> None:
    now = datetime(2026, 12, 1, 18, 25, tzinfo=TZ)
    clock = SimClock(now)
    rules = PromiseDateRules()
    provider = TerminalFakeProvider(clock, Rng(1), date_rules=rules)
    history = [
        ChatLine(now - timedelta(days=1), "我上周四有个面试", 1),
        ChatLine(now - timedelta(minutes=1), "我这周四还有个面试", 2),
        ChatLine(now, "我周五也有个面试"),
    ]
    prompt = build_chat_prompt(now, "空闲", "小周", history, read_watermark_seq=2)
    try:
        response = await provider.complete(Request("fake", prompt, "none", 256))
    finally:
        await clock.close()

    assert response.content is not None
    snapshot = PromiseSnapshot(due_promises=[], validation_basis=now, date_rules=rules)
    result = chat_output_for(snapshot).model_validate_json(response.content)
    assert [promise.when_text for promise in result.promises] == ["这周四晚上"]


@pytest.mark.asyncio
async def test_terminal_fake_uses_sunday_snapshot_after_crossing_into_monday() -> None:
    basis = datetime(2026, 11, 29, 23, 59, 59, tzinfo=TZ)
    called_at = basis + timedelta(seconds=2)
    clock = SimClock(called_at)
    rules = PromiseDateRules()
    provider = TerminalFakeProvider(clock, Rng(1), date_rules=rules)
    request = Request(
        "fake",
        build_chat_prompt(
            basis, "空闲", "小周", [ChatLine(basis, "我这周四有个面试", 1)], read_watermark_seq=1
        ),
        "none",
        256,
    )
    try:
        response = await provider.complete(request)
    finally:
        await clock.close()

    assert response.content is not None
    snapshot = PromiseSnapshot(due_promises=[], validation_basis=basis, date_rules=rules)
    output = chat_output_for(snapshot).model_validate_json(response.content)
    assert not output.promises
    assert provider.requests == [request]
