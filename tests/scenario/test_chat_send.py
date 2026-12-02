from collections.abc import Callable, Iterable
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from json import dumps

import pytest

from human.channels.base import Conversation
from human.channels.cli_sim import CliSim, SendStep
from human.config import Config, DurationRange
from human.core.clock import TZ, Clock, SimClock
from human.llm.provider import FakeProvider, FakeStep, Response
from human.runtime.life import ModeChange, TimeJump, start_runtime
from human.store.chat import Inbound, read_character
from human.store.db import connect

_START = datetime(2026, 11, 30, 12, tzinfo=TZ)


def _reply(*texts: str) -> Response:
    return Response(
        dumps(
            {
                "reply": "now",
                "inner_thought": "直接回一句",
                "messages": [{"key": f"m{i}", "text": text} for i, text in enumerate(texts)],
            },
            ensure_ascii=False,
        ),
        "stop",
    )


@asynccontextmanager
async def _running_chat(
    config: Config,
    responses: Iterable[Response | FakeStep],
    *,
    thinking_seconds: float = 10,
    steps: Callable[[Clock], Iterable[SendStep]] = lambda _: (),
):
    config = config.model_copy(
        update={
            "clock": config.clock.model_copy(update={"start": _START}),
            "runtime": config.runtime.model_copy(
                update={
                    "classes": (),
                    "free_glance_seconds": DurationRange(minimum=1, maximum=1),
                    "read_quiet_seconds": 1,
                    "thinking_seconds": DurationRange(
                        minimum=thinking_seconds, maximum=thinking_seconds
                    ),
                    "typing_jitter_seconds": 0,
                }
            ),
        }
    )
    life = await start_runtime(
        config,
        start_at=_START,
        channel_factory=lambda clock: CliSim(config, clock, send_steps=steps(clock)),
        provider_factory=lambda clock: FakeProvider(clock, responses),
    )
    assert isinstance(life.clock, SimClock)
    try:
        life.submit(ModeChange("normal"))
        await life.clock.advance(timedelta())
        yield life
    finally:
        await life.stop()


async def _sent(config, life, peer="小周"):
    character_id, _ = await read_character(config)
    conversation = Conversation(character_id, "cli_sim", "jiang-haiyi", peer)
    assert isinstance(life.channel, CliSim)
    observer = life.clock.spawn(life.channel.history(conversation), name="inspect-phone-deliveries")
    await life.clock.advance(timedelta())
    return [row for row in observer.result() if row.kind == "message"]


async def _rows(config, query):
    async with connect(config) as conn:
        return await (await conn.execute(query)).fetchall()


@pytest.mark.asyncio
async def test_new_message_cancels_batch_whose_first_send_has_not_started(sandbox_database):
    config = sandbox_database
    async with _running_chat(config, [_reply("旧回答"), _reply("新回答")]) as life:
        life.submit(Inbound("小周", "第一条私信", channel_seq=1))
        await life.clock.advance(timedelta(seconds=1))
        assert await _rows(config, "SELECT content, status FROM public.outbox") == [
            ("旧回答", "planned")
        ]
        assert not await _sent(config, life)

        life.submit(Inbound("小周", "又有一条私信", channel_seq=2))
        await life.clock.advance(timedelta(seconds=30))

        assert [row.content for row in await _sent(config, life)] == ["新回答"]
        assert await _rows(
            config, "SELECT content, status FROM public.outbox ORDER BY planned_world_time"
        ) == [("旧回答", "cancelled"), ("新回答", "sent")]


@pytest.mark.asyncio
async def test_new_message_keeps_batch_that_has_already_started(sandbox_database):
    config = sandbox_database
    gates = []

    def send_steps(clock):
        gates.append(clock.event())
        return (SendStep(gate=gates[0]),)

    async with _running_chat(
        config, [_reply("旧一", "旧二"), _reply("新回答")], steps=send_steps
    ) as life:
        life.submit(Inbound("小周", "第一条私信", channel_seq=1))
        await life.clock.advance(timedelta(seconds=13))
        assert await _rows(config, "SELECT status FROM public.outbox ORDER BY seq_in_batch") == [
            ("sending",),
            ("planned",),
        ]
        assert not await _sent(config, life)

        life.submit(Inbound("小周", "这又是一条私信", channel_seq=2))
        await life.clock.advance(timedelta())
        assert await _rows(config, "SELECT version FROM public.conversations") == [(1,)]
        gates[0].set()
        await life.clock.advance(timedelta(seconds=60))

        assert [row.content for row in await _sent(config, life)] == ["旧一", "旧二", "新回答"]
        assert await _rows(config, "SELECT version FROM public.conversations") == [(2,)]


@pytest.mark.asyncio
async def test_pending_input_for_b_beats_due_reply_after_a_unblocks(sandbox_database):
    config = sandbox_database
    gates = []

    def send_steps(clock):
        gates.append(clock.event())
        return (SendStep(gate=gates[0]),)

    async with _running_chat(
        config,
        [_reply("甲回答"), _reply("乙旧回答"), _reply("乙新回答")],
        thinking_seconds=0,
        steps=send_steps,
    ) as life:
        life.submit(Inbound("甲", "你在吗", channel_seq=1))
        await life.clock.advance(timedelta(seconds=1))
        life.submit(Inbound("乙", "在忙什么", channel_seq=1))
        await life.clock.advance(timedelta(seconds=4))
        first, second = await _rows(
            config,
            "SELECT content, status, planned_world_time FROM public.outbox"
            " ORDER BY planned_world_time",
        )
        assert first[:2] == ("甲回答", "sending")
        assert second[:2] == ("乙旧回答", "planned")
        assert second[2] < life.clock.now()

        life.submit(Inbound("乙", "刚才问错了，你晚点有空吗", channel_seq=2))
        gates[0].set()
        await life.clock.advance(timedelta(seconds=20))

        assert [row.content for row in await _sent(config, life, "甲")] == ["甲回答"]
        assert [row.content for row in await _sent(config, life, "乙")] == ["乙新回答"]
        assert await _rows(
            config,
            "SELECT status, send_started_world_time FROM public.outbox WHERE content = '乙旧回答'",
        ) == [("cancelled", None)]


@pytest.mark.asyncio
async def test_later_batch_waits_behind_older_batch_still_typing(sandbox_database):
    config = sandbox_database
    long_message = "我晚一点还有个作业要交，等室友回来就一起出门吃饭。"
    async with _running_chat(
        config, [_reply("好", long_message), _reply("行")], thinking_seconds=0
    ) as life:
        life.submit(Inbound("小周", "第一条私信", channel_seq=1))
        await life.clock.advance(timedelta(seconds=3))
        assert [row.content for row in await _sent(config, life)] == ["好"]

        life.submit(Inbound("小周", "又一条私信", channel_seq=2))
        await life.clock.advance(timedelta(seconds=3))

        rows = await _rows(
            config,
            "SELECT content, planned_world_time, status FROM public.outbox"
            " WHERE status = 'planned' ORDER BY planned_world_time",
        )
        assert [row[0] for row in rows] == ["行", long_message]
        assert rows[0][1] <= life.clock.now() < rows[1][1]
        assert [row.content for row in await _sent(config, life)] == ["好"]

        await life.clock.advance(timedelta(seconds=20))
        assert [row.content for row in await _sent(config, life)] == ["好", long_message, "行"]


@pytest.mark.asyncio
async def test_actual_delivery_times_include_thinking_and_each_typing_gap(sandbox_database):
    config = sandbox_database
    texts = ("回来了", "刚才走开了一会儿", "晚饭吃了没")
    async with _running_chat(
        config,
        [FakeStep(_reply(*texts), delay_seconds=30)],
        steps=lambda _: (SendStep(delay=timedelta(seconds=8)),),
    ) as life:
        life.submit(Inbound("小周", "你在吗", channel_seq=1))
        await life.clock.advance(timedelta(seconds=31))
        assert not await _sent(config, life)
        await life.clock.advance(timedelta(seconds=30))

        deliveries = await _sent(config, life)
        assert tuple(row.content for row in deliveries) == texts
        statement = (
            "SELECT o.send_started_world_time, t.finished_world_time FROM public.outbox o"
            " JOIN public.batches b ON b.batch_id = o.batch_id"
            " JOIN public.thoughts t ON t.thought_id = b.thought_id ORDER BY o.seq_in_batch"
        )
        first_started, finished_at = (await _rows(config, statement))[0]
        assert finished_at == _START + timedelta(seconds=31)
        assert first_started - finished_at == timedelta(seconds=1 + len(texts[0]) * 0.25)
        assert deliveries[0].delivered_world_time - first_started == timedelta(seconds=8)
        for previous, current, text in zip(deliveries, deliveries[1:], texts[1:], strict=False):
            assert current.delivered_world_time - previous.delivered_world_time == timedelta(
                seconds=1 + len(text) * 0.25
            )


@pytest.mark.asyncio
async def test_time_jump_can_advance_past_a_slow_channels_deadline(sandbox_database):
    config = sandbox_database
    async with _running_chat(
        config,
        [_reply("甲回答"), _reply("乙回答")],
        steps=lambda _: (SendStep(delay=timedelta(seconds=30)),),
    ) as life:
        life.submit(Inbound("甲", "你在吗", channel_seq=1))
        await life.clock.advance(timedelta(seconds=1))
        life.submit(Inbound("乙", "在忙什么", channel_seq=1))
        await life.clock.advance(timedelta(seconds=12))
        assert await _rows(
            config, "SELECT content, status FROM public.outbox ORDER BY planned_world_time"
        ) == [("甲回答", "sending"), ("乙回答", "planned")]

        target = life.clock.now() + timedelta(seconds=12)
        life.submit(TimeJump(target))
        await life.clock.advance_to(target)

        assert not await _sent(config, life, "甲")
        assert [row.content for row in await _sent(config, life, "乙")] == ["乙回答"]
        rows = await _rows(
            config,
            "SELECT content, status, send_started_world_time FROM public.outbox"
            " ORDER BY send_started_world_time",
        )
        assert [row[:2] for row in rows] == [("甲回答", "unverified"), ("乙回答", "sent")]
        assert rows[1][2] - rows[0][2] == timedelta(seconds=config.runtime.send_timeout_seconds)
        _, progress = await read_character(config)
        assert progress >= target
