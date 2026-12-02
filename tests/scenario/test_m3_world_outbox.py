"""A multipart reply is checked against committed facts before each delivery."""

from datetime import datetime, timedelta

import pytest
from conftest import DatabaseFactory

from human.channels.cli_sim import CliSim
from human.config import Config, DurationRange
from human.core.clock import TZ, Clock, SimClock
from human.expression.chat import typing_time
from human.llm.provider import FakeProvider, Response
from human.mind.chat import (
    ChatOutput,
    DuePromiseDecision,
    FuturePlanDraft,
    MessageDraft,
    PromiseDraft,
)
from human.runtime.life import start_runtime, switch_mode
from human.store.chat import Inbound
from human.store.db import connect

_STALE = "现在我读大四上学期"
_CORRECTED = "刚开始放寒假"


def _response(
    *texts: str, include_plan: bool = False, promise: PromiseDraft | None = None, ask: bool = False
) -> Response:
    return Response(
        ChatOutput(
            reply="now",
            inner_thought="告诉她我的近况",
            messages=[
                MessageDraft(key=f"m{number}", text=text) for number, text in enumerate(texts, 1)
            ],
            future_plans=(
                [FuturePlanDraft(message_key="m3", when_text="明天", plan_text="回家")]
                if include_plan
                else []
            ),
            promises=[promise] if promise is not None else [],
            due_promises=(
                [DuePromiseDecision(handle="P1", asked=True, message_key=f"m{len(texts)}")]
                if ask
                else []
            ),
        ).model_dump_json(),
        "stop",
    )


def _configured(config: Config) -> Config:
    zero = DurationRange(minimum=0, maximum=0)
    runtime = config.runtime.model_copy(
        update={
            "free_glance_seconds": zero,
            "class_glance_seconds": zero,
            "read_quiet_seconds": 0,
            "thinking_seconds": zero,
            "typing_jitter_seconds": 0,
            "rethink_seconds": 5,
        }
    )
    return config.model_copy(update={"runtime": runtime})


@pytest.mark.asyncio
@pytest.mark.parametrize("corrected", [True, False], ids=["retry", "retry-cap"])
async def test_second_part_crossing_fact_change_keeps_first_and_rethinks(
    database_factory: DatabaseFactory, corrected: bool
) -> None:
    boundary = datetime(2027, 1, 18, tzinfo=TZ)
    db = await database_factory(as_of=boundary - timedelta(seconds=4))
    config = _configured(db.config)
    responses = [_response("嗯嗯", _STALE, "明天回家", include_plan=True)]
    responses.extend([_response(_CORRECTED)] if corrected else [_response(_STALE)] * 2)
    provider: FakeProvider | None = None

    def make_provider(clock: Clock) -> FakeProvider:
        nonlocal provider
        provider = FakeProvider(clock, by_request={("chat", "chat"): responses})
        return provider

    await switch_mode(config, "normal")
    life = await start_runtime(config, provider_factory=make_provider)
    try:
        assert isinstance(life.clock, SimClock) and isinstance(life.channel, CliSim)
        life.submit(Inbound("小周", "你这几天在做什么"))
        await life.clock.advance_to(boundary + timedelta(seconds=2))
        first = [item for item in life.channel.drain_activity() if item.kind == "message"]
        assert [item.content for item in first] == ["嗯嗯"]
        assert first[0].delivered_world_time < boundary
        async with connect(config) as conn:
            entries = await (
                await conn.execute(
                    "SELECT outbox_id, content, status FROM public.outbox ORDER BY seq_in_batch"
                )
            ).fetchall()
            assert [(text, status) for _, text, status in entries] == [
                ("嗯嗯", "sent"),
                (_STALE, "cancelled"),
                ("明天回家", "cancelled"),
            ]
            stopped_at = await (
                await conn.execute(
                    """
                    SELECT world_time, payload->'fact_keys', payload->>'outbox_id'
                    FROM public.domain_events WHERE event_type = 'life.key_fact_conflict'
                    """
                )
            ).fetchone()
            assert stopped_at is not None
            assert stopped_at[0] >= boundary
            assert stopped_at[1:] == (["semester"], str(entries[1][0]))
            assert await (
                await conn.execute("SELECT status FROM public.reservations WHERE kind = 'plan'")
            ).fetchall() == [("released",)]
            assert await (
                await conn.execute("SELECT kind, status FROM public.mailbox WHERE kind = 'rethink'")
            ).fetchall() == [("rethink", "pending")]

        await life.clock.advance(timedelta(seconds=20))
        sent = [item.content for item in life.channel.drain_activity() if item.kind == "message"]
        assert sent == ([_CORRECTED] if corrected else [])
        assert provider is not None
        assert len(provider.requests) == (2 if corrected else 3)
        for request in provider.requests[1:]:
            context = request.messages[1]["content"]
            assert isinstance(context, str)
            assert '我："嗯嗯"' in context and "现在是寒假" in context
        async with connect(config) as conn:
            assert await (
                await conn.execute(
                    "SELECT retry_count, status FROM public.thoughts ORDER BY thought_seq"
                )
            ).fetchall() == (
                [(0, "failed"), (1, "done")]
                if corrected
                else [(0, "failed"), (1, "failed"), (2, "failed")]
            )
            assert await (
                await conn.execute(
                    """
                    SELECT payload->>'reason' FROM public.domain_events
                    WHERE event_type = 'life.thought_gave_up'
                    """
                )
            ).fetchall() == ([] if corrected else [("KeyFactConflict",)])
    finally:
        await life.stop()


@pytest.mark.asyncio
async def test_partial_proactive_promise_retries_only_at_its_next_alarm(
    database_factory: DatabaseFactory,
) -> None:
    boundary = datetime(2027, 1, 18, tzinfo=TZ)
    first_due = boundary - timedelta(seconds=4)
    promised = "今晚我来问你面试结果"
    greeting = "嗯嗯"
    stale_question = f"{_STALE}。面试咋样了？"
    question = "面试咋样了？"
    start = first_due - timedelta(minutes=1) - typing_time(promised, jitter_seconds=0)
    config = _configured((await database_factory(as_of=start)).config)
    date_rules = config.runtime.promise_dates.model_copy(update={"today_offset_minutes": 1})
    config = config.model_copy(
        update={"runtime": config.runtime.model_copy(update={"promise_dates": date_rules})}
    )
    responses = [
        _response(
            promised, promise=PromiseDraft(topic="面试结果", when_text="今晚", message_key="m1")
        ),
        _response(greeting, stale_question, ask=True),
        _response(question, ask=True),
    ]
    provider: FakeProvider | None = None

    def make_provider(clock: Clock) -> FakeProvider:
        nonlocal provider
        provider = FakeProvider(clock, by_request={("chat", "chat"): responses})
        return provider

    await switch_mode(config, "normal")
    life = await start_runtime(config, provider_factory=make_provider)
    promise_state = "SELECT status, run_seq, chances_used FROM public.promises"
    pending_due = """
        SELECT due_world_time FROM public.mailbox WHERE kind = 'promise_due' AND status = 'pending'
    """
    try:
        assert isinstance(life.clock, SimClock) and isinstance(life.channel, CliSim)
        life.submit(Inbound("小周", "今天下午面试"))
        await life.clock.advance_to(first_due - timedelta(seconds=1))
        async with connect(config) as conn:
            assert await (await conn.execute(pending_due)).fetchall() == [(first_due,)]

        await life.clock.advance_to(boundary + timedelta(seconds=10))
        delivered = [item for item in life.channel.drain_activity() if item.kind == "message"]
        assert [item.content for item in delivered] == [promised, greeting]
        assert delivered[-1].delivered_world_time < boundary
        async with connect(config) as conn:
            entries = await (
                await conn.execute(
                    """
                    SELECT o.content, o.status, o.fulfills_promise_id IS NOT NULL
                    FROM public.outbox o JOIN public.batches b USING (batch_id)
                    JOIN public.thoughts t USING (thought_id)
                    WHERE t.trigger_kind = 'promise' ORDER BY o.seq_in_batch
                    """
                )
            ).fetchall()
            assert entries == [(greeting, "sent", False), (stale_question, "cancelled", True)]
            [(failed_at,)] = await (
                await conn.execute(
                    """
                    SELECT world_time FROM public.domain_events
                    WHERE event_type = 'life.key_fact_conflict' AND payload->>'outbox_id' IS NOT NULL
                    """
                )
            ).fetchall()
            assert failed_at >= boundary
            next_due = failed_at + timedelta(minutes=30)
            assert await (await conn.execute(pending_due)).fetchall() == [(next_due,)]
            assert await (await conn.execute(promise_state)).fetchall() == [("pending", 2, 1)]
            assert (
                await (
                    await conn.execute("SELECT status FROM public.mailbox WHERE kind = 'rethink'")
                ).fetchall()
                == []
            )

        await life.clock.advance_to(next_due - timedelta(seconds=1))
        assert provider is not None and len(provider.requests) == 2
        assert not [item for item in life.channel.drain_activity() if item.kind == "message"]

        await life.clock.advance_to(next_due + timedelta(minutes=1))
        assert len(provider.requests) == 3
        assert [
            item.content for item in life.channel.drain_activity() if item.kind == "message"
        ] == [question]
        async with connect(config) as conn:
            assert await (await conn.execute(promise_state)).fetchall() == [("fulfilled", 2, 1)]
            assert await (await conn.execute(pending_due)).fetchall() == []
    finally:
        await life.stop()
