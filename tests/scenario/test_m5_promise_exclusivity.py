from datetime import datetime, timedelta

import pytest
from test_m5_relationships_emotions import _modify, _occupy_slot, _quiet_social
from test_promises import _PROMISE, _STATE, _promise, _receive, _register, _scenario

from human.channels.cli_sim import SendStep
from human.config import Config
from human.llm.provider import FakeStep, RequestRejected, Response
from human.mind.chat import ChatOutput, DuePromiseDecision, MessageDraft
from human.store.chat import ChatTransaction

pytestmark = pytest.mark.asyncio


def _due_reply(text: str, *, romantic: bool = False) -> Response:
    output = ChatOutput(
        reply="now",
        inner_thought="记得这件约好的事",
        messages=[MessageDraft(key="question", text=text)],
        due_promises=[DuePromiseDecision(handle="P1", asked=True, message_key="question")],
        romantic_tone=romantic,
    )
    return Response(output.model_dump_json(), "stop")


async def _move_due_forward(tx: ChatTransaction) -> datetime:
    due_at = tx.now + timedelta(seconds=10)
    await tx.conn.execute(
        "UPDATE public.promises SET due_world_time = %s WHERE character_id = %s",
        (due_at, tx.character_id),
    )
    await tx.conn.execute(
        """
        UPDATE public.mailbox SET due_world_time = %s
        WHERE character_id = %s AND kind = 'promise_due' AND status = 'pending'
        """,
        (due_at, tx.character_id),
    )
    return due_at


@pytest.mark.parametrize(
    ("gate", "outcome"),
    [
        ("channel", "sent"),
        ("begin_send", "retry-cap"),
        ("channel", "model-failure"),
        ("begin_send", "stale"),
    ],
)
async def test_promised_question_keeps_same_round_through_exclusivity_rethinking(
    sandbox_database: Config, gate: str, outcome: str
) -> None:
    romantic = _due_reply("我好想你，面试怎么样", romantic=True)
    reserved = "今天面试还顺利吗"
    second_reply = (
        FakeStep(_due_reply(reserved), delay_seconds=20) if outcome == "stale" else romantic
    )
    last_reply = (
        RequestRejected({"error": "fixture rejection"})
        if outcome == "model-failure"
        else (_due_reply(reserved) if outcome == "sent" else romantic)
    )
    async with _scenario(
        _quiet_social(sandbox_database),
        _promise(),
        romantic,
        second_reply,
        last_reply,
        send_steps=[SendStep(), SendStep(delay=timedelta(seconds=8))],
    ) as chat:
        await _register(chat)
        [(promise_id,)] = await chat.select("SELECT promise_id FROM public.promises")
        due_at = await _modify(chat, _move_due_forward)
        await chat.clock.advance_to(due_at + timedelta(seconds=6 if gate == "channel" else 1))
        assert await chat.select(_STATE) == [("asking", 1, 0, 0)]
        assert await chat.select("SELECT status FROM public.outbox WHERE is_romantic") == [
            ("sending" if gate == "channel" else "planned",)
        ]

        await _occupy_slot(chat)
        if outcome == "stale":
            await chat.advance(7)

            async def invalidate(tx: ChatTransaction) -> None:
                await tx.conn.execute(
                    "UPDATE public.conversations SET version = version + 1 WHERE character_id = %s",
                    (tx.character_id,),
                )

            await _modify(chat, invalidate)
        await chat.advance(25)

        retained = ("rethink", 2, f"{promise_id}:1", str(promise_id), "1")
        assert await chat.select(
            """
            SELECT trigger_kind, exclusivity_retries, promise_retry_ref,
                   input_snapshot #>> '{due_promises,0,promise_id}',
                   input_snapshot #>> '{due_promises,0,run_seq}'
            FROM public.thoughts WHERE trigger_kind IN ('promise', 'rethink')
            ORDER BY thought_seq
            """
        ) == [
            ("promise", 0, None, str(promise_id), "1"),
            ("rethink", 1, f"{promise_id}:1", str(promise_id), "1"),
            *([] if outcome == "stale" else [retained]),
        ]
        thought_rejections = {"stale": 0, "retry-cap": 2}.get(outcome, 1)
        assert await chat.select(
            "SELECT payload->>'gate' FROM public.domain_events "
            "WHERE event_type = 'life.romantic_exclusivity_blocked' ORDER BY seq"
        ) == [(gate,), *([("thought_done",)] * thought_rejections)]
        alarms = await chat.select(
            "SELECT ref FROM public.mailbox WHERE kind = 'promise_due' AND status = 'pending'"
        )
        if outcome == "sent":
            assert await _receive(chat) == [_PROMISE, reserved]
            assert await chat.select(_STATE) == [("fulfilled", 1, 0, 0)]
            assert alarms == []
        else:
            assert await _receive(chat) == [_PROMISE]
            counters = (0, 1) if outcome == "stale" else (1, 0)
            assert await chat.select(_STATE) == [("pending", 2, *counters)]
            assert alarms == [(f"{promise_id}:2",)]
