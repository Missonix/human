from datetime import timedelta

import pytest
from test_promises import _scenario

from human.channels.cli_sim import SendStep
from human.llm.provider import Response
from human.mind.chat import ChatOutput, MessageDraft, PromiseDraft

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("outcome", ("failed", "uncertain"))
async def test_registration_waits_for_confirmation_and_uses_date_rules_across_restart(
    sandbox_database, outcome
):
    output = ChatOutput(
        reply="now",
        inner_thought="等会关心一下她的面试",
        messages=[MessageDraft(key="m1", text="今晚我问你")],
        promises=[PromiseDraft(topic="问面试结果", when_text="今晚", message_key="m1")],
    )
    config = sandbox_database
    rules = config.runtime.promise_dates.model_copy(update={"today_offset_minutes": 2})
    config = config.model_copy(
        update={"runtime": config.runtime.model_copy(update={"promise_dates": rules})}
    )
    async with _scenario(
        config, Response(output.model_dump_json(), "stop"), send_steps=(SendStep(outcome=outcome),)
    ) as first:
        first.inbound("今晚有个面试", 1)
        await first.advance(15)
        receipts = [activity for activity in await first.history() if activity.kind == "message"]
        assert len(receipts) == int(outcome == "uncertain")
        assert await first.select("SELECT status FROM public.promises") == []
        assert await first.select("SELECT status FROM public.outbox") == [
            ("failed" if outcome == "failed" else "unverified",)
        ]
        assert await first.select("SELECT status FROM public.reservations") == [
            ("released" if outcome == "failed" else "reserved",)
        ]
        assert len(first.provider.requests) == 1

    changed_rules = rules.model_copy(update={"today_offset_minutes": 120})
    changed = config.model_copy(
        update={"runtime": config.runtime.model_copy(update={"promise_dates": changed_rules})}
    )
    async with _scenario(changed) as restarted:
        await restarted.advance(0)
        promises = await restarted.select("SELECT status, due_world_time FROM public.promises")
        assert promises == (
            [("pending", receipts[0].delivered_world_time + timedelta(minutes=2))]
            if receipts
            else []
        )
        assert restarted.provider.requests == []
