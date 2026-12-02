from datetime import timedelta

import pytest
from test_promises import _QUESTION, _STATE, _THURSDAY, _ask, _promise, _register, _scenario

from human.channels.base import Receipt, SendFailed, SendUncertain
from human.channels.cli_sim import CliSim, SendStep

pytestmark = pytest.mark.asyncio

_PENDING_LOOKUP = """
    SELECT status, due_world_time FROM public.mailbox WHERE kind = 'reconcile'
"""


@pytest.mark.parametrize(
    ("startup_result", "restart_delay"),
    [("missing", 10), ("ambiguous", 10), ("timeout", 10), ("matched", 10), ("timeout", 55)],
)
async def test_early_recovery_preserves_the_scheduled_reconciliation_until_confirmation(
    sandbox_database, monkeypatch, startup_result, restart_delay
):
    steps = (SendStep(), SendStep(), SendStep(outcome="uncertain"))
    async with _scenario(sandbox_database, _promise(), _ask(), send_steps=steps) as first:
        await _register(first)
        await first.clock.advance_to(_THURSDAY + timedelta(seconds=8))
        assert await first.select(_STATE) == [("awaiting", 1, 0, 0)]
        delivered = [row for row in await first.history() if row.kind == "message"]
        [question] = [row for row in delivered if row.content == _QUESTION]
        sent_at = question.delivered_world_time
        lookup_due = sent_at + timedelta(seconds=60)
        startup_at = sent_at + timedelta(seconds=restart_delay)
        assert await first.select(_PENDING_LOOKUP) == [("pending", lookup_due)]
        await first.clock.advance_to(startup_at)
        assert len(first.provider.requests) == 2
        config = first.config

    lookups = []
    original_find = CliSim.find_sent

    async def find_sent(phone, conversation, text, after, client_ref):
        assert text == _QUESTION and client_ref == question.client_ref
        lookups.append(phone._clock.now())
        if len(lookups) == 1:
            if startup_result == "missing":
                return ()
            if startup_result == "timeout":
                await phone._clock.sleep_until(phone._clock.now() + timedelta(seconds=20))
            if startup_result == "ambiguous":
                matches = await original_find(phone, conversation, text, after, client_ref)
                return (*matches, Receipt("ambiguous-receipt", sent_at))
        return await original_find(phone, conversation, text, after, client_ref)

    monkeypatch.setattr(CliSim, "find_sent", find_sent)
    async with _scenario(config) as restarted:
        assert restarted.clock.now() == startup_at
        await restarted.clock.advance_to(lookup_due - timedelta(seconds=1))
        assert lookups == [startup_at]
        matched = startup_result == "matched"
        assert await restarted.select(_STATE) == [("fulfilled" if matched else "awaiting", 1, 0, 0)]
        assert await restarted.select(_PENDING_LOOKUP) == [
            ("done" if matched else "pending", lookup_due)
        ]
        assert [row for row in await restarted.history() if row.kind == "message"] == delivered

        retry_at = lookup_due
        if startup_result == "timeout":
            retry_at = max(
                retry_at, startup_at + timedelta(seconds=config.runtime.send_timeout_seconds)
            )
        await restarted.clock.advance_to(retry_at + timedelta(seconds=1))
        assert lookups == [startup_at] + ([] if matched else [retry_at])
        assert await restarted.select(_PENDING_LOOKUP) == [("done", lookup_due)]
        assert await restarted.select(_STATE) == [("fulfilled", 1, 0, 0)]
        assert await restarted.select(
            "SELECT status FROM public.outbox WHERE fulfills_promise_id IS NOT NULL"
        ) == [("sent",)]
        assert [row for row in await restarted.history() if row.kind == "message"] == delivered
        assert restarted.provider.requests == []


async def test_definitive_failure_after_uncertainty_reschedules_the_promise(
    sandbox_database,
    monkeypatch,
) -> None:
    send = CliSim.send

    async def uncertain_question(phone, conversation, text, client_ref):
        if text == _QUESTION:
            raise SendUncertain()
        return await send(phone, conversation, text, client_ref)

    async def definitive_failure(phone, conversation, text, after, client_ref):
        assert text == _QUESTION
        raise SendFailed()

    monkeypatch.setattr(CliSim, "send", uncertain_question)
    monkeypatch.setattr(CliSim, "find_sent", definitive_failure)
    async with _scenario(sandbox_database, _promise(), _ask()) as life:
        await _register(life)
        await life.clock.advance_to(_THURSDAY + timedelta(seconds=8))
        assert await life.select(_STATE) == [("awaiting", 1, 0, 0)]
        [(status, due)] = await life.select(_PENDING_LOOKUP)
        assert status == "pending"

        await life.clock.advance_to(due)
        assert await life.select(_STATE) == [("pending", 2, 1, 0)]
        assert await life.select(_PENDING_LOOKUP) == [("done", due)]
        assert await life.select(
            "SELECT status FROM public.outbox WHERE fulfills_promise_id IS NOT NULL"
        ) == [("failed",)]
        assert await life.select(
            "SELECT due_world_time FROM public.mailbox WHERE kind='promise_due' AND status='pending'"
        ) == [(due + timedelta(minutes=life.config.runtime.promise_retry_minutes),)]
