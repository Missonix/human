from datetime import timedelta

import pytest
from test_promises import (
    _GREETING,
    _NEXT_DUE,
    _PROMISE,
    _QUESTION,
    _STATE,
    _THURSDAY,
    _ask,
    _promise,
    _receive,
    _register,
    _response,
    _scenario,
)

from human.channels.cli_sim import SendStep
from human.config import Config
from human.llm.provider import FakeStep, RequestRejected

pytestmark = pytest.mark.asyncio


async def test_uninterrupted_proactive_model_failure_schedules_only_one_retry(sandbox_database):
    failure_delay = timedelta(seconds=6)
    failure = FakeStep(RequestRejected(), delay_seconds=failure_delay.total_seconds())
    failed_at = _THURSDAY + failure_delay
    retry_at = failed_at + timedelta(minutes=30)
    async with _scenario(sandbox_database, _promise(), failure, _ask()) as chat:
        await _register(chat)
        await chat.clock.advance_to(failed_at)

        assert await chat.select(_STATE) == [("pending", 2, 1, 0)]
        assert await chat.select(_NEXT_DUE) == [(retry_at,)]
        assert await chat.select("SELECT ref FROM public.mailbox WHERE kind = 'rethink'") == []
        assert await _receive(chat) == [_PROMISE]
        assert len(chat.provider.requests) == 2

        await chat.clock.advance_to(retry_at - timedelta(minutes=1))
        assert await chat.select(_STATE) == [("pending", 2, 1, 0)]
        assert await _receive(chat) == [_PROMISE]
        assert len(chat.provider.requests) == 2

        await chat.clock.advance_to(retry_at + timedelta(minutes=1))
        assert await chat.select(_STATE) == [("fulfilled", 2, 1, 0)]
        assert await _receive(chat) == [_PROMISE, _GREETING, _QUESTION]
        assert len(chat.provider.requests) == 3


async def test_old_alarm_is_ignored_when_newer_promise_round_is_still_pending(sandbox_database):
    # The ordinary reply can ask during the second round's cooldown. Its failed send
    # creates a third round while the second round's alarm is still in the mailbox.
    early_question = _response(_QUESTION, asks={"P1": 0})
    failed = SendStep(outcome="failed")
    async with _scenario(
        sandbox_database,
        _promise(),
        _ask(),
        early_question,
        _ask(),
        send_steps=(SendStep(), SendStep(), failed, failed),
    ) as chat:
        await _register(chat)
        await chat.clock.advance_to(_THURSDAY + timedelta(minutes=1))
        [(old_due,)] = await chat.select(_NEXT_DUE)
        assert await chat.select(_STATE) == [("pending", 2, 1, 0)]

        chat.inbound("在", 2)
        await chat.advance(15)
        assert await chat.select(_STATE) == [("pending", 3, 2, 0)]
        [(older,), (new_due,)] = await chat.select(_NEXT_DUE + " ORDER BY due_world_time")
        assert older == old_due < new_due
        assert await _receive(chat) == [_PROMISE, _GREETING]
        assert len(chat.provider.requests) == 3

        await chat.clock.advance_to(old_due)
        assert await chat.select(_STATE) == [("pending", 3, 2, 0)]
        assert await chat.select(_NEXT_DUE) == [(new_due,)]
        assert (
            await chat.select(
                "SELECT trigger_ref FROM public.thoughts WHERE trigger_kind = 'promise' "
                "AND trigger_ref LIKE %s",
                ("%:2",),
            )
            == []
        )
        assert await _receive(chat) == [_PROMISE, _GREETING]
        assert len(chat.provider.requests) == 3

        await chat.clock.advance_to(new_due + timedelta(minutes=1))
        assert await chat.select(_STATE) == [("fulfilled", 3, 2, 0)]
        assert (await _receive(chat)).count(_QUESTION) == 1
        assert len(chat.provider.requests) == 4


async def test_queued_proactive_thought_rearms_after_an_inbound_changes_its_version(
    sandbox_database: Config,
) -> None:
    config = sandbox_database.model_copy(
        update={
            "llm": sandbox_database.llm.model_copy(
                update={
                    "provider": sandbox_database.llm.provider.model_copy(
                        update={"max_concurrency": 1}
                    )
                }
            )
        }
    )
    blocker = FakeStep(_response("我看到啦"), delay_seconds=12)
    ordinary = _response("这本书挺好看", asks={"P1": None})
    async with _scenario(config, _promise(), blocker, ordinary, _ask()) as chat:
        await _register(chat)
        await chat.clock.advance_to(_THURSDAY - timedelta(seconds=5))
        chat.inbound("先问另一个话题", 1, peer="小李")
        await chat.clock.advance_to(_THURSDAY)
        proactive = (
            "SELECT status FROM public.thoughts WHERE trigger_kind = 'promise' "
            "ORDER BY based_on_version"
        )
        assert await chat.select(proactive) == [("queued",)]
        assert await chat.select(_NEXT_DUE) == []

        chat.inbound("我在看书", 2)
        await chat.advance(30)
        assert await chat.select(proactive) == [("discarded",)]
        assert await chat.select(_STATE) == [("pending", 2, 0, 1)]
        assert await _receive(chat) == [_PROMISE, "这本书挺好看"]
        assert await _receive(chat, "小李") == ["我看到啦"]
        [(retry_due,)] = await chat.select(_NEXT_DUE)

        await chat.clock.advance_to(retry_due + timedelta(minutes=1))
        assert await chat.select(_STATE) == [("fulfilled", 2, 0, 1)]
        assert await _receive(chat) == [_PROMISE, "这本书挺好看", _GREETING, _QUESTION]
