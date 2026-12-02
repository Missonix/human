import asyncio
from decimal import Decimal

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, SecretStr

from human.config import BudgetConfig
from human.core.clock import RealClock
from human.core.environment import Environment
from human.core.errors import BudgetExceeded
from human.llm.provider import OpenDesignProvider
from human.llm.service import LLM
from human.store.db import connect


class Reply(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"reply": "好"}})
    reply: str


@pytest.mark.asyncio
async def test_second_request_waits_for_first_reservation_to_commit(
    database_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = await database_factory(Environment.REHEARSAL)
    chat_route = db.config.llm.routes["chat"]
    chat_model = db.config.llm.models[chat_route.model]
    single_output_cap = (
        Decimal(chat_route.max_tokens) * chat_model.output_per_mtok / Decimal(1_000_000)
    )
    daily_hard = (single_output_cap * Decimal("1.25")).quantize(Decimal("0.000001"))
    config = db.config.model_copy(
        update={
            "llm": db.config.llm.model_copy(update={"budget": BudgetConfig(daily_hard=daily_hard)})
        }
    )
    transaction_held, allow_commit = asyncio.Event(), asyncio.Event()
    first_sent, allow_reply = asyncio.Event(), asyncio.Event()
    sent = 0

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal sent
        sent += 1
        if sent == 1:
            first_sent.set()
            await allow_reply.wait()
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"reply":"好"}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 25},
            },
        )

    clock = RealClock()
    provider = OpenDesignProvider(
        SecretStr("testing-token"),
        base_url="https://mock.invalid/v1",
        request_timeout_seconds=10,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    llm = await LLM.open(config, clock, provider=provider)
    insert = llm._ledger._insert_request

    async def hold_first_transaction(conn, request) -> None:
        await insert(conn, request)
        if not transaction_held.is_set():
            transaction_held.set()
            await allow_commit.wait()

    monkeypatch.setattr(llm._ledger, "_insert_request", hold_first_transaction)

    async def call():
        return await llm.call(
            route="chat", messages=[{"role": "user", "content": "测试"}], output=Reply
        )

    first = asyncio.create_task(call())
    second = None
    try:
        await asyncio.wait_for(transaction_held.wait(), timeout=2)
        second = asyncio.create_task(call())
        async with connect(config) as observer, asyncio.timeout(1.5):
            while await (
                await observer.execute(
                    """
                    SELECT EXISTS (SELECT 1 FROM pg_stat_activity
                                    WHERE datname = current_database()
                                      AND wait_event_type = 'Lock' AND wait_event = 'advisory')
                    """
                )
            ).fetchone() != (True,):
                await asyncio.sleep(0.01)
            assert sent == 0
            assert not second.done()
            assert await (
                await observer.execute("SELECT count(*) FROM public.llm_calls")
            ).fetchone() == (0,)
        allow_commit.set()
        await asyncio.wait_for(first_sent.wait(), timeout=2)
        with pytest.raises(BudgetExceeded):
            await asyncio.wait_for(second, timeout=2)
        allow_reply.set()
        assert (await asyncio.wait_for(first, timeout=2)).output.reply == "好"
        assert sent == 1
    finally:
        allow_commit.set()
        allow_reply.set()
        tasks = [task for task in (first, second) if task is not None]
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await llm.close()
        await clock.close()
