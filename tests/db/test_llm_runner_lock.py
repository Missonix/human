from decimal import Decimal

import pytest
from psycopg.errors import QueryCanceled

from human.config import Config
from human.core.clock import RealClock
from human.core.errors import StartupRefused
from human.core.ids import new_id, new_span_id, new_trace_id
from human.llm.service import open_ledger
from human.store.db import connect
from human.store.llm_ledger import CallOutcome, CallRequest, LLMLedger


@pytest.mark.asyncio
@pytest.mark.parametrize("different_character", [False, True])
async def test_second_runner_is_rejected_before_recovery(
    sandbox_database: Config, different_character: bool
) -> None:
    clock = RealClock()
    successor_config = sandbox_database
    if different_character:
        other_id = new_id()
        slug = "another-character"
        async with connect(sandbox_database) as conn, conn.transaction():
            await conn.execute(
                "INSERT INTO public.characters (id, slug, display_name) VALUES (%s, %s, %s)",
                (other_id, slug, "第二个测试角色"),
            )
            await conn.execute(
                "INSERT INTO public.character_state (character_id, life_progress_at) VALUES (%s, %s)",
                (other_id, clock.now()),
            )
        successor_config = sandbox_database.model_copy(update={"character": slug})
    request = CallRequest(
        call_id=new_id(),
        trace_id=new_trace_id(),
        span_id=new_span_id(),
        route="chat",
        provider="opendesign",
        model="deepseek-v4.1-flash",
        reasoning_effort="none",
        world_time=clock.now(),
        attempt=1,
        fallback_of=None,
        reserved_cost=Decimal("0.010000"),
        payload={"messages": []},
    )
    try:
        ledger = await open_ledger(sandbox_database, clock)
        try:
            await ledger.reserve(request, admit=lambda _: None)
            with pytest.raises(StartupRefused, match="已有一个运行实例在使用这个库，请先停掉它"):
                await open_ledger(successor_config, clock)

            maintenance = await open_ledger(sandbox_database, clock, recover=False)
            try:
                assert await maintenance.purge() == 0
            finally:
                await maintenance.close()

            async with connect(sandbox_database) as conn:
                call = await (
                    await conn.execute(
                        "SELECT status, finished_at, error_kind FROM public.llm_calls WHERE call_id = %s",
                        (request.call_id,),
                    )
                ).fetchone()
                assert call == ("in_flight", None, None)

            await ledger.finish(
                request.call_id,
                CallOutcome("ok", 1, cost=Decimal("0.002000"), payload={"ok": True}),
            )
        finally:
            await ledger.close()

        successor = await open_ledger(successor_config, clock)
        try:
            async with connect(sandbox_database) as conn:
                call = await (
                    await conn.execute(
                        "SELECT status, cost, response FROM public.llm_calls "
                        "JOIN public.llm_call_payloads USING (call_id) WHERE call_id = %s",
                        (request.call_id,),
                    )
                ).fetchone()
                assert call == ("ok", Decimal("0.002000"), {"ok": True})
        finally:
            await successor.close()
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_runner_releases_lock_when_recovery_fails(
    sandbox_database: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail_recovery(ledger: LLMLedger) -> None:
        raise QueryCanceled("测试启动恢复失败")

    clock = RealClock()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(LLMLedger, "_recover_abandoned", fail_recovery)
            with pytest.raises(QueryCanceled):
                await open_ledger(sandbox_database, clock)

        ledger = await open_ledger(sandbox_database, clock)
        await ledger.close()
    finally:
        await clock.close()
