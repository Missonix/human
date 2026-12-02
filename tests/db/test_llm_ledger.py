import asyncio
from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, SecretStr

from human import startup
from human.config import BudgetConfig, Config
from human.core.clock import Clock, RealClock, SimClock
from human.core.environment import Environment
from human.core.errors import BudgetExceeded, DeadlineExceeded
from human.core.ids import new_id, new_span_id, new_trace_id
from human.llm.provider import FakeProvider, FakeStep, Message, OpenDesignProvider, Response, Usage
from human.llm.service import LLM
from human.store.db import connect
from human.store.llm_ledger import CallOutcome, CallRequest, LLMLedger


class Reply(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"reply": "好"}})
    reply: str


_MESSAGES: list[Message] = [{"role": "user", "content": "测试"}]
_REPLY = Response('{"reply":"好"}', "stop", Usage(100, 20, 25, 10))


async def _open_ledger(config: Config, clock: Clock) -> LLMLedger:
    async with startup.check(config) as conn:
        character_id, _, _, _ = await startup.character_state(conn, config.character)
    return await LLMLedger.open(config, clock, character_id)


def _request(clock: Clock, amount: str = "0.010000", *, route: str = "chat") -> CallRequest:
    return CallRequest(
        call_id=new_id(),
        trace_id=new_trace_id(),
        span_id=new_span_id(),
        route=route,
        provider="opendesign",
        model="deepseek-v4.1-flash",
        reasoning_effort="none",
        world_time=clock.now(),
        attempt=1,
        fallback_of=None,
        reserved_cost=Decimal(amount),
        payload={"messages": _MESSAGES},
    )


@pytest.mark.asyncio
async def test_bookkeeping_survives_business_rollback_and_keeps_full_body(
    sandbox_database: Config,
) -> None:
    clock = RealClock()
    fake = FakeProvider(clock, [_REPLY])
    llm = await LLM.open(sandbox_database, clock, provider=fake)
    async with connect(sandbox_database) as business:
        try:
            async with business.transaction(force_rollback=True):
                await business.execute("UPDATE public.character_state SET mode = 'normal'")
                result = await llm.call(route="chat", messages=_MESSAGES, output=Reply)
        finally:
            await llm.close()
            await clock.close()

        assert result.output.reply == "好"
        assert await (
            await business.execute("SELECT mode FROM public.character_state")
        ).fetchone() == ("paused",)
        row = await (
            await business.execute(
                """
                SELECT status, model, input_tokens, cached_tokens, output_tokens, reasoning_tokens,
                       cost, cost_source, latency_ms, finish_reason, finished_at >= started_at,
                       retain_until - started_at, request, response
                FROM public.llm_calls JOIN public.llm_call_payloads USING (call_id)
                WHERE call_id = %s
                """,
                (result.call_ids[0],),
            )
        ).fetchone()
    chat_model_name = sandbox_database.llm.routes["chat"].model
    chat_model = sandbox_database.llm.models[chat_model_name]
    expected_cost = (
        Decimal(80) * chat_model.input_per_mtok
        + Decimal(20) * chat_model.cached_input_per_mtok
        + Decimal(25) * chat_model.output_per_mtok
    ) / Decimal(1_000_000)
    assert row is not None
    assert row[:8] == ("ok", chat_model_name, 100, 20, 25, 10, expected_cost, "estimate")
    assert row[8] >= 0
    assert row[9:12] == ("stop", True, timedelta(days=30))
    assert row[12] == fake.requests[0].stored_body()
    assert row[13] == _REPLY.stored_body()


@pytest.mark.asyncio
async def test_open_recovers_previous_runner_immediately(sandbox_database: Config) -> None:
    clock = RealClock()
    previous, legacy = _request(clock), _request(clock)
    ledger = await _open_ledger(sandbox_database, clock)
    try:
        await ledger.reserve(previous, admit=lambda _: None)
        await ledger.reserve(legacy, admit=lambda _: None)
    finally:
        await ledger.close()

    async with connect(sandbox_database) as conn:
        started = await (
            await conn.execute(
                "SELECT COUNT(DISTINCT runner_id), bool_and(started_at > now() - interval '30 seconds') "
                "FROM public.llm_calls"
            )
        ).fetchone()
        assert started == (1, True)
        await conn.execute(
            "UPDATE public.llm_calls SET runner_id = NULL WHERE call_id = %s", (legacy.call_id,)
        )
    recovered = await _open_ledger(sandbox_database, clock)
    try:
        state = await recovered.budget_state("chat")
        assert state.daily_spend == state.monthly_spend == state.route_daily_spend == Decimal(".02")
        await recovered.finish(previous.call_id, CallOutcome("ok", 0))
    finally:
        await recovered.close()
        await clock.close()

    async with connect(sandbox_database) as conn:
        assert await (
            await conn.execute(
                """
                SELECT status, error_kind, finished_at IS NOT NULL, runner_id IS NULL
                FROM public.llm_calls ORDER BY call_id
                """
            )
        ).fetchall() == [
            ("abandoned", "process_interrupted", True, False),
            ("abandoned", "process_interrupted", True, True),
        ]


@pytest.mark.asyncio
async def test_recovery_preserves_current_runner_until_its_age_exceeds_deadline(
    sandbox_database: Config,
) -> None:
    clock = RealClock()
    fresh, stale = _request(clock), _request(clock)
    ledger = await _open_ledger(sandbox_database, clock)
    try:
        await ledger.reserve(fresh, admit=lambda _: None)
        await ledger.reserve(stale, admit=lambda _: None)
        async with connect(sandbox_database) as conn:
            await conn.execute(
                "UPDATE public.llm_calls SET started_at = now() - interval '1 day' WHERE call_id = %s",
                (stale.call_id,),
            )
            await ledger._recover_abandoned()
            assert await (
                await conn.execute(
                    "SELECT call_id, status, error_kind FROM public.llm_calls ORDER BY call_id"
                )
            ).fetchall() == [
                (fresh.call_id, "in_flight", None),
                (stale.call_id, "abandoned", "process_interrupted"),
            ]
    finally:
        await ledger.close()
        await clock.close()


@pytest.mark.asyncio
async def test_reservations_are_atomic_and_roll_over_in_beijing(sandbox_database: Config) -> None:
    settings = sandbox_database.llm.model_copy(
        update={"budget": BudgetConfig(daily_hard=Decimal(".02"), monthly_hard=Decimal(".05"))}
    )
    config = sandbox_database.model_copy(update={"llm": settings})
    # 15:59 UTC is 23:59 in Beijing, the last minute of the budget month.
    clock = SimClock(datetime.fromisoformat("2026-11-30T15:59:00+00:00"))
    await clock.advance(timedelta(0))
    ledger_task = clock.spawn(_open_ledger(config, clock), name="open ledger")
    await clock.advance(timedelta(0))
    ledger = ledger_task.result()
    sent = []

    async def send() -> bool:
        request = _request(clock)
        try:
            await ledger.reserve(request, admit=lambda _: None)
        except BudgetExceeded:
            return False
        sent.append(request.call_id)
        await clock.sleep_until(clock.now() + timedelta(seconds=10))
        await ledger.finish(request.call_id, CallOutcome("abandoned", 10_000))
        return True

    try:
        requests = [clock.spawn(send(), name=f"request {index}") for index in range(5)]
        await clock.advance(timedelta(0))
        assert len(sent) == 2
        assert ledger.pool_stats()["pool_available"] >= 1
        during = clock.spawn(ledger.budget_state("chat"), name="budget before midnight")
        await clock.advance(timedelta(seconds=10))
        assert during.result().daily_spend == Decimal(".02")
        assert sum(task.result() for task in requests) == 2
        await clock.advance(timedelta(seconds=110))
        next_day = clock.spawn(ledger.budget_state("chat"), name="budget after midnight")
        await clock.advance(timedelta(0))
        assert next_day.result().daily_spend == next_day.result().monthly_spend == 0

        third = clock.spawn(send(), name="new day request")
        await clock.advance(timedelta(seconds=10))
        assert third.result()
    finally:
        await ledger.close()
        await clock.close()

    async with connect(config) as conn:
        rows = await (
            await conn.execute(
                "SELECT world_time AT TIME ZONE 'Asia/Shanghai', status "
                "FROM public.llm_calls ORDER BY call_id"
            )
        ).fetchall()
        assert rows == [
            (datetime(2026, 11, 30, 23, 59), "abandoned"),
            (datetime(2026, 11, 30, 23, 59), "abandoned"),
            (datetime(2026, 12, 1, 0, 1), "abandoned"),
        ]
        assert await (
            await conn.execute(
                "SELECT event_type, payload->>'scope' FROM public.domain_events "
                "WHERE event_type LIKE 'llm.budget%' ORDER BY seq"
            )
        ).fetchall() == [("llm.budget_hard", "daily"), ("llm.budget_cleared", "daily")]


@pytest.mark.asyncio
async def test_new_budget_period_clears_then_reenters_at_the_first_reservation(
    sandbox_database: Config,
) -> None:
    limit = Decimal(".01")
    routes = sandbox_database.llm.routes.copy()
    routes["chat"] = routes["chat"].model_copy(update={"daily_hard": limit})
    config = sandbox_database.model_copy(
        update={
            "llm": sandbox_database.llm.model_copy(
                update={
                    "budget": BudgetConfig(daily_hard=limit, monthly_hard=limit),
                    "routes": routes,
                }
            )
        }
    )
    clock = SimClock(datetime.fromisoformat("2026-11-30T15:59:00+00:00"))
    await clock.advance(timedelta(0))
    opened = clock.spawn(_open_ledger(config, clock), name="open ledger")
    await clock.advance(timedelta(0))
    ledger = opened.result()

    async def reserve() -> None:
        request = _request(clock)
        await ledger.reserve(request, admit=lambda _: None)
        await ledger.finish(request.call_id, CallOutcome("abandoned", 0))

    try:
        previous = clock.spawn(reserve(), name="request before midnight")
        await clock.advance(timedelta(minutes=2))
        previous.result()
        current = clock.spawn(reserve(), name="request after midnight")
        await clock.advance(timedelta(0))
        current.result()
    finally:
        await ledger.close()
        await clock.close()

    before = datetime(2026, 11, 30, 23, 59)
    after = datetime(2026, 12, 1, 0, 1)
    scopes = ("daily", "monthly", "route:chat")
    async with connect(config) as conn:
        events = await (
            await conn.execute(
                """
                SELECT event_type, payload->>'scope', payload->'hard_limited',
                       world_time AT TIME ZONE 'Asia/Shanghai'
                FROM public.domain_events WHERE event_type LIKE 'llm.budget%' ORDER BY seq
                """
            )
        ).fetchall()
    assert events == [
        *(("llm.budget_hard", scope, True, before) for scope in scopes),
        *(
            change
            for scope in scopes
            for change in (
                ("llm.budget_cleared", scope, False, after),
                ("llm.budget_hard", scope, True, after),
            )
        ),
    ]


@pytest.mark.asyncio
async def test_budget_events_track_observed_crossings_without_repeating_forecasts(
    sandbox_database: Config,
) -> None:
    route = "digest"
    routes = sandbox_database.llm.routes.copy()
    routes[route] = routes[route].model_copy(update={"daily_soft": Decimal(".01")})
    settings = sandbox_database.llm.model_copy(
        update={"routes": routes, "budget": BudgetConfig(daily_hard=Decimal(".05"))}
    )
    config = sandbox_database.model_copy(update={"llm": settings})
    clock = RealClock()
    ledger = await _open_ledger(config, clock)
    try:
        for index in range(2):
            primary = _request(clock, ".02", route=route)
            cheaper = replace(
                primary, model="deepseek-v4.1-flash-eco", reserved_cost=Decimal(".005")
            )
            reservation = await ledger.reserve(primary, soft=cheaper, admit=lambda _: None)
            assert reservation.soft_limited and reservation.request == cheaper
            await ledger.finish(primary.call_id, CallOutcome("ok", 0, cost=Decimal(".001")))
            state = await ledger.budget_state(route)
            assert not state.soft_limited and state.route_daily_spend == Decimal(".001") * (
                index + 1
            )

        primary = _request(clock, ".01", route=route)
        await ledger.reserve(primary, admit=lambda _: None)
        assert (await ledger.budget_state(route)).soft_limited
        await ledger.finish(primary.call_id, CallOutcome("ok", 0, cost=Decimal(".001")))
        assert not (await ledger.budget_state(route)).soft_limited
        for _ in range(2):
            with pytest.raises(BudgetExceeded):
                await ledger.reserve(
                    _request(clock, ".06"), admit=lambda _: pytest.fail("gateway admitted")
                )
            hard = await ledger.budget_state()
            assert not hard.hard_limited and hard.daily_spend == Decimal(".003")
    finally:
        await ledger.close()
        await clock.close()

    async with connect(config) as conn:
        character_id, _, _, _ = await startup.character_state(conn, config.character)
        assert await (
            await conn.execute(
                "SELECT event_type, payload->>'scope', character_id FROM public.domain_events "
                "WHERE event_type LIKE 'llm.budget%' ORDER BY seq"
            )
        ).fetchall() == [
            ("llm.budget_soft", "route:digest", character_id),
            ("llm.budget_cleared", "route:digest", character_id),
            ("llm.budget_hard", "daily", character_id),
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True], ids=["deadline", "external cancellation"])
async def test_realclock_http_interruption_finishes_and_returns_connection(
    database_factory, cancel: bool
) -> None:
    db = await database_factory(Environment.REHEARSAL)
    routes = db.config.llm.routes.copy()
    routes["chat"] = routes["chat"].model_copy(update={"deadline_seconds": 10 if cancel else 0.2})
    settings = db.config.llm.model_copy(
        update={
            "routes": routes,
            "provider": db.config.llm.provider.model_copy(update={"max_concurrency": 1}),
        }
    )
    config = db.config.model_copy(update={"llm": settings})
    entered = asyncio.Event()
    interrupted = asyncio.Event()
    requests = 0

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        if requests == 1:
            entered.set()
            try:
                await asyncio.sleep(20)
            except asyncio.CancelledError:
                interrupted.set()
                raise
        return httpx.Response(200, json=_REPLY.stored_body())

    clock = RealClock()
    provider = OpenDesignProvider(
        SecretStr("mock-token"),
        base_url="https://mock.invalid/v1",
        request_timeout_seconds=10,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    llm = await LLM.open(config, clock, provider=provider)
    try:
        if cancel:
            task = asyncio.create_task(llm.call(route="chat", messages=_MESSAGES, output=Reply))
            await asyncio.wait_for(entered.wait(), timeout=3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(DeadlineExceeded):
                await llm.call(route="chat", messages=_MESSAGES, output=Reply)
            assert entered.is_set()

        assert interrupted.is_set()
        assert llm._ledger.pool_stats()["pool_available"] == 1
        result = await llm.call(route="chat", messages=_MESSAGES, output=Reply)
        assert result.output.reply == "好" and requests == 2

        async with connect(config) as conn:
            assert await (
                await conn.execute(
                    "SELECT status, error_kind, finished_at IS NOT NULL "
                    "FROM public.llm_calls ORDER BY call_id"
                )
            ).fetchall() == [
                ("abandoned", "cancelled", True) if cancel else ("timeout", "deadline", True),
                ("ok", None, True),
            ]
            # The pool connection and the session that owns the runner lock are both idle.
            sessions = await (
                await conn.execute(
                    "SELECT state, xact_start IS NULL FROM pg_stat_activity "
                    "WHERE datname = current_database() AND pid <> pg_backend_pid()"
                )
            ).fetchall()
            assert sessions == [("idle", True), ("idle", True)]
    finally:
        await llm.close()
        await clock.close()


@pytest.mark.asyncio
async def test_real_ledger_pool_keeps_simulated_fanout_at_three(sandbox_database: Config) -> None:
    assert sandbox_database.clock.start is not None
    clock = SimClock(sandbox_database.clock.start)
    provider = FakeProvider(clock, [FakeStep(_REPLY, 10)] * 5)
    await clock.advance(timedelta(0))
    start_task = clock.spawn(LLM.open(sandbox_database, clock, provider=provider), name="open")
    await clock.advance(timedelta(0))
    llm = start_task.result()
    try:
        handles = [
            clock.spawn(
                llm.call(route="chat", messages=_MESSAGES, output=Reply), name=f"call {index}"
            )
            for index in range(5)
        ]
        await clock.advance(timedelta(0))
        assert len(provider.requests) == 3
        assert llm._ledger.pool_stats()["pool_available"] >= 1
        await clock.advance(timedelta(seconds=10))
        assert [handle.done() for handle in handles] == [True, True, True, False, False]
        assert len(provider.requests) == 5
        await clock.advance(timedelta(seconds=10))
        assert all(handle.result().output.reply == "好" for handle in handles)
    finally:
        await llm.close()
        await clock.close()

    async with connect(sandbox_database) as conn:
        rows = await (
            await conn.execute(
                "SELECT world_time, latency_ms, count(*) FROM public.llm_calls "
                "GROUP BY world_time, latency_ms ORDER BY world_time"
            )
        ).fetchall()
    assert rows == [
        (sandbox_database.clock.start, 10_000, 3),
        (sandbox_database.clock.start + timedelta(seconds=10), 10_000, 2),
    ]
