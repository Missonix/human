"""Independent LLM accounting transactions and budget admission."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal
from hashlib import blake2b
from re import compile as compile_pattern
from struct import unpack
from typing import TYPE_CHECKING, Literal, cast
from uuid import UUID

from psycopg import AsyncConnection
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from human.config import Config, LLMConfig, ModelConfig
from human.core.clock import TZ, Clock
from human.core.errors import BudgetExceeded, CircuitOpen, LLMUnavailable, StartupRefused
from human.core.events import EventType
from human.core.ids import new_id
from human.store.db import connect
from human.store.events import append_event

if TYPE_CHECKING:
    from human.llm.provider import Message

_BUDGET_LOCK = 0x48554D414E4C4C4D  # HUMANLLM
_RUNNER_DATABASE_LOCK = 0x48554D414E52554E  # HUMANRUN
_SCALE = Decimal("0.000001")
_MILLION = Decimal(1_000_000)
_ZERO = Decimal(0)
_IMAGE_TOKENS = 1024  # DeepSeek's maximum documented charge per image.
_HAN = compile_pattern(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003347f]")

CostSource = Literal["platform", "estimate"]
CallStatus = Literal["ok", "error", "timeout", "invalid_output", "abandoned"]


def estimate_reservation(
    messages: Sequence[Message], max_tokens: int, model_config: ModelConfig
) -> Decimal:
    chinese_chars = 0
    other_chars = 0
    image_tokens = 0
    for message in messages:
        content = message["content"]
        texts = (
            (content,)
            if isinstance(content, str)
            else (part["text"] for part in content if part["type"] == "text")
        )
        if not isinstance(content, str):
            image_tokens += _IMAGE_TOKENS * sum(part["type"] == "image_url" for part in content)
        for text in texts:
            chinese = len(_HAN.findall(text))
            chinese_chars += chinese
            other_chars += len(text) - chinese
    input_tokens = chinese_chars + (other_chars + 2) // 3 + image_tokens
    cost = (
        input_tokens * model_config.input_per_mtok + max_tokens * model_config.output_per_mtok
    ) / _MILLION
    return cost.quantize(_SCALE, rounding=ROUND_CEILING)


def calculate_cost(
    input_tokens: int,
    cached_tokens: int,
    output_tokens: int,
    platform_cost: Decimal | None,
    model_config: ModelConfig,
) -> tuple[Decimal, CostSource]:
    if platform_cost is not None:
        return platform_cost.quantize(_SCALE, rounding=ROUND_HALF_UP), "platform"
    cached_tokens = min(input_tokens, cached_tokens)
    cost = (
        (input_tokens - cached_tokens) * model_config.input_per_mtok
        + cached_tokens * model_config.cached_input_per_mtok
        + output_tokens * model_config.output_per_mtok
    ) / _MILLION
    return cost.quantize(_SCALE, rounding=ROUND_HALF_UP), "estimate"


@dataclass(frozen=True, slots=True)
class CallMeasurement:
    model: str
    latency_ms: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    reasoning_tokens: int
    finish_reason: str | None
    cost: Decimal
    cost_source: CostSource
    error_kind: str | None = None


@dataclass(frozen=True, slots=True)
class CallRequest:
    call_id: UUID
    trace_id: str
    span_id: str
    route: str
    provider: str
    model: str
    reasoning_effort: str
    world_time: datetime
    attempt: int
    fallback_of: UUID | None
    reserved_cost: Decimal
    payload: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class Reservation:
    request: CallRequest
    soft_limited: bool


@dataclass(frozen=True, slots=True)
class CallOutcome:
    status: CallStatus
    latency_ms: int
    error_kind: str | None = None
    input_tokens: int | None = None
    cached_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    cost: Decimal | None = None
    cost_source: CostSource | None = None
    finish_reason: str | None = None
    payload: Mapping[str, object] | None = None


@dataclass(frozen=True, slots=True)
class LedgerEvent:
    event_type: EventType
    payload: Mapping[str, object]
    trace_id: str | None = None
    span_id: str | None = None


@dataclass(frozen=True, slots=True)
class BudgetState:
    soft_limited: bool
    hard_limited: bool
    daily_spend: Decimal
    monthly_spend: Decimal
    route_daily_spend: Decimal | None


@dataclass(frozen=True, slots=True)
class _BudgetScope:
    name: str
    spent: Decimal
    soft: Decimal | None
    hard: Decimal | None
    start: datetime
    end: datetime

    def soft_limited(self, anticipated: Decimal) -> bool:
        return self.soft is not None and self.spent + anticipated >= self.soft

    def hard_limited(self, anticipated: Decimal) -> bool:
        return self.hard is not None and self.spent + anticipated >= self.hard

    def hard_blocked(self, anticipated: Decimal) -> bool:
        return self.hard is not None and self.spent + anticipated > self.hard

    def contains(self, world_time: datetime) -> bool:
        return self.start <= world_time < self.end

    def limited(self, for_soft: Decimal, for_hard: Decimal) -> tuple[bool, bool]:
        return self.soft_limited(for_soft), self.hard_limited(for_hard)


class LLMLedger:
    """Accounting with runner locks held by a dedicated PostgreSQL session.

    Restart the application whenever its database restarts to reacquire the runner locks.
    """

    def __init__(
        self,
        settings: LLMConfig,
        clock: Clock,
        character_id: UUID,
        pool: AsyncConnectionPool[AsyncConnection[TupleRow]],
    ) -> None:
        self._settings = settings
        self._clock = clock
        self._character_id = character_id
        self._pool = pool
        self._runner_id = new_id()
        self._runner_session = AsyncExitStack()
        self._attached = False

    @classmethod
    async def open(
        cls, config: Config, clock: Clock, character_id: UUID, *, recover: bool = True
    ) -> LLMLedger:
        database = config.database
        pool = AsyncConnectionPool(
            kwargs={
                "host": database.host,
                "port": database.port,
                "dbname": database.name,
                "user": database.user,
                "password": config.require_database_password().get_secret_value(),
                "connect_timeout": 5,
                "options": "-c statement_timeout=2000",
                "autocommit": True,
            },
            min_size=1,
            max_size=config.llm.provider.max_concurrency,
            timeout=3,
            open=False,
        )
        ledger = cls(config.llm, clock, character_id, pool)
        try:
            if recover:
                await ledger._lock_runner(config)
            await pool.open(wait=True, timeout=5)
            if recover:
                await ledger._recover_abandoned()
        except BaseException:
            await ledger.close()
            raise
        return ledger

    async def _lock_runner(self, config: Config) -> None:
        # The database-local key fences recovery across characters. The two-integer
        # character key uses PostgreSQL's separate advisory-lock key space.
        digest = blake2b(self._character_id.bytes, digest_size=8, person=b"human-llm-runner")
        key = unpack("!ii", digest.digest())
        with self._clock.no_park("llm runner lock"):
            conn = await self._runner_session.enter_async_context(connect(config))
            await conn.execute("SET statement_timeout = '2s'")
            acquired = await (
                await conn.execute(
                    """
                    SELECT CASE WHEN pg_catalog.pg_try_advisory_lock(%s::bigint)
                        THEN pg_catalog.pg_try_advisory_lock(%s, %s) ELSE false END
                    """,
                    (_RUNNER_DATABASE_LOCK, *key),
                )
            ).fetchone()
            if acquired != (True,):
                raise StartupRefused("已有一个运行实例在使用这个库，请先停掉它。")

    def attach(self) -> None:
        if self._attached:
            raise RuntimeError("同一个账本只能绑定一个 LLM。")
        self._attached = True

    async def close(self) -> None:
        try:
            await self._pool.close()
        finally:
            await self._runner_session.aclose()

    def pool_stats(self) -> dict[str, int]:
        return self._pool.get_stats()

    @asynccontextmanager
    async def _transaction(
        self, *, budget_lock: bool = False
    ) -> AsyncIterator[AsyncConnection[TupleRow]]:
        with self._clock.no_park("llm ledger"):
            async with self._pool.connection() as conn, conn.transaction():
                if budget_lock:
                    await conn.execute("SELECT pg_advisory_xact_lock(%s)", (_BUDGET_LOCK,))
                yield conn

    async def _recover_abandoned(self) -> None:
        longest_deadline = max(route.deadline_seconds for route in self._settings.routes.values())
        async with self._transaction(budget_lock=True) as conn:
            await conn.execute(
                """
                UPDATE public.llm_calls
                SET status = 'abandoned', error_kind = 'process_interrupted', finished_at = now()
                WHERE status = 'in_flight'
                  AND (runner_id IS DISTINCT FROM %s OR started_at < now() - %s)
                """,
                (self._runner_id, timedelta(seconds=longest_deadline)),
            )

    async def _scopes(
        self, conn: AsyncConnection[TupleRow], world_time: datetime, route: str | None
    ) -> list[_BudgetScope]:
        midnight = world_time.astimezone(TZ).replace(hour=0, minute=0, second=0, microsecond=0)
        next_day = midnight + timedelta(days=1)
        month_start = midnight.replace(day=1)
        next_month = (month_start + timedelta(days=32)).replace(day=1)
        row = await (
            await conn.execute(
                """
                SELECT COALESCE(SUM(amount) FILTER (WHERE today), 0),
                       COALESCE(SUM(amount), 0),
                       COALESCE(SUM(amount) FILTER (WHERE today AND route = %s), 0)
                FROM (
                    SELECT route, world_time >= %s AND world_time < %s AS today,
                           CASE WHEN status IN ('in_flight', 'abandoned') THEN reserved_cost
                                ELSE cost END AS amount
                    FROM public.llm_calls
                    WHERE world_time >= %s AND world_time < %s
                ) AS period
                """,
                (route, midnight, next_day, month_start, next_month),
            )
        ).fetchone()
        assert row is not None
        daily, monthly, route_daily = cast(tuple[Decimal, Decimal, Decimal], row)
        budget = self._settings.budget
        scopes = [
            _BudgetScope("daily", daily, budget.daily_soft, budget.daily_hard, midnight, next_day),
            _BudgetScope(
                "monthly",
                monthly,
                budget.monthly_soft,
                budget.monthly_hard,
                month_start,
                next_month,
            ),
        ]
        if route is not None:
            policy = self._settings.routes[route]
            scopes.append(
                _BudgetScope(
                    f"route:{route}",
                    route_daily,
                    policy.daily_soft,
                    policy.daily_hard,
                    midnight,
                    next_day,
                )
            )
        return scopes

    async def _record_budget_edges(
        self,
        conn: AsyncConnection[TupleRow],
        scopes: Sequence[_BudgetScope],
        *,
        world_time: datetime,
        projected: tuple[Decimal, Decimal] | None = None,
        prior_spend_delta: Decimal = _ZERO,
        trace_id: str | None = None,
        span_id: str | None = None,
    ) -> None:
        if not scopes:
            return
        rows = await (
            await conn.execute(
                """
                SELECT DISTINCT ON (payload->>'scope') payload->>'scope' AS scope,
                       payload->'soft_limited', payload->'hard_limited', world_time
                FROM public.domain_events
                WHERE character_id = %s
                  AND event_type IN ('llm.budget_soft', 'llm.budget_hard', 'llm.budget_cleared')
                  AND payload->>'scope' = ANY(%s)
                ORDER BY scope, seq DESC
                """,
                (self._character_id, [scope.name for scope in scopes]),
            )
        ).fetchall()
        previous = {name: (soft, hard, when) for name, soft, hard, when in rows}
        for scope in scopes:
            old_soft, old_hard, old_time = previous.get(scope.name, (False, False, scope.start))
            events: list[tuple[EventType, bool, bool]] = []
            if not scope.contains(old_time):
                if old_soft or old_hard:
                    events.append((EventType.LLM_BUDGET_CLEARED, False, False))
                old_soft, old_hard = False, False
            if projected is not None:
                soft, hard = scope.limited(*projected)
            else:
                soft, hard = scope.limited(_ZERO, _ZERO)
                # An unaffordable projection can be active even if no reservation was made.
                # Only an observed crossing should clear it during the same period.
                measured_before = scope.limited(prior_spend_delta, prior_spend_delta)
                soft = soft or (scope.soft is not None and old_soft and not measured_before[0])
                hard = hard or (scope.hard is not None and old_hard and not measured_before[1])
            if (old_soft and not soft) or (old_hard and not hard):
                events.append((EventType.LLM_BUDGET_CLEARED, soft, hard))
            if soft and not old_soft:
                events.append((EventType.LLM_BUDGET_SOFT, soft, hard))
            if hard and not old_hard:
                events.append((EventType.LLM_BUDGET_HARD, soft, hard))
            for event, event_soft, event_hard in events:
                await append_event(
                    conn,
                    character_id=self._character_id,
                    event_type=event,
                    world_time=world_time,
                    actor="llm",
                    payload={
                        "scope": scope.name,
                        "spent": str(scope.spent),
                        "soft_limited": event_soft,
                        "hard_limited": event_hard,
                    },
                    trace_id=trace_id,
                    span_id=span_id,
                )

    async def reserve(
        self,
        primary: CallRequest,
        *,
        soft: CallRequest | None = None,
        admit: Callable[[Reservation], None],
    ) -> Reservation:
        refused: BudgetExceeded | CircuitOpen | LLMUnavailable | None = None
        async with self._transaction(budget_lock=True) as conn:
            scopes = await self._scopes(conn, primary.world_time, primary.route)
            soft_limited = any(scope.soft_limited(primary.reserved_cost) for scope in scopes)
            chosen = soft if soft_limited and soft is not None else primary
            reservation = Reservation(chosen, soft_limited)
            await self._record_budget_edges(
                conn,
                scopes,
                world_time=primary.world_time,
                projected=(primary.reserved_cost, chosen.reserved_cost),
                trace_id=primary.trace_id,
                span_id=primary.span_id,
            )
            if any(scope.hard_blocked(chosen.reserved_cost) for scope in scopes):
                refused = BudgetExceeded()
            else:
                try:
                    admit(reservation)
                except (CircuitOpen, LLMUnavailable) as error:
                    refused = error
                else:
                    await self._insert_request(conn, chosen)
        if refused is not None:
            raise refused
        return reservation

    async def _insert_request(self, conn: AsyncConnection[TupleRow], request: CallRequest) -> None:
        await conn.execute(
            """
            INSERT INTO public.llm_calls (
                call_id, character_id, trace_id, span_id, route, provider, model, reasoning_effort,
                status, reserved_cost, currency, world_time, attempt, fallback_of, runner_id
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'in_flight', %s, 'CNY', %s, %s, %s, %s)
            """,
            (
                request.call_id,
                self._character_id,
                request.trace_id,
                request.span_id,
                request.route,
                request.provider,
                request.model,
                request.reasoning_effort,
                request.reserved_cost,
                request.world_time,
                request.attempt,
                request.fallback_of,
                self._runner_id,
            ),
        )
        await conn.execute(
            """
            INSERT INTO public.llm_call_payloads (call_id, character_id, request, retain_until)
            VALUES (%s, %s, %s, now() + %s)
            """,
            (
                request.call_id,
                self._character_id,
                Jsonb(dict(request.payload)),
                timedelta(days=self._settings.payloads.retain_days),
            ),
        )

    async def finish(
        self, call_id: UUID, outcome: CallOutcome, *, event: LedgerEvent | None = None
    ) -> None:
        async with self._transaction(budget_lock=True) as conn:
            updated = await conn.execute(
                """
                UPDATE public.llm_calls
                SET status = %s, latency_ms = %s, error_kind = %s,
                    input_tokens = %s, cached_tokens = %s, output_tokens = %s, reasoning_tokens = %s,
                    cost = %s, cost_source = %s, finish_reason = %s, finished_at = now()
                WHERE call_id = %s AND character_id = %s AND status = 'in_flight'
                RETURNING route, world_time, reserved_cost, trace_id, span_id
                """,
                (
                    outcome.status,
                    outcome.latency_ms,
                    outcome.error_kind,
                    outcome.input_tokens,
                    outcome.cached_tokens,
                    outcome.output_tokens,
                    outcome.reasoning_tokens,
                    outcome.cost,
                    outcome.cost_source,
                    outcome.finish_reason,
                    call_id,
                    self._character_id,
                ),
            )
            row = await updated.fetchone()
            if row is None:
                return
            if outcome.payload is not None:
                await conn.execute(
                    "UPDATE public.llm_call_payloads SET response = %s WHERE call_id = %s",
                    (Jsonb(dict(outcome.payload)), call_id),
                )
            if event is not None:
                await append_event(
                    conn,
                    character_id=self._character_id,
                    event_type=event.event_type,
                    world_time=self._clock.now(),
                    actor="llm",
                    payload=event.payload,
                    trace_id=event.trace_id,
                    span_id=event.span_id,
                )
            route, world_time, reserved_cost, trace_id, span_id = row
            policy = self._settings.routes.get(route)
            budget = self._settings.budget
            limits: tuple[Decimal | None, ...] = (
                budget.daily_soft,
                budget.daily_hard,
                budget.monthly_soft,
                budget.monthly_hard,
            )
            if policy is not None:
                limits += (policy.daily_soft, policy.daily_hard)
            delta = (reserved_cost or _ZERO) - (outcome.cost or _ZERO)
            if (
                outcome.status != "abandoned"
                and delta
                and any(limit is not None for limit in limits)
            ):
                now = self._clock.now()
                current = await self._scopes(conn, now, route if policy is not None else None)
                await self._record_budget_edges(
                    conn,
                    [scope for scope in current if scope.contains(world_time)],
                    world_time=now,
                    prior_spend_delta=delta,
                    trace_id=trace_id,
                    span_id=span_id,
                )

    async def budget_state(self, route: str | None = None) -> BudgetState:
        now = self._clock.now()
        async with self._transaction(budget_lock=True) as conn:
            scopes = await self._scopes(conn, now, route)
            await self._record_budget_edges(conn, scopes, world_time=now)
        return BudgetState(
            soft_limited=any(scope.soft_limited(_ZERO) for scope in scopes),
            hard_limited=any(scope.hard_limited(_ZERO) for scope in scopes),
            daily_spend=scopes[0].spent,
            monthly_spend=scopes[1].spent,
            route_daily_spend=scopes[2].spent if route is not None else None,
        )

    async def purge(self) -> int:
        async with self._transaction() as conn:
            cursor = await conn.execute(
                "DELETE FROM public.llm_call_payloads WHERE retain_until <= now()"
            )
            return cursor.rowcount

    async def read_measurements(self, traces: Sequence[str]) -> dict[str, CallMeasurement]:
        """Read the outcome of each diagnostic probe by its unique trace."""
        async with self._transaction() as conn:
            rows = await (
                await conn.execute(
                    """
                    SELECT trace_id, model, COALESCE(latency_ms, 0), input_tokens,
                           COALESCE(cached_tokens, 0), output_tokens,
                           COALESCE(reasoning_tokens, 0), finish_reason, cost, cost_source, error_kind
                    FROM public.llm_calls
                    WHERE character_id = %s AND trace_id = ANY(%s) AND finished_at IS NOT NULL
                    """,
                    (self._character_id, list(traces)),
                )
            ).fetchall()
        result: dict[str, CallMeasurement] = {}
        for row in rows:
            (
                trace,
                model,
                latency,
                inputs,
                cached,
                outputs,
                reasoning,
                reason,
                cost,
                source,
                error,
            ) = cast(
                tuple[
                    str,
                    str,
                    int,
                    int | None,
                    int,
                    int | None,
                    int,
                    str | None,
                    Decimal | None,
                    CostSource | None,
                    str | None,
                ],
                row,
            )
            if (
                cost is None
                or source is None
                or (source == "platform" and inputs is not None and outputs is not None)
            ):
                cost, source = calculate_cost(
                    inputs or 0, cached, outputs or 0, None, self._settings.models[model]
                )
            result[trace] = CallMeasurement(
                model,
                latency,
                inputs or 0,
                cached,
                outputs or 0,
                reasoning,
                reason,
                cost,
                source,
                error,
            )
        return result
