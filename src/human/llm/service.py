"""Route structured requests through the shared gateway and independent ledger."""

from __future__ import annotations

from asyncio import CancelledError
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from decimal import Decimal
from email.utils import parsedate_to_datetime
from json import dumps
from logging import getLogger
from math import isfinite
from typing import Literal
from uuid import UUID

from psycopg import Error as DatabaseError
from pydantic import BaseModel, ValidationError
from pydantic_core import from_json

from human import startup
from human.config import Config, LLMConfig
from human.core.clock import Clock, SimClock, TaskCancelled, TaskHandle
from human.core.environment import ClockMode
from human.core.errors import (
    BudgetExceeded,
    CassetteMiss,
    CircuitOpen,
    ConfigError,
    DeadlineExceeded,
    LLMAuthError,
    LLMUnavailable,
)
from human.core.ids import new_id, new_span_id, new_trace_id
from human.core.rng import Rng
from human.llm.circuit import Circuit, CircuitEvent, CircuitTicket
from human.llm.provider import (
    FakeProvider,
    FakeResponseMissing,
    GatewayError,
    Message,
    OpenDesignProvider,
    Provider,
    RecordingProvider,
    Request,
    RequestRejected,
    Response,
    provider_error_body,
)
from human.store.llm_ledger import (
    BudgetState,
    CallMeasurement,
    CallOutcome,
    CallRequest,
    CallStatus,
    CostSource,
    LedgerEvent,
    LLMLedger,
    Reservation,
    calculate_cost,
    estimate_reservation,
)

_logger = getLogger(__name__)


@dataclass(frozen=True)
class LLMResult[Output: BaseModel]:
    output: Output
    model: str
    call_ids: tuple[UUID, ...]
    soft_limited: bool


@dataclass
class _Attempt:
    call_id: UUID
    span_id: str
    ticket: CircuitTicket | None = None
    started: datetime | None = None
    request: Request | None = None
    reserved_cost: Decimal | None = None
    response: Response | None = None
    error_payload: Mapping[str, object] | None = None
    awaiting_response: bool = False
    circuit_event: CircuitEvent | None = None


@dataclass
class _Call:
    route: str
    trace_id: str
    on_dispatched: Callable[[], None] | None = None
    call_ids: list[UUID] = field(default_factory=list)
    soft_limited: bool = False
    active: _Attempt | None = None
    last_request: Request | None = None
    models_used: set[tuple[str, str]] = field(default_factory=set)


async def open_ledger(config: Config, clock: Clock, *, recover: bool = True) -> LLMLedger:
    with clock.no_park("llm ledger"):
        async with startup.check(config) as conn:
            character_id, _, _, _ = await startup.character_state(conn, config.character)
    return await LLMLedger.open(config, clock, character_id, recover=recover)


class LLM:
    """Share one LLM across all routes in a runtime.

    Cancel and drain active calls before closing the LLM and its clock so in-flight
    settlements can finish while the clock still accepts participants.
    """

    def __init__(
        self, config: LLMConfig, clock: Clock, rng: Rng, provider: Provider, ledger: LLMLedger
    ) -> None:
        ledger.attach()
        self._config = config
        self._clock = clock
        self._provider = provider
        self._ledger = ledger
        self._slots = clock.semaphore(config.provider.max_concurrency)
        self._slot_waiters: set[TaskHandle[None]] = set()
        self._circuit = Circuit(config.circuit)
        self._backoff = rng.stream("llm.backoff")
        self._admission_stopped = False

    @classmethod
    async def open(
        cls,
        config: Config,
        clock: Clock,
        *,
        rng: Rng | None = None,
        provider: Provider | None = None,
    ) -> LLM:
        if provider is None and (isinstance(clock, SimClock) or config.clock.mode == ClockMode.SIM):
            raise ConfigError("模拟时钟必须显式传入 LLM Provider。")
        ledger = await open_ledger(config, clock)
        try:
            if provider is None:
                settings = config.llm.provider
                provider = OpenDesignProvider(
                    config.require_opendesign_api_key(),
                    base_url=settings.base_url,
                    request_timeout_seconds=settings.request_timeout_seconds,
                )
            return cls(
                config.llm,
                clock,
                rng if rng is not None else Rng(config.random.seed),
                provider,
                ledger,
            )
        except BaseException:
            await ledger.close()
            raise

    async def close(self) -> None:
        try:
            await self._provider.close()
        finally:
            await self._ledger.close()

    async def budget_state(self, route: str | None = None) -> BudgetState:
        return await self._ledger.budget_state(route)

    async def read_measurements(self, traces: Sequence[str]) -> dict[str, CallMeasurement]:
        return await self._ledger.read_measurements(traces)

    def has_fake_script(self, route: str, purpose: str) -> bool:
        """Identify world calls enabled by deterministic fake fixtures."""
        return not isinstance(self._provider, FakeProvider) or self._provider.has_script(
            route, purpose
        )

    async def call[Output: BaseModel](
        self,
        *,
        route: str,
        messages: Sequence[Message],
        output: type[Output],
        trace_id: str | None = None,
        purpose: str | None = None,
        single_attempt: bool = False,
    ) -> LLMResult[Output]:
        return await self._call(
            route,
            messages,
            output,
            trace_id=trace_id,
            purpose=purpose,
            single_attempt=single_attempt,
        )

    async def probe[Output: BaseModel](
        self,
        *,
        route: str,
        messages: Sequence[Message],
        output: type[Output],
        model: str | None = None,
        trace_id: str | None = None,
        on_dispatched: Callable[[], None] | None = None,
    ) -> LLMResult[Output]:
        """Run one billed attempt and notify diagnostics when it reaches the provider."""
        return await self._call(
            route,
            messages,
            output,
            trace_id=trace_id,
            model=model,
            single_attempt=True,
            on_dispatched=on_dispatched,
        )

    async def _call[Output: BaseModel](
        self,
        route: str,
        messages: Sequence[Message],
        output: type[Output],
        *,
        trace_id: str | None = None,
        purpose: str | None = None,
        model: str | None = None,
        single_attempt: bool = False,
        on_dispatched: Callable[[], None] | None = None,
    ) -> LLMResult[Output]:
        self._ensure_admission()
        started = self._clock.now()
        settings = self._config.routes.get(route)
        if settings is None:
            raise ConfigError("未知的 LLM 路由。请检查 llm.toml。")
        if model is not None and model not in self._config.models:
            raise ConfigError("未知的 LLM 模型。请检查 llm.toml。")
        call = _Call(
            route, trace_id if trace_id is not None else new_trace_id(), on_dispatched=on_dispatched
        )
        status: Literal["error", "timeout", "abandoned"] = "error"
        error_kind = "interrupted"
        cancellation: CancelledError | None = None
        try:
            deadline = started + timedelta(seconds=settings.deadline_seconds)
            guided = _guided_messages(messages, output)
            model_name = model if model is not None else settings.model
            fallback = settings.fallback
            effort = settings.requested_reasoning_effort(model)
            primary = self._request(route, model_name, effort, guided, purpose)
            soft = None
            if route != "chat" and settings.soft_limit_model is not None:
                soft_effort = settings.requested_reasoning_effort(settings.soft_limit_model)
                soft = self._request(route, settings.soft_limit_model, soft_effort, guided, purpose)
            result = await self._try_model(call, primary, output, soft, single_attempt, deadline)
            if (
                result is None
                and not single_attempt
                and fallback is not None
                and not self._admission_stopped
            ):
                backup = self._request(
                    route, fallback.model, fallback.reasoning_effort, guided, purpose
                )
                if (backup.model, backup.reasoning_effort) not in call.models_used:
                    result = await self._try_model(call, backup, output, soft, False, deadline)
            if result is None:
                raise LLMUnavailable()
            value, actual_model = result
            return LLMResult(value, actual_model, tuple(call.call_ids), call.soft_limited)
        except TimeoutError:
            status, error_kind = "timeout", "deadline"
            if call.active is not None and call.active.awaiting_response:
                active = call.active
                assert active.ticket is not None
                active.circuit_event = self._circuit.settle(
                    active.ticket, "gateway", self._clock.now()
                )
            raise DeadlineExceeded() from None
        except CancelledError as error:
            cancellation = error
            status, error_kind = "abandoned", "cancelled"
            raise
        finally:
            if call.active is not None:
                try:
                    await self._finish(call, status, error_kind)
                except CancelledError:
                    if cancellation is None:
                        raise

    def _request(
        self,
        route: str,
        model: str,
        effort: str,
        messages: Sequence[Message],
        purpose: str | None,
    ) -> Request:
        spec = self._config.models[model]
        settings = self._config.routes[route]
        return Request(
            model,
            messages,
            spec.effective_reasoning_effort(effort),
            min(settings.max_tokens, spec.max_output_tokens),
            settings.temperature.get(spec.vendor),
            route=route,
            purpose=purpose,
        )

    async def _try_model[Output: BaseModel](
        self,
        call: _Call,
        request: Request,
        output: type[Output],
        soft: Request | None,
        single_attempt: bool,
        deadline: datetime,
    ) -> tuple[Output, str] | None:
        gateway_retries = 0
        repaired = False
        expanded = False
        while True:
            alternate = None
            if soft is not None and soft.model != request.model:
                alternate = replace(
                    soft,
                    messages=request.messages,
                    max_tokens=min(
                        request.max_tokens, self._config.models[soft.model].max_output_tokens
                    ),
                )
            try:
                request, response = await self._send(call, request, alternate, deadline)
            except GatewayError as error:
                active_request = call.last_request
                if active_request is not None:
                    request = active_request
                if (
                    single_attempt
                    or self._admission_stopped
                    or gateway_retries >= self._config.retry.max_gateway_retries
                ):
                    return None
                await self._wait_to_retry(error, gateway_retries, deadline)
                gateway_retries += 1
                continue
            except RequestRejected:
                return None
            truncated = response.finish_reason == "length"
            if not truncated:
                value, detail, incomplete = _parse_output(response.content, output)
                if value is not None:
                    await self._finish(call, "ok")
                    return value, request.model
                truncated = (
                    response.finish_reason is None
                    and incomplete
                    and response.usage.output_tokens >= request.max_tokens
                )
            else:
                detail = ""
            if truncated:
                await self._finish(call, "invalid_output", "truncated")
                ceiling = self._config.models[request.model].max_output_tokens
                max_tokens = min(2 * request.max_tokens, ceiling)
                if (
                    single_attempt
                    or self._admission_stopped
                    or expanded
                    or max_tokens == request.max_tokens
                ):
                    return None
                expanded = True
                request = replace(request, max_tokens=max_tokens)
                continue
            await self._finish(call, "invalid_output", "invalid_output")
            if single_attempt or self._admission_stopped or repaired:
                return None
            repaired = True
            repair: list[Message] = [
                {"role": "assistant", "content": response.content or ""},
                {
                    "role": "user",
                    "content": f"上条回复校验失败（{detail}）。请修正并只返回一个 json 对象。",
                },
            ]
            request = replace(request, messages=[*request.messages, *repair])

    async def _send(
        self, call: _Call, request: Request, soft: Request | None, deadline: datetime
    ) -> tuple[Request, Response]:
        self._ensure_admission()
        try:
            # Keep the call deadline on dispatch and gateway waits. An outcome already
            # received from the gateway must survive independent settlement retries.
            async with self._clock.timeout_at(deadline):
                return await self._transmit(call, request, soft)
        except (
            GatewayError,
            LLMAuthError,
            RequestRejected,
            CassetteMiss,
            FakeResponseMissing,
        ) as error:
            active = call.active
            assert active is not None and active.ticket is not None
            active.awaiting_response = False
            active.error_payload = provider_error_body(error)
            status: CallStatus = "error"
            circuit_outcome: Literal["gateway", "auth", "response"] | None
            if isinstance(error, GatewayError):
                circuit_outcome, kind = "gateway", "gateway"
                if error.timeout:
                    status = "timeout"
            elif isinstance(error, LLMAuthError):
                circuit_outcome, kind = "auth", "auth"
            elif isinstance(error, RequestRejected):
                circuit_outcome, kind = "response", "request_rejected"
            elif isinstance(error, FakeResponseMissing):
                circuit_outcome, kind = None, "fake_response_missing"
            else:
                circuit_outcome, kind = None, "cassette_miss"
            if circuit_outcome is not None:
                active.circuit_event = self._circuit.settle(
                    active.ticket, circuit_outcome, self._clock.now()
                )
            await self._finish(call, status, kind)
            raise

    async def _transmit(
        self, call: _Call, request: Request, soft: Request | None
    ) -> tuple[Request, Response]:
        try:
            # Select one trial before it can queue or await the budget transaction.
            prepared = self._circuit.prepare(self._clock.now())
        except CircuitOpen:
            prepared = None

        active = _Attempt(new_id(), new_span_id(), ticket=prepared)
        if prepared is not None:
            try:
                await self._acquire_slot(active.call_id)
            except BaseException:
                self._circuit.release(prepared)
                raise
            call.active = active
        now = self._clock.now()

        def admit(reservation: Reservation) -> None:
            self._ensure_admission()
            if prepared is None:
                # Keep budget refusal ahead of circuit refusal without queuing for a slot.
                raise CircuitOpen()
            active.ticket = self._circuit.admit(prepared, self._clock.now())
            chosen = reservation.request
            if (
                chosen.model != request.model
                and (chosen.model, chosen.reasoning_effort) in call.models_used
            ):
                raise LLMUnavailable()

        def row(candidate: Request) -> CallRequest:
            return CallRequest(
                call_id=active.call_id,
                span_id=active.span_id,
                trace_id=call.trace_id,
                route=call.route,
                provider="opendesign",
                model=candidate.model,
                reasoning_effort=candidate.reasoning_effort,
                world_time=now,
                attempt=len(call.call_ids) + 1,
                fallback_of=call.call_ids[0] if call.call_ids else None,
                reserved_cost=estimate_reservation(
                    candidate.messages, candidate.max_tokens, self._config.models[candidate.model]
                ),
                payload=self._provider.stored_request(candidate),
            )

        try:
            reservation = await self._ledger.reserve(
                row(request), soft=row(soft) if soft else None, admit=admit
            )
        except (BudgetExceeded, CircuitOpen, LLMUnavailable):
            if call.active is not None:
                self._release(call)
            raise
        self._ensure_admission()
        if soft is not None and reservation.request.model == soft.model:
            request = soft
        call.call_ids.append(active.call_id)
        call.soft_limited |= reservation.soft_limited
        active.request = call.last_request = request
        active.reserved_cost = reservation.request.reserved_cost
        call.models_used.add((request.model, request.reasoning_effort))
        active.started = self._clock.now()
        assert active.ticket is not None
        active.awaiting_response = True
        if call.on_dispatched is not None:
            call.on_dispatched()
        active.response = await self._provider.complete(request)
        active.awaiting_response = False
        active.circuit_event = self._circuit.settle(active.ticket, "response", self._clock.now())
        return request, active.response

    async def _finish(
        self,
        call: _Call,
        status: CallStatus,
        error_kind: str | None = None,
    ) -> None:
        active = call.active
        assert active is not None
        cancellation: CancelledError | None = None
        settled = False
        try:
            settlement = self._clock.spawn(
                self._settle(call, active, status, error_kind),
                name=f"llm-settle-{active.call_id}",
            )
            while True:
                try:
                    settled = await settlement.join()
                    break
                except CancelledError as error:
                    if cancellation is None:
                        cancellation = error
        finally:
            self._release(call, return_slot=settled)
        if cancellation is not None:
            raise cancellation

    async def _settle(
        self,
        call: _Call,
        active: _Attempt,
        status: CallStatus,
        error_kind: str | None,
    ) -> bool:
        elapsed = (
            0
            if active.started is None
            else max(0, int((self._clock.now() - active.started).total_seconds() * 1000))
        )
        response = active.response
        if response is None:
            outcome = CallOutcome(
                status=status,
                latency_ms=elapsed,
                error_kind=error_kind,
                payload=active.error_payload,
            )
        else:
            assert active.request is not None and active.reserved_cost is not None
            usage = response.usage
            source: CostSource
            if usage.platform_cost is not None or usage.has_token_counts:
                cost, source = calculate_cost(
                    usage.input_tokens,
                    usage.cached_input_tokens,
                    usage.output_tokens,
                    usage.platform_cost,
                    self._config.models[active.request.model],
                )
            else:
                cost, source = active.reserved_cost, "estimate"
            payload = response.stored_body(active.request)
            if not usage.has_token_counts:
                payload = {**payload, "usage_missing": True}
            outcome = CallOutcome(
                status=status,
                latency_ms=elapsed,
                error_kind=error_kind,
                cost=cost,
                cost_source=source,
                input_tokens=usage.input_tokens if usage.has_token_counts else None,
                cached_tokens=usage.cached_input_tokens if usage.has_token_counts else None,
                output_tokens=usage.output_tokens if usage.has_token_counts else None,
                reasoning_tokens=usage.reasoning_tokens if usage.has_token_counts else None,
                finish_reason=response.finish_reason,
                payload=payload,
            )
        event = active.circuit_event
        ledger_event = None
        if event is not None:
            ledger_event = LedgerEvent(
                event.type,
                payload={
                    "reason": event.reason,
                    "consecutive_failures": event.consecutive_failures,
                },
                trace_id=call.trace_id,
                span_id=active.span_id,
            )
        for attempt in range(3):
            try:
                await self._ledger.finish(active.call_id, outcome, event=ledger_event)
                break
            except DatabaseError as error:
                if attempt == 2:
                    self._admission_stopped = True
                    for waiter in self._slot_waiters:
                        waiter.cancel()
                    _logger.error(
                        "模型调用结账失败，已停止准入。call_id=%s status=%s error_kind=%s cost=%s database_error=%s",
                        active.call_id,
                        outcome.status,
                        outcome.error_kind,
                        outcome.cost,
                        type(error).__name__,
                    )
                    return False
                await self._clock.sleep_until(self._clock.now() + timedelta(seconds=1))
        if response is not None and isinstance(self._provider, RecordingProvider):
            assert active.request is not None
            try:
                self._provider.record(active.request, response)
            except Exception:
                _logger.warning("模型回复录制失败，账本已结算。")
        return True

    async def _acquire_slot(self, call_id: UUID) -> None:
        waiter = self._clock.spawn(self._slots.acquire(), name=f"llm-slot-{call_id}")
        self._slot_waiters.add(waiter)
        try:
            await waiter.join()
        except TaskCancelled:
            self._ensure_admission()
            raise
        except CancelledError:
            if not waiter.cancel():
                try:
                    waiter.result()
                except TaskCancelled:
                    pass
                else:
                    self._slots.release()
            raise
        finally:
            self._slot_waiters.remove(waiter)
        if self._admission_stopped:
            self._slots.release()
            self._ensure_admission()

    def _release(self, call: _Call, *, return_slot: bool = True) -> None:
        active = call.active
        assert active is not None
        if active.ticket is not None:
            self._circuit.release(active.ticket)
        call.active = None
        if return_slot:
            self._slots.release()

    def _ensure_admission(self) -> None:
        if self._admission_stopped:
            raise LLMUnavailable("模型调用已暂停，请检查数据库记账状态。")

    async def _wait_to_retry(self, error: GatewayError, retries: int, deadline: datetime) -> None:
        now = self._clock.now()
        delay = _retry_after(error.retry_after, now)
        if delay is None:
            policy = self._config.retry
            cap = min(policy.backoff_max_seconds, policy.backoff_base_seconds * 2**retries)
            delay = self._backoff.uniform(cap / 2, cap)
        remaining = max(0, (deadline - now).total_seconds())
        async with self._clock.timeout_at(deadline):
            await self._clock.sleep_until(now + timedelta(seconds=min(delay, remaining)))


def _guided_messages(messages: Sequence[Message], output: type[BaseModel]) -> list[Message]:
    extra = output.model_config.get("json_schema_extra")
    example = extra.get("example") if isinstance(extra, dict) else None
    if not isinstance(example, dict):
        raise ValueError("LLM 输出模型必须在 json_schema_extra['example'] 中定义 JSON 对象样例。")
    instruction = "请只输出一个 json 对象。样例：" + dumps(
        example, ensure_ascii=False, allow_nan=False
    )
    guided = list(messages)
    for index in range(len(guided) - 1, -1, -1):
        if guided[index]["role"] == "system":
            content = guided[index]["content"]
            guided[index] = {
                "role": "system",
                "content": (
                    f"{content}\n\n{instruction}"
                    if isinstance(content, str)
                    else [*content, {"type": "text", "text": instruction}]
                ),
            }
            break
    else:
        guided.insert(0, {"role": "system", "content": instruction})
    return guided


def _parse_output[Output: BaseModel](
    content: str | None, output: type[Output]
) -> tuple[Output | None, str, bool]:
    if not content or not content.strip():
        return None, "模型返回空内容", False
    try:
        data = from_json(content, allow_inf_nan=False)
    except ValueError as error:
        detail = str(error)
        return None, f"JSON 格式有误（{detail}）", detail.startswith("EOF while parsing ")
    if not isinstance(data, dict):
        return None, "应返回 JSON 对象", False
    try:
        return output.model_validate(data), "", False
    except ValidationError as error:
        detail = "; ".join(
            f"{'.'.join(map(str, item['loc']))} ({item['type']})"
            for item in error.errors(include_input=False, include_context=False, include_url=False)
        )
        return None, detail, False


def _retry_after(value: str | None, now: datetime) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                return None
            seconds = (retry_at - now).total_seconds()
        except (ValueError, OverflowError):
            return None
    return max(0, seconds) if isfinite(seconds) else None
