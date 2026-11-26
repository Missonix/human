"""Shared prompts and per-request measurements for humanctl llm."""

from asyncio import CancelledError
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import ceil

from psycopg import Error as DatabaseError
from pydantic import BaseModel, ConfigDict

from human.config import Config
from human.core.clock import RealClock, TaskHandle
from human.core.errors import LLMFailure
from human.core.ids import new_trace_id
from human.llm.provider import Message
from human.llm.service import LLM
from human.store.llm_ledger import CallMeasurement


class ProbeOutput(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"reply": "你好"}})
    reply: str


@dataclass(frozen=True)
class BenchResult:
    samples: list[CallMeasurement | None]
    errors: dict[str, int]
    dispatched: int
    unsettled: int


def probe_messages(prompt: str) -> list[Message]:
    return [{"role": "user", "content": prompt}]


async def ping(
    config: Config, route: str, model: str | None
) -> tuple[ProbeOutput, CallMeasurement | None]:
    clock = RealClock()
    llm = await LLM.open(config, clock)
    try:
        trace = new_trace_id()
        result = await llm.probe(
            route=route,
            model=model,
            trace_id=trace,
            messages=probe_messages("请用一句简短的中文问候。"),
            output=ProbeOutput,
        )
        try:
            measurements = await llm.read_measurements([trace])
        except DatabaseError:
            return result.output, None
        return result.output, measurements.get(trace)
    finally:
        await llm.close()


async def bench(
    config: Config, route: str, model: str | None, *, calls: int, concurrency: int, prefix: str
) -> BenchResult:
    clock = RealClock()
    llm = await LLM.open(config, clock)
    traces = [new_trace_id() for _ in range(calls)]
    failures: dict[str, str] = {}
    dispatched: set[str] = set()
    workers: list[TaskHandle[None]] = []

    async def sample(index: int) -> None:
        trace = traces[index]
        try:
            await llm.probe(
                route=route,
                model=model,
                trace_id=trace,
                output=ProbeOutput,
                messages=probe_messages(f"{prefix}\n请在问候中包含数字 {index + 1}。"),
                on_dispatched=lambda: dispatched.add(trace),
            )
        except LLMFailure as error:
            failures[trace] = type(error).__name__

    async def worker(offset: int) -> None:
        for index in range(offset, calls, concurrency):
            await sample(index)

    try:
        await sample(0)
        workers.extend(
            clock.spawn(worker(index), name=f"llm-bench-{index}")
            for index in range(1, min(calls, concurrency + 1))
        )
        for handle in workers:
            await handle.join()
        measurements = await llm.read_measurements(
            [trace for trace in traces if trace in dispatched]
        )
        return BenchResult(
            samples=[measurements.get(trace) for trace in traces],
            errors=_failure_counts(failures, measurements),
            dispatched=len(dispatched),
            unsettled=len(dispatched - measurements.keys()),
        )
    finally:
        try:
            await _drain_workers(workers)
        finally:
            try:
                await clock.close()
            finally:
                await llm.close()


async def _drain_workers(workers: Sequence[TaskHandle[None]]) -> None:
    for handle in workers:
        if not handle.done():
            handle.cancel()

    cancelled: CancelledError | None = None
    for handle in workers:
        while True:
            try:
                await handle.join()
            except CancelledError as error:
                cancelled = cancelled or error
                continue
            except Exception:
                # Observe secondary worker failures without masking the original error.
                pass
            break
    if cancelled is not None:
        raise cancelled


def _failure_counts(
    failures: Mapping[str, str], measurements: Mapping[str, CallMeasurement]
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for trace, failure in failures.items():
        sample = measurements.get(trace)
        counts[(sample.error_kind if sample is not None else None) or failure] += 1
    return dict(counts)


def percentiles(samples: Sequence[CallMeasurement]) -> tuple[int, int, int]:
    ordered = sorted(sample.latency_ms for sample in samples)
    size = len(ordered)
    return ordered[ceil(size * 0.50) - 1], ordered[ceil(size * 0.95) - 1], ordered[-1]
