"""Shared prompts and per-request measurements for humanctl llm."""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from math import ceil
from typing import cast

from pydantic import BaseModel, ConfigDict

from human.config import Config
from human.core.clock import RealClock
from human.core.errors import LLMFailure
from human.core.ids import new_trace_id
from human.llm.provider import Message
from human.llm.service import LLM
from human.store.db import connect
from human.store.llm_ledger import calculate_cost


class ProbeOutput(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"reply": "你好"}})
    reply: str


@dataclass(frozen=True)
class Measurement:
    model: str
    latency_ms: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    reasoning_tokens: int
    finish_reason: str | None
    estimated_cost: Decimal


def probe_messages(prompt: str) -> list[Message]:
    return [{"role": "user", "content": prompt}]


async def read_measurements(config: Config, traces: Sequence[str]) -> dict[str, Measurement]:
    async with connect(config) as conn:
        rows = await (
            await conn.execute(
                """
                SELECT trace_id, model, latency_ms, COALESCE(input_tokens, 0),
                       COALESCE(cached_tokens, 0), COALESCE(output_tokens, 0),
                       COALESCE(reasoning_tokens, 0), finish_reason
                FROM public.llm_calls
                WHERE trace_id = ANY(%s) AND finished_at IS NOT NULL
                """,
                (list(traces),),
            )
        ).fetchall()
    result: dict[str, Measurement] = {}
    for row in rows:
        trace, model, latency, inputs, cached, outputs, reasoning, reason = cast(
            tuple[str, str, int, int, int, int, int, str | None], row
        )
        cost, _ = calculate_cost(inputs, cached, outputs, None, config.llm.models[model])
        result[trace] = Measurement(
            model, latency, inputs, cached, outputs, reasoning, reason, cost
        )
    return result


async def ping(config: Config, route: str, model: str | None) -> tuple[ProbeOutput, Measurement]:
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
        measurements = await read_measurements(config, [trace])
        return result.output, measurements[trace]
    finally:
        await llm.close()


async def bench(
    config: Config, route: str, model: str | None, *, calls: int, concurrency: int, prefix: str
) -> tuple[list[Measurement | None], dict[str, int]]:
    clock = RealClock()
    llm = await LLM.open(config, clock)
    traces = [new_trace_id() for _ in range(calls)]
    errors: dict[str, int] = {}

    async def sample(index: int) -> None:
        try:
            await llm.probe(
                route=route,
                model=model,
                trace_id=traces[index],
                output=ProbeOutput,
                messages=probe_messages(f"{prefix}\n请在问候中包含数字 {index + 1}。"),
            )
        except LLMFailure as error:
            kind = type(error).__name__
            errors[kind] = errors.get(kind, 0) + 1

    async def worker(offset: int) -> None:
        for index in range(offset, calls, concurrency):
            await sample(index)

    try:
        await sample(0)
        workers = [
            clock.spawn(worker(index), name=f"llm-bench-{index}")
            for index in range(1, min(calls, concurrency + 1))
        ]
        for handle in workers:
            await handle.join()
        measurements = await read_measurements(config, traces)
        return [measurements.get(trace) for trace in traces], errors
    finally:
        try:
            await clock.close()
        finally:
            await llm.close()


def percentiles(samples: Sequence[Measurement]) -> tuple[int, int, int]:
    ordered = sorted(sample.latency_ms for sample in samples)
    size = len(ordered)
    return ordered[ceil(size * 0.50) - 1], ordered[ceil(size * 0.95) - 1], ordered[-1]
