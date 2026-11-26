import asyncio
from dataclasses import replace
from decimal import Decimal

import pytest

from human.core.clock import RealClock
from human.llm.diagnostics import _drain_workers, _failure_counts
from human.store.llm_ledger import CallMeasurement


def test_benchmark_uses_ledger_errors_for_sent_requests() -> None:
    measurement = CallMeasurement(
        model="glm-5.2",
        latency_ms=10,
        input_tokens=0,
        cached_tokens=0,
        output_tokens=0,
        reasoning_tokens=0,
        finish_reason=None,
        estimated_cost=Decimal(0),
    )
    failures = {
        "first": "LLMUnavailable",
        "second": "LLMUnavailable",
        "third": "LLMUnavailable",
        "fourth": "BudgetExceeded",
        "fifth": "CircuitOpen",
    }
    measurements = {
        "first": replace(measurement, error_kind="gateway"),
        "second": replace(measurement, error_kind="invalid_output"),
        "third": replace(measurement, error_kind="gateway"),
        "sixth": replace(measurement, error_kind="missing_usage"),
    }

    assert _failure_counts(failures, measurements) == {
        "gateway": 2,
        "invalid_output": 1,
        "BudgetExceeded": 1,
        "CircuitOpen": 1,
    }


@pytest.mark.asyncio
async def test_diagnostics_waits_for_cancelled_workers_before_shutdown() -> None:
    clock = RealClock()
    started = asyncio.Event()
    settling = asyncio.Event()
    allow_settlement = asyncio.Event()

    async def worker() -> None:
        started.set()
        try:
            await asyncio.Future()
        finally:
            settling.set()
            await allow_settlement.wait()

    handle = clock.spawn(worker(), name="test-worker")
    async with asyncio.timeout(2):
        await started.wait()
        drain = asyncio.create_task(_drain_workers([handle]))
        try:
            await settling.wait()
            drain.cancel()
            await asyncio.sleep(0)
            assert not drain.done()
            assert not handle.done()
        finally:
            allow_settlement.set()
            with pytest.raises(asyncio.CancelledError):
                await drain
            await clock.close()
    assert handle.done()
