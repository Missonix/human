import asyncio
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from psycopg.errors import QueryCanceled

from human.cli.main import _echo_bench_result
from human.config import load_config
from human.core.clock import RealClock
from human.core.rng import Rng
from human.llm import diagnostics
from human.llm.diagnostics import ProbeOutput, _drain_workers, _failure_counts, ping
from human.llm.provider import FakeProvider, Response
from human.llm.service import LLM
from human.store.llm_ledger import CallMeasurement, LLMLedger, Reservation


def test_benchmark_uses_ledger_errors_for_sent_requests() -> None:
    measurement = CallMeasurement(
        model="glm-5.2",
        latency_ms=10,
        input_tokens=0,
        cached_tokens=0,
        output_tokens=0,
        reasoning_tokens=0,
        finish_reason=None,
        cost=Decimal(0),
        cost_source="estimate",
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
@pytest.mark.parametrize("known_first", [False, True])
async def test_bench_report_details_dispatched_requests_with_unknown_costs(
    monkeypatch, capsys, known_first: bool
) -> None:
    config = load_config(Path("config/rehearsal.toml"), read_dotenv=False)
    dispatched = 1 + int(known_first)
    clock = RealClock()
    provider = FakeProvider(clock, [Response('{"reply":"好"}', "stop")] * dispatched)
    requests = {}
    outcomes = {}

    async def reserve(request, *, soft, admit):
        reservation = Reservation(request, soft_limited=False)
        admit(reservation)
        requests[request.call_id] = request.trace_id
        return reservation

    async def finish(call_id, outcome, *, event):
        if len(requests) == dispatched:
            raise QueryCanceled()
        outcomes[requests[call_id]] = CallMeasurement(
            model="glm-5.2",
            latency_ms=10,
            input_tokens=9,
            cached_tokens=3,
            output_tokens=2,
            reasoning_tokens=0,
            finish_reason="stop",
            cost=Decimal("0.012300"),
            cost_source="estimate",
        )

    async def read_measurements(traces):
        return {trace: outcomes[trace] for trace in traces if trace in outcomes}

    async def no_wait(*args):
        pass

    ledger = SimpleNamespace(
        attach=lambda: None,
        reserve=reserve,
        finish=finish,
        read_measurements=read_measurements,
        close=no_wait,
    )
    service = LLM(config.llm, clock, Rng(5), provider, cast(LLMLedger, ledger))

    async def open_client(*args):
        return service

    monkeypatch.setattr(diagnostics, "RealClock", lambda: clock)
    monkeypatch.setattr(clock, "sleep_until", no_wait)
    monkeypatch.setattr(LLM, "open", open_client)

    report = await diagnostics.bench(
        config, "chat", None, calls=dispatched + int(known_first), concurrency=1, prefix="测试"
    )
    assert report.dispatched == len(provider.requests) == dispatched
    assert report.unsettled == 1
    _echo_bench_result(report)
    text = capsys.readouterr().out
    assert f"已发出 {dispatched} 个请求" in text and "未结账的请求 1 个，这部分费用未知" in text
    if known_first:
        assert report.errors == {"LLMUnavailable": 1}
        assert "估算总花费 ¥0.012300" in text
    else:
        assert not report.errors
        assert "¥" not in text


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


@pytest.mark.asyncio
@pytest.mark.parametrize("read_failed", [False, True])
async def test_diagnostic_retains_reply_when_settlement_measurement_is_unavailable(
    monkeypatch, read_failed
) -> None:
    closed = []

    class Client:
        async def probe(self, **kwargs):
            return SimpleNamespace(output=ProbeOutput(reply="已收到"))

        async def read_measurements(self, traces):
            if read_failed:
                raise QueryCanceled()
            return {}

        async def close(self):
            closed.append(True)

    async def open_client(*args, **kwargs):
        return Client()

    monkeypatch.setattr(LLM, "open", open_client)
    config = load_config(Path("config/rehearsal.toml"), read_dotenv=False)
    output, measurement = await ping(config, "chat", None)
    assert output.reply == "已收到" and measurement is None
    assert closed == [True]
