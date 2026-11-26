import asyncio
import re
from datetime import datetime, timedelta
from time import time_ns
from uuid import RFC_4122

import pytest

from human.core import clock as clock_module
from human.core import ids
from human.core.clock import TZ, RealClock, SimClock
from human.core.rng import Rng

START = datetime(2026, 11, 26, 8, tzinfo=TZ)


@pytest.mark.asyncio
async def test_sim_clock_wakes_in_order_and_handles_new_earlier_wait() -> None:
    clock = SimClock(START)
    early = START + timedelta(minutes=1)
    followup = START + timedelta(minutes=2)
    late = START + timedelta(minutes=3)
    end = START + timedelta(minutes=4)
    wakes: list[tuple[str, datetime]] = []

    async def early_then_followup() -> None:
        await clock.sleep_until(early)
        wakes.append(("early", clock.now()))
        await clock.sleep_until(followup)
        wakes.append(("followup", clock.now()))

    async def wait_for_late() -> None:
        await clock.sleep_until(late)
        wakes.append(("late", clock.now()))

    async with asyncio.timeout(1), asyncio.TaskGroup() as tasks:
        tasks.create_task(wait_for_late())
        tasks.create_task(early_then_followup())
        await clock.advance_to(end)

    assert wakes == [("early", early), ("followup", followup), ("late", late)]
    assert clock.now() == end


@pytest.mark.asyncio
async def test_sim_clock_refuses_to_go_back_and_returns_for_past_wait() -> None:
    clock = SimClock(START)
    minute = timedelta(minutes=1)
    await clock.advance(minute)

    with pytest.raises(ValueError, match="不能往回拨"):
        await clock.advance(-minute)
    with pytest.raises(ValueError, match="不能往回拨"):
        await clock.advance_to(START)

    await asyncio.wait_for(clock.sleep_until(START), timeout=1)
    assert clock.now() == START + minute


@pytest.mark.asyncio
async def test_real_clock_rechecks_time_after_one_segment(monkeypatch: pytest.MonkeyPatch) -> None:
    wall_time = START
    deadline = START + timedelta(minutes=10)
    segments: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        nonlocal wall_time
        segments.append(seconds)
        wall_time = deadline + timedelta(seconds=1)

    monkeypatch.setattr(clock_module, "sleep", fake_sleep)
    clock = RealClock(time_source=lambda: wall_time, max_sleep=0.25)
    await clock.sleep_until(deadline)

    assert segments == [0.25]
    assert clock.now() > deadline


def test_named_rng_streams_repeat_and_are_independent() -> None:
    rng = Rng(20261126)
    replay = Rng(20261126)
    first_stream = rng.stream("life")
    for _ in range(20):
        first_stream.random()

    replay_life = replay.stream("life")
    life_sequence = [replay_life.random() for _ in range(22)]
    assert [rng.stream("life").random() for _ in range(2)] == life_sequence[-2:]
    assert [rng.stream("chat").random() for _ in range(4)] == [
        replay.stream("chat").random() for _ in range(4)
    ]
    assert replay_life.random() != replay.stream("chat").random()


def test_generated_rng_seed_can_replay() -> None:
    rng = Rng()
    replay = Rng(rng.seed)
    assert replay.stream("life").random() == rng.stream("life").random()


def test_uuid7_is_monotonic_within_one_millisecond_and_after_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system_time = time_ns()
    monkeypatch.setattr(ids, "time_ns", lambda: system_time)
    generated = [ids.new_id() for _ in range(64)]
    system_time -= 2_000_000
    generated.append(ids.new_id())

    assert all(value.version == 7 and value.variant == RFC_4122 for value in generated)
    assert all(previous < following for previous, following in zip(generated, generated[1:]))


def test_trace_and_span_ids_have_opentelemetry_format(monkeypatch: pytest.MonkeyPatch) -> None:
    for create_id, digits in [(ids.new_trace_id, 32), (ids.new_span_id, 16)]:
        identifier = create_id()
        assert re.fullmatch(rf"[0-9a-f]{{{digits}}}", identifier)
        assert int(identifier, 16) != 0

        candidates = iter(["0" * digits, "1" * digits])
        with monkeypatch.context() as patch:
            patch.setattr(ids, "token_hex", lambda _byte_count: next(candidates))
            assert create_id() == "1" * digits
