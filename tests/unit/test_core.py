import asyncio
import re
from contextvars import Context, ContextVar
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

    async with clock, asyncio.timeout(1), asyncio.TaskGroup() as group:
        group.create_task(wait_for_late())
        group.create_task(early_then_followup())
        await clock.advance_to(end)

    assert wakes == [("early", early), ("followup", followup), ("late", late)]
    assert clock.now() == end


@pytest.mark.asyncio
async def test_sim_clock_drains_periodic_work_across_real_io() -> None:
    clock = SimClock(START)
    deadlines = [START + timedelta(minutes=30 * index) for index in range(7)]
    wakes: list[datetime] = []

    async def periodic() -> None:
        for deadline in deadlines:
            await clock.sleep_until(deadline)
            wakes.append(clock.now())
            await asyncio.sleep(0.01)

    async with clock, asyncio.timeout(1), asyncio.TaskGroup() as group:
        task = group.create_task(periodic(), name="periodic")
        await clock.advance(timedelta(hours=3))
        assert wakes == deadlines
        assert task.done()


@pytest.mark.asyncio
@pytest.mark.parametrize("join", ["await", "gather"])
async def test_sim_clock_advances_when_parent_joins_sleeping_children(join: str) -> None:
    clock = SimClock(START)
    deadline = START + timedelta(minutes=1)
    wakes: list[tuple[str, datetime]] = []

    async def child() -> None:
        await asyncio.sleep(0.01)
        await clock.sleep_until(deadline)
        wakes.append(("child", clock.now()))

    async def parent() -> None:
        if join == "gather":
            await asyncio.gather(child(), child())
        else:
            await asyncio.create_task(child())
        wakes.append(("parent", clock.now()))

    async with clock, asyncio.timeout(1), asyncio.TaskGroup() as group:
        group.create_task(parent(), name="parent")
        await clock.advance(timedelta(minutes=2))

    assert wakes == [("child", deadline)] * (2 if join == "gather" else 1) + [("parent", deadline)]


@pytest.mark.asyncio
async def test_sim_clock_drains_ready_consumer_from_nested_blocked_contexts() -> None:
    clock = SimClock(START)
    deadline = START + timedelta(seconds=60)
    inbox = asyncio.Event()
    observed: list[datetime] = []

    async def consume() -> None:
        async with clock.blocked(), clock.blocked():
            await inbox.wait()
            observed.append(clock.now())
        await asyncio.sleep(0.01)
        observed.append(clock.now())

    async def send() -> None:
        await clock.sleep_until(deadline)
        inbox.set()

    async with clock, asyncio.timeout(1), asyncio.TaskGroup() as group:
        group.create_task(consume())
        group.create_task(send())
        await clock.advance(timedelta(minutes=2))

    assert observed == [deadline, deadline]


@pytest.mark.asyncio
async def test_sim_clock_wakes_whole_deadline_batch_in_registration_order() -> None:
    clock = SimClock(START)
    first = START + timedelta(seconds=60)
    child_deadline = START + timedelta(seconds=90)
    second = START + timedelta(seconds=120)
    released = asyncio.Event()
    wakes: list[tuple[str, datetime]] = []

    async def followup() -> None:
        await asyncio.sleep(0.01)
        await clock.sleep_until(child_deadline)
        wakes.append(("child", clock.now()))

    async def first_waiter() -> None:
        await clock.sleep_until(first)
        wakes.append(("first", clock.now()))
        await released.wait()
        wakes.append(("released", clock.now()))
        await asyncio.create_task(followup())

    async def second_waiter() -> None:
        await clock.sleep_until(first)
        wakes.append(("second", clock.now()))
        await asyncio.sleep(0.01)
        released.set()
        await clock.sleep_until(second)
        wakes.append(("second again", clock.now()))

    async with clock, asyncio.timeout(1), asyncio.TaskGroup() as group:
        group.create_task(first_waiter())
        group.create_task(second_waiter())
        await clock.advance(timedelta(minutes=3))

    assert wakes == [
        ("first", first),
        ("second", first),
        ("released", first),
        ("child", child_deadline),
        ("second again", second),
    ]


@pytest.mark.asyncio
async def test_sim_clock_tracks_ordinary_nested_task_group() -> None:
    clock = SimClock(START)
    deadline = START + timedelta(minutes=1)
    wakes: list[tuple[str, datetime]] = []

    async def child() -> None:
        await asyncio.sleep(0.01)
        await clock.sleep_until(deadline)
        wakes.append(("child", clock.now()))

    async def run_group() -> None:
        async with asyncio.TaskGroup() as group:
            group.create_task(child())
        wakes.append(("group exited", clock.now()))

    async with clock, asyncio.timeout(1), asyncio.TaskGroup() as group:
        group.create_task(run_group())
        await clock.advance(timedelta(minutes=2))

    assert wakes == [
        ("child", deadline),
        ("group exited", deadline),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("join", ["gather", "nested_gather", "task_group"])
async def test_sim_clock_delivers_join_failure_at_its_deadline(join: str) -> None:
    clock = SimClock(START)
    deadline = START + timedelta(minutes=1)
    release = asyncio.Event()
    observed: list[datetime] = []

    async def fail() -> None:
        await asyncio.sleep(0.01)
        await clock.sleep_until(deadline)
        raise ValueError("测试失败的子任务")

    async def park() -> None:
        async with clock.blocked():
            await release.wait()

    async def parent() -> None:
        parked: list[asyncio.Task[None]] = []
        try:
            if join == "task_group":
                async with asyncio.TaskGroup() as group:
                    group.create_task(park())
                    group.create_task(fail())
            else:
                parked.append(asyncio.create_task(park()))
                joined = asyncio.gather(fail(), parked[0])
                if join == "nested_gather":
                    parked.append(asyncio.create_task(park()))
                    await asyncio.gather(joined, parked[1])
                else:
                    await joined
        except* ValueError:
            observed.append(clock.now())
        finally:
            if parked:
                release.set()
                await asyncio.gather(*parked)

    async with clock, asyncio.timeout(1), asyncio.TaskGroup() as group:
        group.create_task(parent())
        await clock.advance(timedelta(minutes=2))

    assert observed == [deadline]


@pytest.mark.asyncio
async def test_sim_clock_watchdog_reports_busy_task_names_but_allows_external_waits() -> None:
    clock = SimClock(START, idle_timeout=0.03)
    release = asyncio.Event()

    async def blocked_input() -> None:
        async with clock.blocked():
            await release.wait()

    async with clock, asyncio.timeout(1):
        busy = clock.create_task(release.wait(), name="stalled-query")
        parked = clock.create_task(blocked_input(), name="external-input")
        try:
            with pytest.raises(TimeoutError, match=r"stalled-query.*Future"):
                await clock.advance(timedelta(minutes=1))
            assert clock.now() == START

            busy.cancel()
            await asyncio.gather(busy, return_exceptions=True)
            await clock.advance(timedelta(minutes=1))
            assert clock.now() == START + timedelta(minutes=1)
            assert not parked.done()
        finally:
            release.set()
            await asyncio.gather(busy, parked, return_exceptions=True)


@pytest.mark.asyncio
async def test_sim_clock_watchdog_can_be_overridden_and_disabled() -> None:
    clock = SimClock(START, idle_timeout=None)
    release = asyncio.Event()
    minute = timedelta(minutes=1)

    async def finish_after_io() -> None:
        await release.wait()
        await asyncio.sleep(0.01)

    async with clock, asyncio.timeout(1), asyncio.TaskGroup() as group:
        task = group.create_task(finish_after_io(), name="long-io")
        with pytest.raises(TimeoutError, match="long-io"):
            await clock.advance(minute, idle_timeout=0.01)
        release.set()
        await clock.advance(minute)
        assert task.done()

    short_clock = SimClock(START, idle_timeout=0.001)
    async with short_clock, asyncio.timeout(1), asyncio.TaskGroup() as group:
        task = group.create_task(asyncio.sleep(0.01))
        await short_clock.advance_to(START + minute, idle_timeout=None)
        assert task.done()


@pytest.mark.asyncio
async def test_sim_clock_advances_after_cancellation_and_task_failure() -> None:
    clock = SimClock(START)
    release = asyncio.Event()
    minute = timedelta(minutes=1)
    wakes: list[datetime] = []

    async def external_input() -> None:
        async with clock.blocked(), clock.blocked():
            await release.wait()

    async def fail_at_deadline() -> None:
        await clock.sleep_until(START + minute)
        await asyncio.sleep(0.01)
        wakes.append(clock.now())
        raise ValueError("测试失败的任务")

    async with clock, asyncio.timeout(1):
        sleeper = asyncio.create_task(clock.sleep_until(START + minute))
        nested_blocked = asyncio.create_task(external_input())
        failed = asyncio.create_task(fail_at_deadline())
        tasks = [sleeper, nested_blocked, failed]
        try:
            await clock.advance(timedelta(0))
            assert not sleeper.done() and not nested_blocked.done()
            sleeper.cancel()
            nested_blocked.cancel()
            await clock.advance(2 * minute)
            assert wakes == [START + minute]
            assert sleeper.cancelled() and nested_blocked.cancelled()
            with pytest.raises(ValueError, match="测试失败的任务"):
                await failed
            await clock.advance(minute)
            assert clock.now() == START + 3 * minute
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapper", ["timeout", "wait_for"])
async def test_sim_clock_wakes_sleep_inside_asyncio_timeout_wrappers(wrapper: str) -> None:
    clock = SimClock(START)
    deadline = START + timedelta(minutes=1)
    wakes: list[datetime] = []

    async def sleeper() -> None:
        if wrapper == "timeout":
            async with asyncio.timeout(0.5):
                await clock.sleep_until(deadline)
        else:
            await asyncio.wait_for(clock.sleep_until(deadline), 0.5)
        await asyncio.sleep(0.01)
        wakes.append(clock.now())

    async with clock, asyncio.timeout(1), asyncio.TaskGroup() as group:
        group.create_task(sleeper())
        await clock.advance(timedelta(minutes=2))

    assert wakes == [deadline]


@pytest.mark.asyncio
async def test_sim_clock_wraps_and_restores_existing_task_factory() -> None:
    loop = asyncio.get_running_loop()
    original = loop.get_task_factory()
    values = ContextVar("values", default="default")
    context = Context()
    context.run(values.set, "explicit")
    created: list[asyncio.Task[str]] = []

    async def read_context() -> str:
        return values.get()

    def factory(loop, coro, *, context=None):
        task = asyncio.Task(coro, loop=loop, context=context)
        created.append(task)
        return task

    loop.set_task_factory(factory)
    try:
        with pytest.raises(ValueError, match="退出"):
            async with SimClock(START) as clock:
                tracked = clock.create_task(read_context(), name="显式创建")
                ordinary = asyncio.create_task(read_context(), context=context)
                assert await asyncio.gather(tracked, ordinary) == ["default", "explicit"]
                assert tracked.get_name() == "显式创建"
                assert created == [tracked, ordinary]
                raise ValueError("退出")
        assert loop.get_task_factory() is factory
    finally:
        loop.set_task_factory(original)


@pytest.mark.asyncio
async def test_cpython_asyncio_exposes_task_waits_and_join_dependencies() -> None:
    """Pin the CPython 3.12 asyncio waiter shapes used to distinguish idle joins."""
    release = asyncio.Event()
    group: asyncio.TaskGroup | None = None

    async def join_gather() -> None:
        await asyncio.gather(child)

    async def join_group() -> None:
        nonlocal group
        async with asyncio.TaskGroup() as group:
            group.create_task(release.wait())

    async def join_wait_for() -> None:
        await asyncio.wait_for(child, 1)

    child = asyncio.create_task(release.wait())
    gathered = asyncio.create_task(join_gather())
    grouped = asyncio.create_task(join_group())
    timed = asyncio.create_task(join_wait_for())
    try:
        await asyncio.sleep(0)
        assert timed._fut_waiter is child
        assert gathered._fut_waiter._children == [child]
        assert group is not None and grouped._fut_waiter is group._on_completed_fut
        exit_coro = grouped.get_coro().cr_await
        assert exit_coro.cr_frame.f_locals["self"] is group
        assert len(group._tasks) == 1

        release.set()
        assert child._fut_waiter.done() and not child.done()
    finally:
        release.set()
        await asyncio.gather(child, gathered, grouped, timed, return_exceptions=True)


@pytest.mark.asyncio
async def test_sim_clock_refuses_to_go_back_and_returns_for_past_wait() -> None:
    clock = SimClock(START)
    minute = timedelta(minutes=1)
    async with clock:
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
    life = rng.stream("life")
    assert [life.random() for _ in range(4)] == [replay.stream("life").random() for _ in range(4)]

    for _ in range(4):
        life.random()

    assert [rng.stream("chat").random() for _ in range(4)] == [
        replay.stream("chat").random() for _ in range(4)
    ]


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
