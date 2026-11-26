import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timedelta
from time import perf_counter

import pytest

from human.core import clock as clock_module
from human.core.clock import TZ, RealClock, SimClock, TaskCancelled

START = datetime(2026, 11, 23, 8, tzinfo=TZ)
IO_DELAY = 0.01


def at(seconds: float) -> datetime:
    return START + timedelta(seconds=seconds)


@asynccontextmanager
async def driving() -> AsyncIterator[SimClock]:
    clock = SimClock(START)
    # The test task claims the driver before spawning or delivering work.
    await clock.advance(timedelta(0))
    try:
        yield clock
    finally:
        await clock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("deadlines", [(60,), (60, 90, 120)])
async def test_parent_joins_one_or_multiple_children_at_their_finish_time(
    deadlines: tuple[int, ...],
) -> None:
    async with driving() as clock:
        completed: list[tuple[int, datetime]] = []
        joined: list[tuple[int, datetime]] = []

        async def child(deadline: int) -> int:
            await asyncio.sleep(IO_DELAY)
            await clock.sleep_until(at(deadline))
            completed.append((deadline, clock.now()))
            return deadline

        async def parent() -> None:
            handles = [
                clock.spawn(child(deadline), name=f"child-{deadline}") for deadline in deadlines
            ]
            for handle in handles:
                joined.append((await handle.join(), clock.now()))

        task = clock.spawn(parent(), name="parent")
        await clock.advance_to(at(180))
        assert task.done()
        assert completed == joined == [(deadline, at(deadline)) for deadline in deadlines]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("capacity", "expected"),
    [(1, [0, 60, 120]), (3, [0, 0, 0, 60])],
)
async def test_semaphore_hands_out_permits_in_registration_order(
    capacity: int, expected: list[int]
) -> None:
    async with driving() as clock:
        semaphore = clock.semaphore(capacity)
        entered: list[tuple[int, datetime]] = []

        async def worker(index: int) -> None:
            async with semaphore:
                entered.append((index, clock.now()))
                await clock.sleep_until(clock.now() + timedelta(minutes=1))

        for index in range(len(expected)):
            clock.spawn(worker(index), name=f"worker-{index}")

        await clock.advance_to(at(240))
        assert entered == [(index, at(seconds)) for index, seconds in enumerate(expected)]


@pytest.mark.asyncio
async def test_same_deadline_batch_can_make_progress_through_each_other() -> None:
    async with driving() as clock:
        first_ready = clock.event()
        second_ready = clock.event()
        seen: list[tuple[str, datetime]] = []

        async def first() -> None:
            await clock.sleep_until(at(60))
            seen.append(("first", clock.now()))
            first_ready.set()
            await second_ready.wait()
            seen.append(("first done", clock.now()))

        async def second() -> None:
            await clock.sleep_until(at(60))
            seen.append(("second", clock.now()))
            await first_ready.wait()
            await asyncio.sleep(IO_DELAY)
            second_ready.set()

        clock.spawn(first(), name="first")
        clock.spawn(second(), name="second")
        await clock.advance_to(at(120), idle_timeout=0.5)
        assert seen == [(name, at(60)) for name in ("first", "second", "first done")]


@pytest.mark.asyncio
async def test_advance_runs_six_half_hour_rounds_after_real_io() -> None:
    async with driving() as clock:
        seen: list[datetime] = []

        async def periodic() -> None:
            for _ in range(6):
                await asyncio.sleep(IO_DELAY)
                await clock.sleep_until(clock.now() + timedelta(minutes=30))
                seen.append(clock.now())

        worker = clock.spawn(periodic(), name="periodic")
        await clock.advance(timedelta(hours=3))
        assert worker.done()
        assert seen == [START + timedelta(minutes=30 * index) for index in range(1, 7)]


@pytest.mark.asyncio
async def test_timeout_covers_execution_queue_and_permit_return() -> None:
    async with driving() as clock:
        semaphore = clock.semaphore(1)
        outcomes: list[tuple[str, str, datetime]] = []

        async def worker(name: str, duration: int, deadline: int) -> None:
            try:
                async with clock.timeout_at(at(deadline)):
                    async with semaphore:
                        await asyncio.sleep(IO_DELAY)
                        await clock.sleep_until(clock.now() + timedelta(seconds=duration))
                outcomes.append((name, "done", clock.now()))
            except TimeoutError:
                await asyncio.sleep(IO_DELAY)
                outcomes.append((name, "timeout", clock.now()))

        clock.spawn(worker("fast", 10, 30), name="fast")
        clock.spawn(worker("holding", 60, 45), name="holding")
        clock.spawn(worker("queued", 5, 20), name="queued")
        clock.spawn(worker("after timeout", 1, 180), name="after-timeout")
        await clock.advance_to(at(200))
        assert outcomes == [
            ("fast", "done", at(10)),
            ("queued", "timeout", at(20)),
            ("holding", "timeout", at(45)),
            ("after timeout", "done", at(46)),
        ]


@pytest.mark.asyncio
async def test_deadline_ties_with_sleep_and_permit_release_are_timeouts_once() -> None:
    async with driving() as clock:
        semaphore = clock.semaphore(1)
        seen: list[tuple[str, datetime]] = []

        async def holder() -> None:
            async with semaphore:
                # Register the release wake before the waiter's same-timestamp deadline.
                await clock.sleep_until(at(60))

        async def queued() -> None:
            async with clock.timeout_at(at(60)):
                async with semaphore:
                    pytest.fail("a tied deadline must beat the permit handoff")

        async def sleeper() -> None:
            async with clock.timeout_at(at(60)):
                await clock.sleep_until(at(60))
                pytest.fail("a tied deadline must beat the timer wake")

        async def record_timeout(worker: Callable[[], Awaitable[None]], name: str) -> None:
            with pytest.raises(TimeoutError):
                await worker()
            seen.append((name, clock.now()))

        async def next_in_line() -> None:
            async with semaphore:
                seen.append(("next", clock.now()))

        clock.spawn(holder(), name="holder")
        await clock.advance(timedelta(0))
        clock.spawn(record_timeout(queued, "queued"), name="queued")
        clock.spawn(record_timeout(sleeper, "sleep"), name="sleeper")
        clock.spawn(next_in_line(), name="next")
        await clock.advance_to(at(120))
        assert sorted(seen) == [("next", at(60)), ("queued", at(60)), ("sleep", at(60))]


@pytest.mark.asyncio
async def test_expired_timeout_skips_body_and_native_io_is_not_preempted_in_simulation() -> None:
    async with driving() as clock:
        seen: list[datetime] = []

        async def operation() -> None:
            for deadline in (at(-1), clock.now()):
                with pytest.raises(TimeoutError):
                    async with clock.timeout_at(deadline):
                        pytest.fail("expired deadline ran its body")
            async with clock.timeout_at(at(30)):
                await asyncio.sleep(IO_DELAY)
                seen.append(clock.now())

        clock.spawn(operation(), name="io")
        await clock.advance_to(at(60))
        assert seen == [START]


@pytest.mark.asyncio
@pytest.mark.parametrize("deadlines", [(30, 30), (30, 45), (45, 30)])
async def test_nested_deadline_during_join_does_not_cancel_child(
    deadlines: tuple[int, int],
) -> None:
    async with driving() as clock:
        seen: list[tuple[str, datetime]] = []

        async def child() -> None:
            await clock.sleep_until(at(60))
            seen.append(("child", clock.now()))

        async def parent() -> None:
            child_task = clock.spawn(child(), name="child")
            with pytest.raises(TimeoutError):
                async with clock.timeout_at(at(deadlines[0])):
                    async with clock.timeout_at(at(deadlines[1])):
                        await child_task.join()
            seen.append(("timeout", clock.now()))

        clock.spawn(parent(), name="parent")
        await clock.advance_to(at(120))
        assert seen == [("timeout", at(30)), ("child", at(60))]


@pytest.mark.asyncio
async def test_cancel_after_permit_handoff_transfers_to_the_next_waiter() -> None:
    async with driving() as clock:
        semaphore = clock.semaphore(0)
        seen: list[tuple[str, datetime]] = []

        async def wait_for_permit(name: str) -> None:
            await semaphore.acquire()
            seen.append((name, clock.now()))
            semaphore.release()

        queued_cancel = clock.spawn(wait_for_permit("first"), name="first")
        handoff_cancel = clock.spawn(wait_for_permit("second"), name="second")
        next_waiter = clock.spawn(wait_for_permit("third"), name="third")
        await clock.advance_to(at(10))
        queued_cancel.cancel()
        semaphore.release()
        handoff_cancel.cancel()
        await clock.advance_to(at(120))

        assert queued_cancel.done() and handoff_cancel.done() and next_waiter.done()
        assert seen == [("third", at(10))]


@pytest.mark.asyncio
@pytest.mark.parametrize("next_already_waiting", [False, True])
async def test_cancel_after_queue_handoff_restores_front_item_in_order(
    next_already_waiting: bool,
) -> None:
    async with driving() as clock:
        queue = clock.queue()
        seen: list[tuple[str, datetime]] = []

        async def getter(count: int) -> None:
            for _ in range(count):
                seen.append((await queue.get(), clock.now()))

        cancelled = clock.spawn(getter(1), name="cancelled getter")
        if next_already_waiting:
            receiver = clock.spawn(getter(2), name="receiver")
        await clock.advance_to(at(10))
        queue.put("first")
        queue.put("second")
        cancelled.cancel()
        if not next_already_waiting:
            receiver = clock.spawn(getter(2), name="receiver")

        await clock.advance_to(at(120))
        assert receiver.done()
        assert seen == [("first", at(10)), ("second", at(10))]


@pytest.mark.asyncio
async def test_cancel_sleeping_handle_finishes_cleanup_before_time_advances() -> None:
    async with driving() as clock:
        seen: list[datetime] = []

        async def sleeper() -> None:
            try:
                async with clock.timeout_at(at(30)):
                    await clock.sleep_until(at(90))
            except asyncio.CancelledError:
                await asyncio.sleep(IO_DELAY)
                seen.append(clock.now())
                raise
            except TimeoutError:
                pytest.fail("external cancellation was misreported as a timeout")

        handle = clock.spawn(sleeper(), name="sleeper")
        await clock.advance_to(at(10))
        handle.cancel()
        await clock.advance_to(at(120))

        assert handle.done()
        assert seen == [at(10)]


@pytest.mark.asyncio
async def test_cancel_before_first_step_appears_as_task_cancelled_to_joiner() -> None:
    async with driving() as clock:
        exception_at: list[datetime] = []

        async def child() -> None:
            pytest.fail("cancel before the first step did not prevent user code")

        async def parent() -> None:
            handle = clock.spawn(child(), name="never started")
            handle.cancel()
            with pytest.raises(TaskCancelled):
                await handle.join()
            exception_at.append(clock.now())

        task = clock.spawn(parent(), name="parent")
        await clock.advance_to(at(120))
        assert task.done()
        assert exception_at == [START]


@pytest.mark.asyncio
async def test_external_cancel_of_joiner_preserves_child() -> None:
    async with driving() as clock:
        seen: list[tuple[str, datetime]] = []

        async def child() -> str:
            await clock.sleep_until(at(60))
            seen.append(("child", clock.now()))
            return "finished"

        child_task = clock.spawn(child(), name="child")

        async def joiner() -> None:
            try:
                await child_task.join()
                pytest.fail("cancelled joiner resumed")
            except asyncio.CancelledError:
                seen.append(("joiner cleanup", clock.now()))
                raise

        join_task = clock.spawn(joiner(), name="joiner")
        await clock.advance_to(at(10))
        join_task.cancel()
        await clock.advance_to(at(120))

        assert child_task.result() == "finished"
        assert seen == [("joiner cleanup", at(10)), ("child", at(60))]


@pytest.mark.asyncio
async def test_event_and_queue_consumers_run_at_same_instant_as_delivery() -> None:
    async with driving() as clock:
        event = clock.event()
        queue = clock.queue()
        seen: list[tuple[str, datetime]] = []

        async def event_consumer() -> None:
            assert not event.is_set()
            await event.wait()
            await asyncio.sleep(IO_DELAY)
            assert event.is_set()
            seen.append(("event", clock.now()))

        async def queue_consumer() -> None:
            item = await queue.get()
            await asyncio.sleep(IO_DELAY)
            seen.append((item, clock.now()))

        async def producer() -> None:
            await clock.sleep_until(at(60))
            event.set()
            queue.put("queue")

        clock.spawn(event_consumer(), name="event consumer")
        clock.spawn(queue_consumer(), name="queue consumer")
        clock.spawn(producer(), name="producer")
        await clock.advance_to(at(120))

        assert sorted(seen) == [("event", at(60)), ("queue", at(60))]


@pytest.mark.asyncio
async def test_waking_task_can_spawn_child_without_joining() -> None:
    async with driving() as clock:
        seen: list[datetime] = []

        async def child() -> None:
            await asyncio.sleep(IO_DELAY)
            await clock.sleep_until(at(120))
            seen.append(clock.now())

        async def parent() -> None:
            await clock.sleep_until(at(60))
            seen.append(clock.now())
            clock.spawn(child(), name="detached child")

        clock.spawn(parent(), name="parent")
        await clock.advance_to(at(180))
        assert seen == [at(60), at(120)]


@pytest.mark.asyncio
async def test_resident_mailbox_over_eight_days_with_background_worker_and_driver_input() -> None:
    async with driving() as clock:
        mailbox = clock.queue()
        jobs: asyncio.Queue[asyncio.Future[None]] = asyncio.Queue()
        seen: list[tuple[str, datetime]] = []

        async def db_worker() -> None:
            while True:
                response = await jobs.get()
                await asyncio.sleep(IO_DELAY)
                response.set_result(None)

        async def consume() -> None:
            while True:
                message = await mailbox.get()
                with clock.no_park("database transaction"):
                    response = asyncio.get_running_loop().create_future()
                    jobs.put_nowait(response)
                    await response
                seen.append((message, clock.now()))

        async def send() -> None:
            for timestamp in (60, 3600, 7 * 86400):
                await clock.sleep_until(at(timestamp))
                mailbox.put(str(timestamp))

        worker = asyncio.create_task(db_worker(), name="db-worker")
        try:
            clock.spawn(consume(), name="mailbox")
            clock.spawn(send(), name="sender")
            await clock.advance(timedelta(days=8), idle_timeout=1)
            mailbox.put("driver message")
            await clock.advance_to(at(8 * 86400 + 1), idle_timeout=1)
            assert seen == [
                ("60", at(60)),
                ("3600", at(3600)),
                (str(7 * 86400), at(7 * 86400)),
                ("driver message", at(8 * 86400)),
            ]
            assert not worker.done()
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker


@pytest.mark.asyncio
async def test_unregistered_tasks_cannot_use_even_ready_wait_points() -> None:
    async with driving() as clock:
        event = clock.event()
        event.set()
        semaphore = clock.lock()
        queue = clock.queue()
        queue.put("available")

        async def finished() -> None:
            pass

        task = clock.spawn(finished(), name="finished")
        await clock.advance(timedelta(0))

        async def deadline() -> None:
            async with clock.timeout_at(at(60)):
                pass

        async def check_all_wait_points() -> None:
            for wait in (
                lambda: clock.sleep_until(START),
                event.wait,
                semaphore.acquire,
                queue.get,
                task.join,
                deadline,
            ):
                with pytest.raises(RuntimeError, match=r"advance.*spawn"):
                    await wait()

        await check_all_wait_points()
        await asyncio.create_task(check_all_wait_points(), name="ordinary")


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["spawn", "put", "set", "release", "cancel"])
async def test_unregistered_wakes_poison_clock_and_identify_offending_task(operation: str) -> None:
    clock = SimClock(START)
    await clock.advance(timedelta(0))
    event = clock.event()
    semaphore = clock.semaphore(0)
    queue = clock.queue()

    async def sleeper() -> None:
        await clock.sleep_until(at(600))

    target = clock.spawn(sleeper(), name="target")

    async def outsider() -> None:
        with pytest.raises(RuntimeError):
            if operation == "spawn":
                coroutine = sleeper()
                try:
                    clock.spawn(coroutine, name="illegal child")
                finally:
                    coroutine.close()
            elif operation == "put":
                queue.put("illegal input")
            elif operation == "set":
                event.set()
            elif operation == "release":
                semaphore.release()
            else:
                target.cancel()

    await asyncio.create_task(outsider(), name="illegal-waker")
    if operation == "set":
        assert not event.is_set()
        with pytest.raises(RuntimeError, match="illegal-waker"):
            await clock.close()
    else:
        with pytest.raises(RuntimeError, match="illegal-waker"):
            await clock.advance_to(at(120))
        try:
            await clock.close()
        except RuntimeError as failure:
            assert "illegal-waker" in str(failure)
    assert target.done()


@pytest.mark.asyncio
async def test_driver_is_bound_on_first_advance_and_participant_cannot_advance() -> None:
    async def construct() -> SimClock:
        return SimClock(START)

    clock = await asyncio.create_task(construct(), name="constructor")
    await clock.advance(timedelta(0))
    failures = []

    async def worker() -> None:
        with pytest.raises(RuntimeError):
            await clock.advance(timedelta(seconds=10))
        failures.append(clock.now())

    try:
        clock.spawn(worker(), name="worker")
        await clock.advance_to(at(60))
        assert failures == [START]
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_no_park_blocks_waits_but_allows_io_and_does_not_leak_into_child() -> None:
    async with driving() as clock:
        event = clock.event()
        semaphore = clock.semaphore(1)
        queue = clock.queue()
        seen: list[datetime] = []

        async def child() -> None:
            await clock.sleep_until(at(30))
            seen.append(clock.now())

        async def parent() -> None:
            with clock.no_park("holding a transaction"):
                await asyncio.sleep(IO_DELAY)
                handle = clock.spawn(child(), name="child")
                with pytest.raises(RuntimeError, match="holding a transaction"):
                    async with clock.timeout_at(at(20)):
                        pass
                for wait in (
                    lambda: clock.sleep_until(START),
                    semaphore.acquire,
                    event.wait,
                    queue.get,
                    handle.join,
                ):
                    with pytest.raises(RuntimeError, match="holding a transaction"):
                        await wait()
            await handle.join()
            seen.append(clock.now())

        clock.spawn(parent(), name="transaction")
        await clock.advance_to(at(120))
        assert seen == [at(30), at(30)]


@pytest.mark.asyncio
async def test_watchdog_identifies_name_and_source_line_of_an_undeclared_wait() -> None:
    async with driving() as clock:
        forever = asyncio.get_running_loop().create_future()

        async def stuck() -> None:
            await forever

        clock.spawn(stuck(), name="bare-future-worker")
        with pytest.raises(TimeoutError) as failure:
            await clock.advance_to(at(60), idle_timeout=0.03)
        message = str(failure.value)
        assert "bare-future-worker" in message
        assert "test_clock.py" in message
        assert str(stuck.__code__.co_firstlineno + 1) in message
        assert clock.now() == START


@pytest.mark.asyncio
async def test_can_disable_watchdog_for_a_single_advance() -> None:
    async with driving() as clock:
        seen: list[datetime] = []

        async def work() -> None:
            await asyncio.sleep(IO_DELAY)
            seen.append(clock.now())

        clock.spawn(work(), name="io")
        with pytest.raises(TimeoutError, match="io"):
            await clock.advance(timedelta(minutes=1), idle_timeout=0.001)
        await clock.advance(timedelta(minutes=1), idle_timeout=None)
        assert seen == [START]
        assert clock.now() == at(60)


@pytest.mark.asyncio
@pytest.mark.parametrize("join_at", [None, 120])
async def test_child_failure_is_delivered_when_join_is_requested(join_at: int | None) -> None:
    async with driving() as clock:
        seen: list[datetime] = []

        async def child() -> None:
            await clock.sleep_until(at(60))
            raise LookupError("child failed")

        task = clock.spawn(child(), name="child")
        assert task.name == "child"
        for inspect in (task.result, task.exception):
            with pytest.raises(RuntimeError):
                inspect()

        async def joiner() -> None:
            if join_at is not None:
                await clock.sleep_until(at(join_at))
            with pytest.raises(LookupError, match="child failed"):
                await task.join()
            await asyncio.sleep(IO_DELAY)
            seen.append(clock.now())

        clock.spawn(joiner(), name="joiner")
        await clock.advance_to(at(90))
        assert task.done()
        assert seen == ([at(60)] if join_at is None else [])
        await clock.advance_to(at(180))
        assert seen == [at(join_at if join_at is not None else 60)]


@pytest.mark.asyncio
@pytest.mark.parametrize("observe", [None, "cancelled join", "result", "exception"])
async def test_close_reports_only_unobserved_failure(observe: str | None) -> None:
    clock = SimClock(START)
    await clock.advance(timedelta(0))
    cleaning: list[datetime] = []

    async def fail() -> None:
        await clock.sleep_until(at(10))
        raise ValueError("unobserved failure")

    async def resident() -> None:
        try:
            await clock.sleep_until(at(600))
        finally:
            cleaning.append(clock.now())

    task = clock.spawn(fail(), name="failed")
    resident_task = clock.spawn(resident(), name="resident")
    if observe == "cancelled join":
        joiner = clock.spawn(task.join(), name="waiting for failure")
        await clock.advance_to(at(1))
        joiner.cancel()
    await clock.advance_to(at(20))

    if observe == "result":
        with pytest.raises(ValueError, match="unobserved failure"):
            task.result()
    if observe == "exception":
        assert isinstance(task.exception(), ValueError)

    if observe in (None, "cancelled join"):
        seen_errors: list[BaseException] = []
        try:
            await clock.close()
        except* ValueError as failure:
            seen_errors.extend(failure.exceptions)
        assert [str(exc) for exc in seen_errors] == ["unobserved failure"]
    else:
        await clock.close()
    assert resident_task.done()
    assert cleaning == [at(20)]


@pytest.mark.asyncio
async def test_earlier_alarm_interrupts_later_wait_and_fires_once() -> None:
    async with driving() as clock:
        tuesday = at(86400)
        thursday = at(3 * 86400)
        alarms = [thursday]
        changed = clock.event()
        fired: list[datetime] = []

        async def scheduler() -> None:
            nonlocal changed
            while alarms:
                earliest = min(alarms)
                try:
                    async with clock.timeout_at(earliest):
                        await changed.wait()
                except TimeoutError:
                    alarms.remove(earliest)
                    fired.append(clock.now())
                else:
                    changed = clock.event()

        async def submit_earlier_alarm() -> None:
            await clock.sleep_until(at(6 * 3600))
            await asyncio.sleep(IO_DELAY)
            alarms.append(tuesday)
            changed.set()

        clock.spawn(scheduler(), name="alarm scheduler")
        clock.spawn(submit_earlier_alarm(), name="alarm publisher")
        await clock.advance_to(thursday)
        assert fired == [tuesday, thursday]


@pytest.mark.asyncio
async def test_thousand_sleepers_advance_in_less_than_one_second() -> None:
    async with driving() as clock:
        wakes: list[datetime] = []

        async def sleeper(deadline: datetime) -> None:
            await clock.sleep_until(deadline)
            wakes.append(clock.now())

        for index in range(1000):
            clock.spawn(sleeper(at(index % 100 + 1)), name=f"sleeper-{index}")

        real_start = perf_counter()
        await clock.advance_to(at(200))
        assert perf_counter() - real_start < 1
        assert wakes == [at(seconds) for seconds in range(1, 101) for _ in range(10)]


@pytest.mark.asyncio
async def test_sim_clock_refuses_backwards_and_returns_immediately_for_past_timers() -> None:
    async with driving() as clock:
        observed: list[datetime] = []

        async def sleeper() -> None:
            for deadline in (at(-1), START):
                await clock.sleep_until(deadline)
                observed.append(clock.now())

        clock.spawn(sleeper(), name="past sleeper")
        await clock.advance_to(at(60))
        with pytest.raises(ValueError):
            await clock.advance_to(at(30))
        with pytest.raises(ValueError):
            await clock.advance(timedelta(seconds=-1))
        assert observed == [START, START]
        assert clock.now() == at(60)


@pytest.mark.asyncio
async def test_real_clock_rechecks_time_after_one_segment(monkeypatch: pytest.MonkeyPatch) -> None:
    wall_time = START
    deadline = at(600)
    segments: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        nonlocal wall_time
        segments.append(seconds)
        wall_time = at(601)

    monkeypatch.setattr(clock_module, "sleep", fake_sleep)
    clock = RealClock(time_source=lambda: wall_time, max_sleep=0.25)
    try:
        await clock.sleep_until(deadline)
        assert segments == [0.25]
        assert clock.now() == at(601)
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_real_clock_preempts_io_at_deadline_and_close_cancels_resident_task() -> None:
    clock = RealClock()
    signal = clock.event()
    cleaned: list[str] = []

    async def resident() -> None:
        try:
            await signal.wait()
        finally:
            cleaned.append("resident")

    async def operation() -> str:
        timeout = clock.now() + timedelta(seconds=0.005)
        with pytest.raises(TimeoutError):
            async with clock.timeout_at(timeout):
                try:
                    await asyncio.sleep(IO_DELAY)
                    await asyncio.sleep(IO_DELAY)
                    pytest.fail("real I/O was not cancelled")
                finally:
                    cleaned.append("io")
        return "timed out"

    resident_task = clock.spawn(resident(), name="resident")
    try:
        task = clock.spawn(operation(), name="io")
        assert await task.join() == "timed out"
        assert not resident_task.done()
    finally:
        await clock.close()
    assert resident_task.done()
    assert cleaned == ["io", "resident"]


@pytest.mark.asyncio
@pytest.mark.parametrize("observe", [False, True])
async def test_real_clock_logs_only_unobserved_failure_at_task_completion(
    caplog: pytest.LogCaptureFixture, observe: bool
) -> None:
    clock = RealClock()

    async def fail() -> None:
        raise ValueError("real-clock-failure")

    task = clock.spawn(fail(), name="unobserved-real-task")
    try:
        await asyncio.sleep(0)
        assert task.done()
        if observe:
            assert isinstance(task.exception(), ValueError)
        await asyncio.sleep(0)
        messages = [
            record for record in caplog.records if "unobserved-real-task" in record.getMessage()
        ]
        assert len(messages) == (0 if observe else 1)
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_real_clock_finishes_work_that_completes_before_deadline_cancellation() -> None:
    clock = RealClock()
    try:
        for _ in range(50):
            deadline = clock.now() + timedelta(milliseconds=5)
            completed = timed_out = False
            try:
                async with clock.timeout_at(deadline):
                    await clock.sleep_until(deadline)
                    completed = True
            except TimeoutError:
                timed_out = True
            assert completed != timed_out
    finally:
        await clock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("body_suspends", [False, True])
async def test_real_clock_eager_factory_cannot_interrupt_before_timeout_body_starts(
    body_suspends: bool,
) -> None:
    deadline = at(1)
    times = iter((START, deadline))
    clock = RealClock(time_source=lambda: next(times, deadline))
    loop = asyncio.get_running_loop()
    previous_factory = loop.get_task_factory()
    completed = timed_out = False
    try:
        loop.set_task_factory(asyncio.eager_task_factory)
        try:
            async with clock.timeout_at(deadline):
                if body_suspends:
                    await asyncio.sleep(0)
                completed = True
        except TimeoutError:
            timed_out = True
        # Python 3.12 uncancel() alone cannot retract an undelivered cancellation.
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            pytest.fail("取消泄漏到了截止块结束后的 await")
        assert (completed, timed_out) == (not body_suspends, body_suspends)
    finally:
        loop.set_task_factory(previous_factory)
        await clock.close()


@pytest.mark.asyncio
async def test_sim_clock_deadline_at_sleep_wake_precedes_work() -> None:
    async with driving() as clock:
        deadline = at(60)
        completed: list[datetime] = []

        async def operation() -> None:
            with pytest.raises(TimeoutError):
                async with clock.timeout_at(deadline):
                    await clock.sleep_until(deadline)
                    completed.append(clock.now())

        task = clock.spawn(operation(), name="tied deadline")
        await clock.advance_to(deadline)
        task.result()
        assert completed == []


@pytest.mark.asyncio
async def test_clock_participant_cannot_cancel_itself_through_its_handle() -> None:
    async with driving() as clock:

        async def operation() -> None:
            with pytest.raises(RuntimeError, match="return 或 raise"):
                task.cancel()

        task = clock.spawn(operation(), name="self-canceller")
        await clock.advance(timedelta(0))
        task.result()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["real", "sim"])
@pytest.mark.parametrize("cleanup_io", [False, True])
async def test_clock_close_forbids_clock_waits_but_allows_cleanup_io(
    mode: str, cleanup_io: bool, caplog: pytest.LogCaptureFixture
) -> None:
    async def scenario() -> None:
        clock = RealClock() if mode == "real" else SimClock(START)
        if isinstance(clock, SimClock):
            await clock.advance(timedelta(0))
        stopped = clock.event()
        started = asyncio.Event()
        cleaned: list[str] = []

        async def resident() -> None:
            try:
                started.set()
                await stopped.wait()
            finally:
                if cleanup_io:
                    await asyncio.sleep(IO_DELAY)
                else:
                    await clock.sleep_until(at(1))
                cleaned.append("resident")

        task = clock.spawn(resident(), name="resident-cleanup")
        await started.wait()
        if cleanup_io:
            await clock.close()
        else:
            with pytest.raises(RuntimeError, match="resident-cleanup.*sleep_until"):
                await clock.close()
            if mode == "real":
                assert any("resident-cleanup" in record.getMessage() for record in caplog.records)
        assert task.done()
        assert cleaned == (["resident"] if cleanup_io else [])

    await asyncio.wait_for(scenario(), timeout=0.5)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["real", "sim"])
async def test_clock_close_retry_waits_without_interrupting_cleanup(mode: str) -> None:
    async def scenario() -> None:
        clock = RealClock() if mode == "real" else SimClock(START, idle_timeout=0.03)
        if isinstance(clock, SimClock):
            await clock.advance(timedelta(0))
        stop = clock.event()
        started = asyncio.Event()
        cleaning = asyncio.Event()
        release = asyncio.Event()
        cleaned = asyncio.Event()

        async def resident() -> None:
            try:
                started.set()
                await stop.wait()
            finally:
                cleaning.set()
                await release.wait()
                cleaned.set()

        async def finish_cleanup() -> None:
            await asyncio.sleep(0)
            release.set()

        task = clock.spawn(resident(), name="resident-retry")
        await started.wait()
        with pytest.raises(TimeoutError, match="resident-retry"):
            if isinstance(clock, SimClock):
                await clock.close()
            else:
                await clock.close(timeout=0.01)
        assert cleaning.is_set()
        assert not cleaned.is_set()
        finisher = asyncio.create_task(finish_cleanup())
        try:
            await clock.close()
            assert task.done()
            assert cleaned.is_set()
        finally:
            await finisher

    await asyncio.wait_for(scenario(), timeout=0.5)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["real", "sim", "sim without advance watchdog"])
async def test_clock_close_times_out_with_name_of_unfinished_participant(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(clock_module, "_DEFAULT_CLOSE_TIMEOUT", 0.01)

    async def scenario() -> None:
        clock = (
            RealClock()
            if mode == "real"
            else SimClock(START, idle_timeout=0.01 if mode == "sim" else None)
        )
        if isinstance(clock, SimClock):
            await clock.advance(timedelta(0))
        parked = clock.event()
        started = asyncio.Event()
        release = asyncio.Event()
        finished = asyncio.Event()

        async def resident() -> None:
            try:
                started.set()
                await parked.wait()
            finally:
                await release.wait()
                finished.set()

        task = clock.spawn(resident(), name="unfinished-cleanup")
        await started.wait()
        try:
            with pytest.raises(TimeoutError, match="unfinished-cleanup"):
                if isinstance(clock, SimClock):
                    await clock.close()
                else:
                    await clock.close(timeout=0.01)
            assert not task.done()
        finally:
            release.set()
            await finished.wait()
            await clock.close()

    await asyncio.wait_for(scenario(), timeout=0.5)


@pytest.mark.asyncio
async def test_real_clock_logs_failure_if_awakened_joiner_is_cancelled(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = RealClock()
    release = clock.event()
    joining = asyncio.Event()
    loop = asyncio.get_running_loop()

    def schedule_joiner_cancellation() -> None:
        # The completion callback wakes the joiner between these two callback turns.
        loop.call_soon(waiter.cancel)

    async def fail() -> None:
        await release.wait()
        loop.call_soon(schedule_joiner_cancellation)
        raise ValueError("unread failure")

    async def observe() -> None:
        joining.set()
        await task.join()

    task = clock.spawn(fail(), name="failed-child")
    waiter = clock.spawn(observe(), name="cancelled-awakened-joiner")
    try:
        await joining.wait()
        release.set()
        with pytest.raises(TaskCancelled):
            await waiter.join()
        failures = [record for record in caplog.records if "failed-child" in record.getMessage()]
        assert len(failures) == 1
        assert failures[0].exc_info is not None
        assert str(failures[0].exc_info[1]) == "unread failure"
    finally:
        await clock.close()
    assert sum("failed-child" in record.getMessage() for record in caplog.records) == 1
