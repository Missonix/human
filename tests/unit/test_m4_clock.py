import asyncio
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta
from threading import Event, get_ident, local

import pytest

from human.core import clock as clock_module
from human.core.clock import TZ, RealClock, SimClock, TaskCancelled

_START = datetime(2026, 12, 1, 8, tzinfo=TZ)


@pytest.mark.parametrize("simulated", [False, True])
@pytest.mark.asyncio
async def test_run_blocking_checks_participant_and_no_park_before_calling(simulated: bool) -> None:
    clock = SimClock(_START) if simulated else RealClock()
    if isinstance(clock, SimClock):
        await clock.advance(timedelta(0))
    calling_thread = get_ident()
    worked: list[int] = []
    finished = asyncio.Event()

    def work(value: int, *, modulus: int) -> int:
        worked.append(get_ident())
        return value % modulus

    async def participate() -> int:
        try:
            with (
                clock.no_park("测试事务"),
                pytest.raises(RuntimeError, match="no_park.*run_blocking"),
            ):
                await clock.run_blocking(work, 0, modulus=1)
            before = clock.now()
            result = await clock.run_blocking(work, 49, modulus=9)
            if simulated:
                assert clock.now() == before
            return result
        finally:
            finished.set()

    try:
        with pytest.raises(RuntimeError, match="不是参与者.*run_blocking"):
            await clock.run_blocking(work, 0, modulus=1)
        participant = clock.spawn(participate(), name="blocking-participant")
        if isinstance(clock, SimClock):
            await clock.advance(timedelta(minutes=1))
        await asyncio.wait_for(finished.wait(), timeout=2)
        assert participant.result() == 4
        assert len(worked) == 1
        assert (worked[0] == calling_thread) is simulated
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_real_clock_cancels_queued_work_and_discards_running_failure() -> None:
    clock = RealClock()
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    submitted = asyncio.Event()
    tail_submitted = asyncio.Event()
    tail_ran = Event()
    tail_finished = asyncio.Event()
    release = Event()
    ran = Event()

    def slow_failure() -> None:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=3)
        raise ValueError("cancelled participant never sees this")

    async def queued_work() -> None:
        submitted.set()
        await clock.run_blocking(ran.set)

    async def tail_work() -> None:
        tail_submitted.set()
        try:
            await clock.run_blocking(tail_ran.set)
        finally:
            tail_finished.set()

    running = clock.spawn(clock.run_blocking(slow_failure), name="running-blocking")
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        queued = clock.spawn(queued_work(), name="queued-blocking")
        await asyncio.wait_for(submitted.wait(), timeout=2)
        tail = clock.spawn(tail_work(), name="tail-blocking")
        await asyncio.wait_for(tail_submitted.wait(), timeout=2)
        assert queued.cancel()
        assert running.cancel()
        release.set()
        # Let the worker empty its queue before asyncio can resume either cancelled task.
        assert tail_ran.wait(timeout=2)
        assert not ran.is_set()
        await asyncio.wait_for(tail_finished.wait(), timeout=2)
        tail.result()
        with pytest.raises(TaskCancelled):
            running.result()
        with pytest.raises(TaskCancelled):
            queued.result()
        assert not ran.is_set()
    finally:
        release.set()
        await clock.close()
    assert not ran.is_set()


@pytest.mark.asyncio
async def test_real_clock_close_drains_waiting_work_after_canceling_its_participant() -> None:
    clock = RealClock()
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = Event()
    worker_finished = Event()
    cancelled = asyncio.Event()
    received: list[int] = []

    def slow_result() -> int:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=3)
        worker_finished.set()
        return 7

    async def participant() -> None:
        try:
            received.append(await clock.run_blocking(slow_result))
        finally:
            cancelled.set()

    task = clock.spawn(participant(), name="blocked-for-close")
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        with pytest.raises(TimeoutError, match="run_blocking.*工作线程"):
            await clock.close(timeout=0.01)
        assert cancelled.is_set()
        closing = asyncio.create_task(clock.close(timeout=1))
        await asyncio.sleep(0)
        assert not closing.done()
        assert not worker_finished.is_set()
        release.set()
        await closing
        assert worker_finished.is_set()
        with pytest.raises(TaskCancelled):
            task.result()
        assert received == []
    finally:
        release.set()
        await clock.close()


@pytest.mark.asyncio
async def test_real_clock_close_counts_thread_teardown_in_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    callbacks: list[Future[int]] = []

    class CapturingExecutor(ThreadPoolExecutor):
        def submit(self, fn: Callable[[], int], /) -> Future[int]:
            future = super().submit(fn)
            callbacks.append(future)
            return future

    monkeypatch.setattr(clock_module, "ThreadPoolExecutor", CapturingExecutor)
    clock = RealClock()
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    participant_finished = asyncio.Event()
    release_work = Event()
    release_teardown = Event()
    teardown_blocked = asyncio.Event()

    def work() -> int:
        loop.call_soon_threadsafe(started.set)
        assert release_work.wait(timeout=2)
        return 7

    def finish_on_worker(_: Future[int]) -> None:
        loop.call_soon_threadsafe(teardown_blocked.set)
        release_teardown.wait(timeout=2)

    async def participant() -> int:
        try:
            return await clock.run_blocking(work)
        finally:
            participant_finished.set()

    task = clock.spawn(participant(), name="worker-exit")
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        # The result reaches the event loop before this second callback holds the worker open.
        callbacks[0].add_done_callback(finish_on_worker)
        release_work.set()
        await asyncio.wait_for(teardown_blocked.wait(), timeout=2)
        await asyncio.wait_for(participant_finished.wait(), timeout=2)
        assert task.result() == 7
        with pytest.raises(TimeoutError, match="run_blocking.*工作线程"):
            await clock.close(timeout=0.01)
        release_teardown.set()
        await clock.close(timeout=1)
    finally:
        release_work.set()
        release_teardown.set()
        await clock.close()


@pytest.mark.asyncio
async def test_real_clock_worker_cannot_signal_or_read_clock_after_close_times_out() -> None:
    clock = RealClock()
    simulated = SimClock(_START)
    await simulated.advance(timedelta(0))
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = Event()
    event = clock.event()
    sim_event = simulated.event()
    queue = clock.queue()
    semaphore = clock.semaphore(0)
    blocked: list[str] = []

    def try_clock_operations() -> None:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=2)
        operations = (
            ("event.set", event.set),
            ("event.set", sim_event.set),
            ("event.is_set", event.is_set),
            ("queue.put", lambda: queue.put("unexpected")),
            ("semaphore.release", semaphore.release),
            ("now", clock.now),
        )
        for name, operation in operations:
            try:
                operation()
            except RuntimeError as error:
                if f"工作线程不能调用时钟操作 {name}" in str(error):
                    blocked.append(name)

    task = clock.spawn(clock.run_blocking(try_clock_operations), name="worker-isolation")
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        with pytest.raises(TimeoutError, match="run_blocking.*工作线程"):
            await clock.close(timeout=0.01)
        release.set()
        await clock.close(timeout=1)
        with pytest.raises(TaskCancelled):
            task.result()
        assert blocked == [
            "event.set",
            "event.set",
            "event.is_set",
            "queue.put",
            "semaphore.release",
            "now",
        ]
        assert not event.is_set() and not sim_event.is_set()
    finally:
        release.set()
        await clock.close()
        await simulated.close()


def test_real_clock_reclose_can_drain_after_the_first_event_loop_exits() -> None:
    clock = RealClock()
    release = Event()

    async def start_and_time_out() -> None:
        started = asyncio.Event()
        loop = asyncio.get_running_loop()

        def work() -> None:
            loop.call_soon_threadsafe(started.set)
            assert release.wait(timeout=3)

        clock.spawn(clock.run_blocking(work), name="cross-loop-teardown")
        await asyncio.wait_for(started.wait(), timeout=2)
        with pytest.raises(TimeoutError, match="run_blocking.*工作线程"):
            await clock.close(timeout=0.01)

    try:
        asyncio.run(start_and_time_out())
        with pytest.raises(TimeoutError, match="run_blocking.*工作线程"):
            asyncio.run(clock.close(timeout=0.01))
    finally:
        release.set()
        asyncio.run(clock.close(timeout=1))


@pytest.mark.asyncio
async def test_real_clock_worker_cannot_signal_from_thread_local_finalizer() -> None:
    clock = RealClock()
    event = clock.event()
    worker_resources = local()
    attempts: list[str] = []
    participant_finished = asyncio.Event()

    class WorkerResource:
        def __del__(self) -> None:
            try:
                event.set()
            except RuntimeError as error:
                attempts.append(str(error))
            else:
                attempts.append("event.set succeeded")

    def keep_until_worker_exits() -> None:
        worker_resources.resource = WorkerResource()

    async def participant() -> None:
        try:
            await clock.run_blocking(keep_until_worker_exits)
        finally:
            participant_finished.set()

    task = clock.spawn(participant(), name="thread-local-resource")
    try:
        await asyncio.wait_for(participant_finished.wait(), timeout=2)
        task.result()
        assert attempts == []
    finally:
        await clock.close()
    assert attempts == ["run_blocking 工作线程不能调用时钟操作 event.set。"]
    assert not event.is_set()
