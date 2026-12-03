"""World time and explicit task handoff for asynchronous application code."""

from __future__ import annotations

from asyncio import (
    CancelledError,
    Event,
    Future,
    Task,
    current_task,
    get_running_loop,
    shield,
    sleep,
    timeout,
    wait,
    wrap_future,
)
from collections import deque
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator
from concurrent.futures import Future as ConcurrentFuture
from concurrent.futures import ThreadPoolExecutor
from contextlib import (
    AbstractAsyncContextManager,
    AbstractContextManager,
    asynccontextmanager,
    contextmanager,
)
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from heapq import heappop, heappush
from itertools import count
from logging import getLogger
from threading import Lock, Thread, get_ident
from types import TracebackType
from typing import Protocol, Self, cast
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Shanghai")
_logger = getLogger(__name__)
_DEFAULT_CLOSE_TIMEOUT = 10.0
_blocking_worker_ids: set[int] = set()
_blocking_worker_owners: dict[int, int] = {}
_blocking_worker_ids_lock = Lock()


def _check_worker_access(operation: str) -> None:
    with _blocking_worker_ids_lock:
        active = get_ident() in _blocking_worker_ids
    if active:
        raise RuntimeError(f"run_blocking 工作线程不能调用时钟操作 {operation}。")


@dataclass(slots=True)
class _BlockingWorker:
    ident: int | None = None

    def register(self) -> None:
        ident = get_ident()
        with _blocking_worker_ids_lock:
            self.ident = ident
            _blocking_worker_ids.add(ident)
            _blocking_worker_owners[ident] = id(self)

    def unregister(self) -> None:
        # Thread-local finalizers can call clock APIs until the worker has actually exited.
        with _blocking_worker_ids_lock:
            ident = self.ident
            # Another worker can reuse the native ID before the original drain runs here.
            if ident is not None and _blocking_worker_owners.get(ident) == id(self):
                del _blocking_worker_owners[ident]
                _blocking_worker_ids.remove(ident)


class TaskCancelled(Exception):
    """The task represented by a handle was cancelled."""


class _DefaultTimeout:
    pass


_DEFAULT_TIMEOUT = _DefaultTimeout()


def _to_utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("时间必须带时区")
    return value.astimezone(UTC)


def _caller() -> Task[object] | None:
    try:
        return current_task()
    except RuntimeError:
        return None


@dataclass(eq=False, slots=True)
class _Waiter[T]:
    owner: Task[object]
    future: Future[T]

    @property
    def delivered(self) -> bool:
        return self.future.done() and not self.future.cancelled()


class Clock(Protocol):
    def now(self) -> datetime: ...

    def spawn[T](self, coro: Coroutine[object, object, T], *, name: str) -> TaskHandle[T]: ...

    async def sleep_until(self, when: datetime) -> None: ...

    def timeout_at(self, when: datetime) -> AbstractAsyncContextManager[None]: ...

    def event(self) -> ClockEvent: ...

    def semaphore(self, n: int) -> ClockSemaphore: ...

    def lock(self) -> ClockSemaphore: ...

    def queue[T](self) -> ClockQueue[T]: ...

    def no_park(self, reason: str) -> AbstractContextManager[None]: ...

    async def run_blocking[**P, T](
        self, function: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> T:
        """Run synchronous work without parking the participant."""
        ...

    async def close(self) -> None: ...


class TaskHandle[T]:
    """A participant's result and cancellation operations."""

    def __init__(self, clock: _ClockBase, task: Task[T], name: str) -> None:
        self._clock = clock
        self.__task = task
        self._joiners: list[_Waiter[None]] = []
        self._observed = False
        self.name = name

    def done(self) -> bool:
        _check_worker_access("task.done")
        return self.__task.done()

    def cancel(self) -> bool:
        self._clock._check_signal("cancel")
        if self.__task is _caller():
            raise RuntimeError("参与者不能取消自己。要结束自己，用 return 或 raise。")
        return self._clock._cancel(self.__task)

    async def join(self) -> T:
        owner = self._clock._waiting_task("join")
        if owner is self.__task:
            raise RuntimeError("参与者不能 join 自己")
        if not self.done():
            waiter = _Waiter[None](owner, get_running_loop().create_future())
            self._joiners.append(waiter)
            try:
                await self._clock._wait(waiter)
                return self.result()
            finally:
                self._joiners.remove(waiter)
                if not self._joiners:
                    self._clock._joiners_drained(self.__task)
        return self.result()

    def _check_result(self) -> None:
        if not self.done():
            raise RuntimeError(f"任务 {self.name} 尚未结束")
        self._observed = True
        self._clock._observe(self.__task)
        if self.__task.cancelled():
            raise TaskCancelled(self.name)

    def result(self) -> T:
        self._check_result()
        return self.__task.result()

    def exception(self) -> BaseException | None:
        self._check_result()
        return self.__task.exception()

    def _wake_joiners(self) -> bool:
        woken = False
        for waiter in self._joiners:
            if self._clock._wake(waiter, None):
                woken = True
        return woken


class _ClockBase:
    def __init__(self) -> None:
        self._tasks: set[Task[object]] = set()
        self._unobserved: dict[Task[object], BaseException] = {}
        self._no_park: dict[Task[object], list[str]] = {}
        self._close_wait_errors: dict[Task[object], RuntimeError] = {}
        self._closed = False

    def now(self) -> datetime:
        raise NotImplementedError

    def spawn[T](self, coro: Coroutine[object, object, T], *, name: str) -> TaskHandle[T]:
        try:
            self._check_signal("spawn")
            if self._closed:
                raise RuntimeError("时钟已经关闭，不能创建任务")
            loop = get_running_loop()
        except RuntimeError:
            coro.close()
            raise

        started = False

        async def run() -> T:
            nonlocal started
            started = True
            return await coro

        # Defer execution so even an eager task factory cannot run before registration.
        task = Task(run(), loop=loop, name=name, eager_start=False)
        handle = TaskHandle(self, task, name)
        self._tasks.add(task)
        self._activate(task)

        def finished(done: Task[T]) -> None:
            if not started:
                coro.close()
            joined = handle._wake_joiners()
            if (
                not done.cancelled()
                and (error := done.exception()) is not None
                and not handle._observed
            ):
                self._report_failure(done, error, joined)
            self._tasks.remove(done)
            self._park(done)

        task.add_done_callback(finished)
        return handle

    def _check_signal(self, operation: str) -> None:
        _check_worker_access(operation)

    def _activate(self, task: Task[object]) -> None:
        pass

    def _park(self, task: Task[object]) -> None:
        pass

    def _observe(self, task: Task[object]) -> None:
        self._unobserved.pop(task, None)

    def _joiners_drained(self, task: Task[object]) -> None:
        pass

    def _report_failure(self, task: Task[object], error: BaseException, joined: bool) -> None:
        self._unobserved[task] = error

    def _cancel(self, task: Task[object]) -> bool:
        if task.done():
            return False
        self._activate(task)
        return task.cancel()

    def _participant(self, operation: str) -> Task[object]:
        _check_worker_access(operation)
        task = _caller()
        if task is None:
            raise RuntimeError(f"{operation} 只能在 asyncio 任务里调用")
        return task

    def _waiting_task(self, operation: str) -> Task[object]:
        _check_worker_access(operation)
        if self._closed:
            caller = _caller()
            name = caller.get_name() if caller is not None else "事件循环回调"
            error = RuntimeError(f"时钟正在关闭，任务 {name} 不能进入等待点 {operation}。")
            if caller is not None and caller in self._tasks:
                self._close_wait_errors.setdefault(caller, error)
            raise error
        task = self._participant(operation)
        reasons = self._no_park.get(task)
        if reasons:
            raise RuntimeError(f"no_park({reasons[-1]}) 中不能进入等待点 {operation}")
        return task

    def _blocking_participant(self) -> Task[object]:
        task = self._waiting_task("run_blocking")
        if task not in self._tasks:
            raise RuntimeError(f"任务 {task.get_name()} 不是参与者，不能调用 run_blocking。")
        return task

    @contextmanager
    def no_park(self, reason: str) -> Iterator[None]:
        owner = self._participant("no_park")
        reasons = self._no_park.setdefault(owner, [])
        reasons.append(reason)
        try:
            yield
        finally:
            reasons.pop()
            if not reasons:
                del self._no_park[owner]

    async def _wait[T](self, waiter: _Waiter[T]) -> T:
        self._park(waiter.owner)
        try:
            return await waiter.future
        finally:
            self._activate(waiter.owner)

    def _wake[T](self, waiter: _Waiter[T], value: T) -> bool:
        if waiter.future.done():
            return False
        self._activate(waiter.owner)
        waiter.future.set_result(value)
        return True

    def _set_deadline(self, when: datetime, action: Callable[[], None]) -> Callable[[], object]:
        raise NotImplementedError

    @asynccontextmanager
    async def timeout_at(self, when: datetime) -> AsyncIterator[None]:
        owner = self._waiting_task("timeout_at")
        deadline = _to_utc(when)
        if deadline <= self.now():
            raise TimeoutError

        active = True
        fired = False
        previous_cancels = owner.cancelling()

        def expire() -> None:
            nonlocal fired
            if active:
                fired = self._cancel(owner)

        disarm = self._set_deadline(deadline, expire)
        try:
            yield
        except CancelledError:
            if fired and owner.cancelling() <= previous_cancels + 1:
                raise TimeoutError from None
            raise
        else:
            own_cancellation = fired and owner.cancelling() <= previous_cancels + 1
            if own_cancellation:
                raise TimeoutError
        finally:
            active = False
            disarm()
            if fired:
                owner.uncancel()

    def event(self) -> ClockEvent:
        _check_worker_access("event")
        return ClockEvent(self)

    def semaphore(self, n: int) -> ClockSemaphore:
        _check_worker_access("semaphore")
        return ClockSemaphore(self, n)

    def lock(self) -> ClockSemaphore:
        return self.semaphore(1)

    def queue[T](self) -> ClockQueue[T]:
        _check_worker_access("queue")
        return ClockQueue(self)

    async def _close_tasks(self, limit: float | None) -> None:
        if _caller() in self._tasks:
            raise RuntimeError("参与者不能关闭自己的时钟")
        tasks = tuple(self._tasks)
        if not self._closed:
            self._closed = True
            for task in tasks:
                self._cancel(task)
        if tasks:
            _, pending = await wait(tasks, timeout=limit)
            if pending:
                names = "、".join(sorted(task.get_name() for task in pending))
                raise TimeoutError(f"关闭时钟超时，仍未结束的任务：{names}。")

    def _raise_close_failures(self, failures: list[BaseException], message: str) -> None:
        for error in self._close_wait_errors.values():
            if not any(error is failure for failure in failures):
                failures.append(error)
        self._close_wait_errors.clear()
        if len(failures) == 1:
            raise failures[0]
        if failures:
            raise BaseExceptionGroup(message, failures)


class RealClock(_ClockBase):
    def __init__(
        self,
        *,
        time_source: Callable[[], datetime] | None = None,
        max_sleep: float = 30,
    ) -> None:
        super().__init__()
        if not 0 < max_sleep <= 30:
            raise ValueError("每段睡眠必须大于 0 秒且最多 30 秒")
        self._time_source = time_source
        self._max_sleep = max_sleep
        self._blocking_executor: ThreadPoolExecutor | None = None
        self._blocking_worker = _BlockingWorker()
        self._blocking_shutdown: ConcurrentFuture[None] | None = None
        self._blocking_cancellations: dict[Task[object], Callable[[], bool]] = {}

    async def run_blocking[**P, T](
        self, function: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> T:
        owner = self._blocking_participant()
        if self._blocking_executor is None:
            self._blocking_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="human-clock",
                initializer=self._blocking_worker.register,
            )
        job = self._blocking_executor.submit(function, *args, **kwargs)
        future = wrap_future(job)
        future.add_done_callback(self._observe_blocking_failure)
        self._blocking_cancellations[owner] = job.cancel
        try:
            return await shield(future)
        except CancelledError:
            # A running function cannot be stopped. Keep tracking it for close().
            job.cancel()
            raise
        finally:
            del self._blocking_cancellations[owner]

    def _cancel(self, task: Task[object]) -> bool:
        if (cancel_job := self._blocking_cancellations.get(task)) is not None:
            cancel_job()
        return super()._cancel(task)

    @staticmethod
    def _observe_blocking_failure[T](future: Future[T]) -> None:
        if not future.cancelled():
            future.exception()  # Retrieve errors even if the participant was cancelled.

    def _start_blocking_shutdown(self) -> ConcurrentFuture[None] | None:
        executor = self._blocking_executor
        if executor is None or self._blocking_shutdown is not None:
            return self._blocking_shutdown
        completion: ConcurrentFuture[None] = ConcurrentFuture()
        completion.set_running_or_notify_cancel()
        worker = self._blocking_worker

        def drain() -> None:
            try:
                executor.shutdown(wait=True, cancel_futures=True)
                worker.unregister()
            except BaseException as error:
                completion.set_exception(error)
            else:
                completion.set_result(None)

        Thread(target=drain, name="human-clock-shutdown", daemon=True).start()
        self._blocking_shutdown = completion
        return completion

    def _report_failure(self, task: Task[object], error: BaseException, joined: bool) -> None:
        super()._report_failure(task, error, joined)
        if not joined:
            self._joiners_drained(task)

    def _joiners_drained(self, task: Task[object]) -> None:
        if (error := self._unobserved.pop(task, None)) is not None:
            _logger.error("参与者 %s 异常结束", task.get_name(), exc_info=error)

    async def close(self, timeout: float = _DEFAULT_CLOSE_TIMEOUT) -> None:
        _check_worker_access("close")
        if _caller() in self._tasks:
            raise RuntimeError("参与者不能关闭自己的时钟")
        if not 0 <= timeout < float("inf"):
            raise ValueError("关闭时限必须是有限非负数")
        loop = get_running_loop()
        deadline = loop.time() + timeout
        try:
            await self._close_tasks(max(0.0, deadline - loop.time()))
        finally:
            completion = self._start_blocking_shutdown()
            for task in tuple(self._unobserved):
                self._joiners_drained(task)
        if completion is not None:
            joined = wrap_future(completion)
            joined.add_done_callback(self._observe_blocking_failure)
            try:
                _, pending = await wait((joined,), timeout=max(0.0, deadline - loop.time()))
                if pending:
                    raise TimeoutError("关闭时钟超时，run_blocking 工作线程仍在执行。")
                joined.result()
            finally:
                joined.cancel()
        self._raise_close_failures([], "真实时钟收尾失败")

    def now(self) -> datetime:
        _check_worker_access("now")
        if self._time_source is None:
            return datetime.now(TZ)
        return _to_utc(self._time_source()).astimezone(TZ)

    async def sleep_until(self, when: datetime) -> None:
        self._waiting_task("sleep_until")
        await self._sleep(_to_utc(when))

    async def _sleep(self, deadline: datetime) -> None:
        while (remaining := (deadline - self.now()).total_seconds()) > 0:
            await sleep(min(remaining, self._max_sleep))

    def _set_deadline(self, when: datetime, action: Callable[[], None]) -> Callable[[], object]:
        async def alarm() -> None:
            await self._sleep(when)
            action()

        return Task(alarm(), loop=get_running_loop(), eager_start=False).cancel


@dataclass(order=True, slots=True)
class _Timer:
    when: datetime
    priority: int
    order: int
    action: Callable[[], None] | None = field(compare=False)

    def cancel(self) -> None:
        self.action = None


class SimClock(_ClockBase):
    """Advance only when registered participants have parked or finished.

    The first call to advance, advance_to or close claims the current task as
    driver. Use advance(timedelta(0)) before initial driver-side spawn or input.
    Only clock waits park a participant; throughout real I/O it remains busy.
    """

    def __init__(self, start: datetime, *, idle_timeout: float | None = 10) -> None:
        super().__init__()
        self._now = _to_utc(start)
        self._idle_timeout = self._validate_timeout(idle_timeout)
        self._busy: set[Task[object]] = set()
        self._idle = Event()
        self._idle.set()
        self._timers: list[_Timer] = []
        self._order = count()
        self._driver: Task[object] | None = None
        self._violation: str | None = None

    def now(self) -> datetime:
        _check_worker_access("now")
        return self._now.astimezone(TZ)

    async def run_blocking[**P, T](
        self, function: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> T:
        """Execute quick, deterministic work inline without advancing world time."""
        self._blocking_participant()
        return function(*args, **kwargs)

    def _participant(self, operation: str) -> Task[object]:
        _check_worker_access(operation)
        task = _caller()
        if task is None or task not in self._tasks:
            name = task.get_name() if task is not None else "事件循环回调"
            raise RuntimeError(
                f"任务 {name} 不是参与者，不能调用 {operation}。"
                "测试代码请用 advance，业务任务请用 spawn。"
            )
        return task

    def _check_signal(self, operation: str) -> None:
        super()._check_signal(operation)
        task = _caller()
        if task is not None and (task is self._driver or task in self._tasks):
            return
        name = task.get_name() if task is not None else "事件循环回调"
        message = f"任务 {name} 既不是参与者也不是驱动方，不能调用 {operation}"
        if self._violation is None:
            self._violation = message
        self._idle.set()
        raise RuntimeError(message)

    def _claim_driver(self, operation: str) -> None:
        task = super()._participant(operation)
        if task in self._tasks:
            raise RuntimeError(f"参与者不能调用 {operation} 推进或关闭时钟")
        if self._driver is None:
            self._driver = task
        elif task is not self._driver:
            raise RuntimeError(f"只有时钟驱动方才能调用 {operation}")

    def _activate(self, task: Task[object]) -> None:
        self._busy.add(task)
        self._idle.clear()

    def _park(self, task: Task[object]) -> None:
        self._busy.discard(task)
        if not self._busy:
            self._idle.set()

    def _schedule(self, when: datetime, priority: int, action: Callable[[], None]) -> _Timer:
        timer = _Timer(when, priority, next(self._order), action)
        heappush(self._timers, timer)
        return timer

    async def sleep_until(self, when: datetime) -> None:
        owner = self._waiting_task("sleep_until")
        deadline = _to_utc(when)
        if deadline <= self._now:
            return
        waiter = _Waiter[None](owner, get_running_loop().create_future())

        def wake() -> None:
            self._wake(waiter, None)

        alarm = self._schedule(deadline, 1, wake)
        try:
            await self._wait(waiter)
        finally:
            alarm.cancel()

    def _set_deadline(self, when: datetime, action: Callable[[], None]) -> Callable[[], None]:
        return self._schedule(when, 0, action).cancel

    @staticmethod
    def _validate_timeout(value: float | None) -> float | None:
        if value is not None and not 0 < value < float("inf"):
            raise ValueError("看门狗时限必须是有限正数或 None")
        return value

    async def _settle(self, limit: float | None) -> None:
        try:
            async with timeout(limit):
                while True:
                    if self._violation is not None:
                        raise RuntimeError(self._violation)
                    if not self._busy:
                        return
                    await self._idle.wait()
        except TimeoutError:
            details = "；".join(sorted(_describe(task) for task in self._busy))
            raise TimeoutError(f"模拟世界没有安静下来，仍在忙：{details}") from None

    async def advance(
        self, delta: timedelta, *, idle_timeout: float | None | _DefaultTimeout = _DEFAULT_TIMEOUT
    ) -> None:
        await self.advance_to(self._now + delta, idle_timeout=idle_timeout)

    async def advance_to(
        self, when: datetime, *, idle_timeout: float | None | _DefaultTimeout = _DEFAULT_TIMEOUT
    ) -> None:
        self._claim_driver("advance")
        if self._closed:
            raise RuntimeError("时钟已经关闭")
        target = _to_utc(when)
        if target < self._now:
            raise ValueError("模拟时钟不能往回拨")
        limit = (
            self._idle_timeout
            if idle_timeout is _DEFAULT_TIMEOUT
            else self._validate_timeout(cast(float | None, idle_timeout))
        )
        await self._settle(limit)
        while self._timers and self._timers[0].when <= target:
            first = heappop(self._timers)
            if first.action is None:
                continue
            self._now = first.when
            first.action()
            while self._timers and self._timers[0].when == self._now:
                timer = heappop(self._timers)
                if timer.action is not None:
                    timer.action()
            await self._settle(limit)
        self._now = target
        await self._settle(limit)

    async def close(self) -> None:
        self._claim_driver("close")
        await self._close_tasks(self._idle_timeout or _DEFAULT_CLOSE_TIMEOUT)
        self._timers.clear()
        failures = list(self._unobserved.values())
        self._unobserved.clear()
        if self._violation is not None:
            failures.insert(0, RuntimeError(self._violation))
        self._raise_close_failures(failures, "模拟时钟收尾失败")


def _describe(task: Task[object]) -> str:
    coroutine = task.get_coro()
    location = "尚未运行或即将恢复"
    while coroutine is not None:
        frame = getattr(coroutine, "cr_frame", None)
        if frame is None:
            break
        location = f"{frame.f_code.co_filename}:{frame.f_lineno}（{frame.f_code.co_qualname}）"
        coroutine = getattr(coroutine, "cr_await", None)
    return f"{task.get_name()} 停在 {location}"


class ClockEvent:
    def __init__(self, clock: _ClockBase) -> None:
        self._clock = clock
        self._set = False
        self._waiters: list[_Waiter[None]] = []

    def is_set(self) -> bool:
        _check_worker_access("event.is_set")
        return self._set

    def set(self) -> None:
        self._clock._check_signal("event.set")
        self._set = True
        for waiter in self._waiters:
            self._clock._wake(waiter, None)
        self._waiters.clear()

    async def wait(self) -> None:
        owner = self._clock._waiting_task("event.wait")
        if self._set:
            return
        waiter = _Waiter[None](owner, get_running_loop().create_future())
        self._waiters.append(waiter)
        try:
            await self._clock._wait(waiter)
        finally:
            if waiter in self._waiters:
                self._waiters.remove(waiter)


class ClockSemaphore:
    def __init__(self, clock: _ClockBase, n: int) -> None:
        if n < 0:
            raise ValueError("名额数不能小于 0")
        self._clock = clock
        self._available = n
        self._waiters: deque[_Waiter[None]] = deque()

    async def acquire(self) -> None:
        owner = self._clock._waiting_task("semaphore.acquire")
        if self._available and not self._waiters:
            self._available -= 1
            return
        waiter = _Waiter[None](owner, get_running_loop().create_future())
        self._waiters.append(waiter)
        try:
            await self._clock._wait(waiter)
        except CancelledError:
            if waiter.delivered:
                self._release()
            elif waiter in self._waiters:
                self._waiters.remove(waiter)
            raise

    def release(self) -> None:
        self._clock._check_signal("semaphore.release")
        self._release()

    def _release(self) -> None:
        while self._waiters:
            if self._clock._wake(self._waiters.popleft(), None):
                return
        self._available += 1

    async def __aenter__(self) -> Self:
        await self.acquire()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.release()


class ClockQueue[T]:
    def __init__(self, clock: _ClockBase) -> None:
        self._clock = clock
        self._items: deque[T] = deque()
        self._waiters: deque[_Waiter[T]] = deque()
        self._handoff = False

    def put(self, item: T) -> None:
        self._clock._check_signal("queue.put")
        self._items.append(item)
        self._deliver()

    async def get(self) -> T:
        owner = self._clock._waiting_task("queue.get")
        if self._items and not self._handoff and not self._waiters:
            return self._items.popleft()
        waiter = _Waiter[T](owner, get_running_loop().create_future())
        self._waiters.append(waiter)
        try:
            return await self._clock._wait(waiter)
        except CancelledError:
            if waiter.delivered:
                self._items.appendleft(waiter.future.result())
            elif waiter in self._waiters:
                self._waiters.remove(waiter)
            raise
        finally:
            if waiter.delivered:
                self._handoff = False
                self._deliver()

    def _deliver(self) -> None:
        # Commit one handoff at a time, so a cancelled first item cannot be overtaken.
        if not self._items or self._handoff:
            return
        while self._waiters:
            if self._clock._wake(self._waiters.popleft(), self._items[0]):
                self._items.popleft()
                self._handoff = True
                return
