from __future__ import annotations

from asyncio import (
    AbstractEventLoop,
    Future,
    Lock,
    Task,
    TaskGroup,
    create_task,
    current_task,
    get_running_loop,
    sleep,
    timeout,
)
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from contextvars import Context
from datetime import UTC, datetime, timedelta
from heapq import heappop, heappush
from itertools import count
from types import FrameType
from typing import TYPE_CHECKING, Protocol, Self, cast
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Shanghai")

if TYPE_CHECKING:
    from asyncio import _CoroutineLike


class _DefaultTimeout:
    pass


_DEFAULT_TIMEOUT = _DefaultTimeout()
_IDLE_POLL_INTERVAL = 0.001


def _to_utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("时间必须带时区")
    return value.astimezone(UTC)


class Clock(Protocol):
    def now(self) -> datetime: ...

    async def sleep_until(self, when: datetime) -> None: ...

    def create_task[Result](
        self, coro: Coroutine[object, object, Result], *, name: str | None = None
    ) -> Task[Result]: ...

    def blocked(self) -> AbstractAsyncContextManager[None]: ...


class RealClock:
    def __init__(
        self,
        *,
        time_source: Callable[[], datetime] | None = None,
        max_sleep: float = 30,
    ) -> None:
        if not 0 < max_sleep <= 30:
            raise ValueError("每段睡眠必须大于 0 秒且最多 30 秒")
        self._time_source = time_source
        self._max_sleep = max_sleep

    def now(self) -> datetime:
        if self._time_source is None:
            return datetime.now(TZ)
        return _to_utc(self._time_source()).astimezone(TZ)

    async def sleep_until(self, when: datetime) -> None:
        deadline = _to_utc(when)
        while (remaining := (deadline - _to_utc(self.now())).total_seconds()) > 0:
            await sleep(min(remaining, self._max_sleep))

    create_task = staticmethod(create_task)

    @asynccontextmanager
    async def blocked(self) -> AsyncIterator[None]:
        yield


class SimClock:
    """在同一个 asyncio 事件循环里等待或推进模拟时间。

    用 `async with SimClock(...)` 在模拟任务创建前安装跟踪，并在离开时恢复原任务工厂。
    同一事件循环只应有一个活动的模拟时钟作用域。
    在 CPython 3.12，任务的 `_fut_waiter` 能区分可运行的任务和挂起的任务。挂起在
    时钟或 `blocked()` 上的任务算闲；等待其他任务时，根据整个等待链判断。
    `gather` 的 `_children` 和 TaskGroup 退出协程的 `_on_completed_fut`、`_tasks`
    提供聚合等待所依赖的任务。已就绪的等待、普通 I/O 与循环等待都算忙。
    """

    def __init__(self, start: datetime, *, idle_timeout: float | None = 5) -> None:
        self._now = _to_utc(start)
        self._idle_timeout = self._validate_timeout(idle_timeout)
        self._waiters: list[tuple[datetime, int, Future[None]]] = []
        self._order = count()
        self._advance_lock = Lock()
        self._tasks: set[Future[object]] = set()
        self._sleeping: set[Future[object]] = set()
        self._blocked: set[Task[object]] = set()
        self._controllers: set[Task[object]] = set()
        self._loop: AbstractEventLoop | None = None
        self._restore_factory: Callable[[], None] | None = None

    async def __aenter__(self) -> Self:
        if self._loop is not None:
            raise RuntimeError("模拟时钟已经在事件循环中运行")
        loop = get_running_loop()
        previous = loop.get_task_factory()

        def track_task[Result](
            event_loop: AbstractEventLoop,
            coro: _CoroutineLike[Result],
            /,
            *,
            context: Context | None = None,
        ) -> Future[Result]:
            task: Future[Result]
            if previous is None:
                task = Task(coro, loop=event_loop, context=context)
            elif context is None:
                task = previous(event_loop, coro)
            else:
                # In 3.12 the event loop forwards an explicitly supplied context.
                contextual_factory = cast(Callable[..., Future[Result]], previous)
                task = contextual_factory(event_loop, coro, context=context)
            tracked = cast(Future[object], task)
            self._tasks.add(tracked)
            tracked.add_done_callback(self._tasks.discard)
            return task

        def restore_factory() -> None:
            loop.set_task_factory(previous)

        loop.set_task_factory(track_task)
        self._loop = loop
        self._restore_factory = restore_factory
        return self

    async def __aexit__(self, _type: object, _error: object, _traceback: object) -> None:
        assert self._restore_factory is not None
        self._restore_factory()
        self._restore_factory = None
        self._loop = None

    def now(self) -> datetime:
        return self._now.astimezone(TZ)

    create_task = staticmethod(create_task)

    @asynccontextmanager
    async def blocked(self) -> AsyncIterator[None]:
        """在等待外部输入期间，允许时钟继续推进。"""
        task = current_task()
        if task is None or task in self._blocked:
            yield
            return
        self._blocked.add(task)
        try:
            yield
        finally:
            self._blocked.remove(task)

    async def sleep_until(self, when: datetime) -> None:
        deadline = _to_utc(when)
        if deadline <= self._now:
            return
        waiter = get_running_loop().create_future()
        heappush(self._waiters, (deadline, next(self._order), waiter))
        self._sleeping.add(waiter)
        try:
            await waiter
        finally:
            self._sleeping.remove(waiter)

    def _is_idle(
        self,
        future: Future[object],
        seen: frozenset[Future[object]],
        observed: dict[Future[object], bool],
        owner: Task[object] | None = None,
    ) -> bool:
        observed[future] = ready = future.done()
        if ready or future in seen:
            return False
        if future in self._sleeping or future in self._controllers:
            return True

        seen = seen | {future}
        if isinstance(future, Task):
            waiter = _task_waiter(future)
            return (
                future in self._tasks
                and waiter is not None
                and self._is_idle(waiter, seen, observed, owner=future)
            )

        children: list[Future[object]] | None = getattr(future, "_children", None)
        if children is None and owner is not None:
            children = _taskgroup_children(owner, future)
        if children is None:
            return owner in self._blocked
        for child in children:
            observed[child] = child.done()
        pending = [child for child in children if not observed[child]]
        # The aggregate has work to do once all children finish, even if its callback is pending.
        return bool(pending) and all(self._is_idle(child, seen, observed) for child in pending)

    def _busy_tasks(self, observed: dict[Future[object], bool]) -> list[Future[object]]:
        return [
            task
            for task in self._tasks
            if not task.done() and not self._is_idle(task, frozenset(), observed)
        ]

    @staticmethod
    def _validate_timeout(value: float | None) -> float | None:
        if value is not None and not 0 < value < float("inf"):
            raise ValueError("模拟时钟等待空闲的时限必须为有限正数或 None")
        return value

    async def _wait_until_idle(self, idle_timeout: float | None) -> None:
        previous: dict[Future[object], bool] | None = None
        try:
            async with timeout(idle_timeout):
                while True:
                    await sleep(0)
                    observed: dict[Future[object], bool] = {}
                    if self._busy_tasks(observed):
                        previous = None
                        # asyncio does not notify observers when a task switches waiters.
                        await sleep(_IDLE_POLL_INTERVAL)
                    elif observed == previous:
                        return
                    else:
                        # Completions can cascade through several aggregate callbacks.
                        previous = observed
        except TimeoutError:
            pending = sorted(_describe_wait(task) for task in self._busy_tasks({}))
            if pending:
                raise TimeoutError(
                    f"等待模拟世界安静超时，仍在忙的任务：{', '.join(pending)}"
                ) from None

    async def advance(
        self, delta: timedelta, *, idle_timeout: float | None | _DefaultTimeout = _DEFAULT_TIMEOUT
    ) -> None:
        """等待时钟向前经过 delta，以及所有在此期间到期的等待。"""
        await self._advance_locked(delta, idle_timeout)

    async def advance_to(
        self, when: datetime, *, idle_timeout: float | None | _DefaultTimeout = _DEFAULT_TIMEOUT
    ) -> None:
        """等待时钟到达 when，按顺序恢复到期的任务。"""
        await self._advance_locked(when, idle_timeout)

    async def _advance_locked(
        self, when: datetime | timedelta, idle_timeout: float | None | _DefaultTimeout
    ) -> None:
        if get_running_loop() is not self._loop:
            raise RuntimeError("请在 async with SimClock(...) 内推进模拟时钟")
        limit = (
            self._idle_timeout
            if isinstance(idle_timeout, _DefaultTimeout)
            else self._validate_timeout(idle_timeout)
        )
        controller = current_task()
        assert controller is not None
        self._controllers.add(controller)
        try:
            async with self._advance_lock:
                target = self._now + when if isinstance(when, timedelta) else _to_utc(when)
                await self._advance_to(target, limit)
        finally:
            self._controllers.remove(controller)

    async def _advance_to(self, target: datetime, idle_timeout: float | None) -> None:
        if target < self._now:
            raise ValueError("模拟时钟不能往回拨")
        await self._wait_until_idle(idle_timeout)
        while self._waiters and self._waiters[0][0] <= target:
            deadline, _, waiter = heappop(self._waiters)
            if waiter.done():
                continue
            self._now = deadline
            waiter.set_result(None)
            while self._waiters and self._waiters[0][0] == deadline:
                _, _, waiter = heappop(self._waiters)
                if not waiter.done():
                    waiter.set_result(None)
            await self._wait_until_idle(idle_timeout)
        self._now = target
        await self._wait_until_idle(idle_timeout)


def _task_waiter(task: Task[object]) -> Future[object] | None:
    waiter: Future[object] | None = getattr(task, "_fut_waiter")
    return waiter


def _await_frames(owner: Task[object]) -> Iterator[FrameType]:
    coroutine = owner.get_coro()
    while isinstance(coroutine, Coroutine):
        frame = getattr(coroutine, "cr_frame", None)
        if frame is not None:
            yield frame
        coroutine = getattr(coroutine, "cr_await", None)


def _taskgroup_children(owner: Task[object], waiter: Future[object]) -> list[Future[object]] | None:
    for frame in _await_frames(owner):
        if frame.f_code is TaskGroup.__aexit__.__code__:
            group = frame.f_locals.get("self")
            if isinstance(group, TaskGroup) and getattr(group, "_on_completed_fut", None) is waiter:
                return list(getattr(group, "_tasks"))
    return None


def _describe_wait(task: Future[object]) -> str:
    if not isinstance(task, Task):
        return f"{type(task).__name__}（由事件循环工厂返回）"
    waiter = _task_waiter(task)
    if waiter is None:
        waiting = "可运行"
    elif isinstance(waiter, Task):
        waiting = f"等待任务 {waiter.get_name()}"
    else:
        status = "已就绪" if waiter.done() else "等待"
        waiting = f"{status} {type(waiter).__name__}"
        frames = list(_await_frames(task))
        if frames:
            waiting += f"，{frames[-1].f_code.co_qualname}"
    return f"{task.get_name()}（{waiting}）"
