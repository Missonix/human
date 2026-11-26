from asyncio import (
    Event,
    Future,
    Lock,
    Task,
    create_task,
    current_task,
    get_running_loop,
    sleep,
    timeout,
)
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, datetime, timedelta
from heapq import heappop, heappush
from itertools import count
from typing import Protocol
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Shanghai")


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

    模拟世界里的任务必须用 `clock.create_task` 创建。推进时间的调用方需在这些任务之外。
    用 `clock.blocked()` 标记等待外部输入的区段，常规 I/O 会阻止时钟继续推进。
    """

    def __init__(self, start: datetime, *, idle_timeout: float = 5) -> None:
        if not 0 < idle_timeout < float("inf"):
            raise ValueError("模拟时钟等待空闲的时限必须为有限正数")
        self._now = _to_utc(start)
        self._idle_timeout = idle_timeout
        self._waiters: list[tuple[datetime, int, Future[None]]] = []
        self._order = count()
        self._advance_lock = Lock()
        self._changed = Event()
        self._tasks: set[Task[object]] = set()
        self._sleeping: dict[Task[object], Future[None]] = {}
        self._blocked: set[Task[object]] = set()

    def now(self) -> datetime:
        return self._now.astimezone(TZ)

    def create_task[Result](
        self, coro: Coroutine[object, object, Result], *, name: str | None = None
    ) -> Task[Result]:
        task = create_task(coro, name=name)
        self._tasks.add(task)
        task.add_done_callback(self._task_done)
        self._changed.set()
        return task

    def _task_done(self, task: Task[object]) -> None:
        self._tasks.discard(task)
        self._changed.set()

    @asynccontextmanager
    async def blocked(self) -> AsyncIterator[None]:
        """在等待外部输入期间，允许时钟继续推进。"""
        task = current_task()
        if task is None or task in self._blocked:
            yield
            return
        self._blocked.add(task)
        self._changed.set()
        try:
            yield
        finally:
            self._blocked.remove(task)
            self._changed.set()

    async def sleep_until(self, when: datetime) -> None:
        deadline = _to_utc(when)
        if deadline <= self._now:
            return
        waiter = get_running_loop().create_future()
        heappush(self._waiters, (deadline, next(self._order), waiter))
        task = current_task()
        if task is not None:
            self._sleeping[task] = waiter
            self._changed.set()
        try:
            await waiter
        finally:
            if task is not None:
                del self._sleeping[task]
                self._changed.set()

    def _busy_tasks(self) -> list[Task[object]]:
        return [
            task
            for task in self._tasks
            if not task.done()
            and task not in self._blocked
            and ((waiter := self._sleeping.get(task)) is None or waiter.done())
        ]

    async def _wait_until_idle(self) -> None:
        try:
            async with timeout(self._idle_timeout):
                while self._busy_tasks():
                    self._changed.clear()
                    await self._changed.wait()
        except TimeoutError:
            names = ", ".join(sorted(task.get_name() for task in self._busy_tasks()))
            if names:
                raise TimeoutError(f"等待模拟世界安静超时，仍在忙的任务：{names}") from None

    async def advance(self, delta: timedelta) -> None:
        """等待时钟向前经过 delta，以及所有在此期间到期的等待。"""
        async with self._advance_lock:
            await self._advance_to(self._now + delta)

    async def advance_to(self, when: datetime) -> None:
        """等待时钟到达 when，按顺序恢复到期的任务。"""
        async with self._advance_lock:
            await self._advance_to(_to_utc(when))

    async def _advance_to(self, target: datetime) -> None:
        if target < self._now:
            raise ValueError("模拟时钟不能往回拨")
        await self._wait_until_idle()
        while self._waiters and self._waiters[0][0] <= target:
            deadline, _, waiter = heappop(self._waiters)
            if waiter.done():
                continue
            self._now = deadline
            waiter.set_result(None)
            await self._wait_until_idle()
        self._now = target
        await self._wait_until_idle()
