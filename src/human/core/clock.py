from asyncio import Future, Lock, get_running_loop, sleep
from collections.abc import Callable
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


class SimClock:
    """在同一个 asyncio 事件循环里等待或推进模拟时间。"""

    def __init__(self, start: datetime) -> None:
        self._now = _to_utc(start)
        self._waiters: list[tuple[datetime, int, Future[None]]] = []
        self._order = count()
        self._advance_lock = Lock()

    def now(self) -> datetime:
        return self._now.astimezone(TZ)

    async def sleep_until(self, when: datetime) -> None:
        deadline = _to_utc(when)
        if deadline <= self._now:
            return
        waiter = get_running_loop().create_future()
        heappush(self._waiters, (deadline, next(self._order), waiter))
        await waiter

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
        # 让调用 advance 前已创建的任务有一次登记等待的机会。
        await sleep(0)
        while self._waiters and self._waiters[0][0] <= target:
            deadline, _, waiter = heappop(self._waiters)
            if waiter.done():
                continue
            self._now = deadline
            waiter.set_result(None)
            # 任务恢复后可读取当前时间，并在下一个暂停点前登记新的等待。
            await sleep(0)
        self._now = target
