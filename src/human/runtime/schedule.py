"""M2a 的固定课表和看手机时间。"""

from datetime import datetime, timedelta
from random import Random
from typing import Literal

from human.config import RuntimeConfig
from human.core.clock import TZ

type Activity = Literal["睡觉", "上课", "空闲"]


def activity_at(now: datetime, settings: RuntimeConfig) -> Activity:
    beijing = now.astimezone(TZ)
    local_time = beijing.time()
    if settings.sleep_at < settings.wake_at:
        sleeping = settings.sleep_at <= local_time < settings.wake_at
    else:
        sleeping = local_time >= settings.sleep_at or local_time < settings.wake_at
    if sleeping:
        return "睡觉"
    if any(
        beijing.weekday() in window.weekdays and window.start <= local_time < window.end
        for window in settings.classes
    ):
        return "上课"
    return "空闲"


def awake_at_or_after(at: datetime, settings: RuntimeConfig) -> datetime:
    beijing = at.astimezone(TZ)
    if activity_at(beijing, settings) != "睡觉":
        return beijing
    wake_day = beijing.date()
    if beijing.time() >= settings.wake_at:
        wake_day += timedelta(days=1)
    return datetime.combine(wake_day, settings.wake_at, tzinfo=TZ)


def next_read_time(
    now: datetime, last_inbound_at: datetime, settings: RuntimeConfig, rng: Random
) -> datetime:
    now = now.astimezone(TZ)
    activity = activity_at(now, settings)
    if activity == "睡觉":
        glance_at = now
    else:
        interval = (
            settings.class_glance_seconds if activity == "上课" else settings.free_glance_seconds
        )
        glance_at = now + timedelta(seconds=rng.uniform(interval.minimum, interval.maximum))
    quiet_until = last_inbound_at + timedelta(seconds=settings.read_quiet_seconds)
    return awake_at_or_after(max(glance_at, quiet_until), settings)
