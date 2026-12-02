"""看手机时间与角色日历中的作息。"""

from datetime import date, datetime, time, timedelta
from random import Random
from typing import Literal

from human.config import RuntimeConfig
from human.core.clock import TZ
from human.persona import CharacterPack
from human.world.calendar import day_context, local_at, scheduled_wake
from human.world.schedule import bedtime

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


def character_activity_at(now: datetime, pack: CharacterPack) -> str:
    """Describe activity when only the character calendar is available."""
    local = now.astimezone(TZ)
    for event in day_context(pack.calendar, local).fixed_events:
        if event.start_at <= local < event.end_at:
            return "上课" if event.kind == "class" else event.title
    return "睡觉" if _calendar_wake_at_or_after(local, pack) > local else "空闲"


def _calendar_wake_at_or_after(local: datetime, pack: CharacterPack) -> datetime:
    one_day = timedelta(days=1)
    calendar = pack.calendar
    day = local.date()
    evening_bedtime = calendar.sleep_at >= time(12)
    wake_day = day
    if evening_bedtime and local.time() >= calendar.sleep_at:
        if day == date.max:
            return datetime.max.replace(tzinfo=TZ)
        wake_day += one_day
    origin = pack.origin_at.astimezone(TZ)
    first_wake_day = origin.date()
    if evening_bedtime and origin.time() >= calendar.sleep_at and first_wake_day < date.max:
        first_wake_day += one_day
    wake, _ = scheduled_wake(calendar, wake_day, first=wake_day == first_wake_day)
    if wake_day == date.min:
        bed = local_at(wake_day, time.min if evening_bedtime else calendar.sleep_at)
    else:
        bed = bedtime(wake_day - one_day, calendar.sleep_at)
    sleep = min(bed, wake - timedelta(minutes=1))
    return wake if sleep <= local < wake else local


def character_phone_available_at(now: datetime, pack: CharacterPack) -> datetime:
    """Use the role's sleep and hard calendar events when a schedule has no covering block."""
    local = now.astimezone(TZ)
    calendar_end = max(
        (
            event.end_at
            for event in day_context(pack.calendar, local).fixed_events
            if event.start_at <= local < event.end_at
        ),
        default=local,
    )
    return max(_calendar_wake_at_or_after(local, pack), calendar_end)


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
