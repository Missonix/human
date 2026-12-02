"""Contiguous wake-day schedules and deterministic capacity arbitration."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Sequence
from datetime import date, datetime, time, timedelta
from typing import Annotated, Literal, TypedDict

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from human.body import BodyState
from human.core.clock import TZ
from human.world.calendar import CalendarEvent, DayContext, local_at

type PhoneAvailability = Literal["unavailable", "brief", "normal", "free"]
type ScheduleSource = Literal["model", "template"]
type BlockKind = Literal[
    "rest", "meal", "study", "walk", "leisure", "hard_event", "intention", "sleep"
]


class BlockLocationChange(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    at: AwareDatetime
    location: str


class ScheduleBlock(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    wake_date: date
    start_at: AwareDatetime
    end_at: AwareDatetime
    kind: BlockKind
    title: str
    location: str
    phone_availability: PhoneAvailability
    outdoors: bool = False
    can_elaborate: bool = False
    event_key: str | None = None
    intention_key: str | None = None
    location_changes: tuple[BlockLocationChange, ...] = ()

    @model_validator(mode="after")
    def check_interval(self) -> ScheduleBlock:
        if self.start_at >= self.end_at:
            raise ValueError("日程块必须有正时长")
        boundaries = (self.start_at, *(change.at for change in self.location_changes), self.end_at)
        if any(left >= right for left, right in zip(boundaries, boundaries[1:])):
            raise ValueError("日程地点变化必须按时间排序且落在块内")
        return self


class PlannedIntention(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    target_date: date
    confirmed_at: AwareDatetime
    plan_text: str
    preferred_at: time | None = None
    duration_minutes: Annotated[int, Field(gt=0)] = 60
    location_hint: str | None = None
    status: Literal["confirmed", "scheduled", "deferred"] = "confirmed"
    scheduled_at: AwareDatetime | None = None


class DaySchedule(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    blocks: tuple[ScheduleBlock, ...]
    intentions: tuple[PlannedIntention, ...]
    source: ScheduleSource = "template"


class _ScheduleConstraints(TypedDict):
    wake_at: datetime
    sleep_at: datetime
    next_wake_at: datetime
    fixed_blocks: Sequence[ScheduleBlock]
    intention_blocks: Sequence[ScheduleBlock]
    body: BodyState
    preserved_blocks: Sequence[ScheduleBlock]


def active_block(blocks: Sequence[ScheduleBlock], now: datetime) -> ScheduleBlock | None:
    """Find a block in a chronologically ordered schedule, including after midnight."""
    if now.utcoffset() is None:
        raise ValueError("时间必须带时区")
    index = bisect_right(blocks, now, key=lambda block: block.start_at) - 1
    if index < 0 or now >= blocks[index].end_at:
        return None
    block = blocks[index]
    for change in reversed(block.location_changes):
        if change.at <= now:
            return block.model_copy(update={"location": change.location})
    return block


def bedtime(wake_date: date, clock_time: time) -> datetime:
    """An early-morning bedtime belongs to the preceding wake day."""
    return local_at(wake_date + timedelta(days=int(clock_time < time(12))), clock_time)


def _sleep_block(wake_date: date, start: datetime, end: datetime, location: str) -> ScheduleBlock:
    return ScheduleBlock(
        key=f"sleep:{wake_date}",
        wake_date=wake_date,
        start_at=start,
        end_at=end,
        kind="sleep",
        title="睡觉",
        location=location,
        phone_availability="unavailable",
    )


def _routine_key(start: datetime) -> str:
    return f"routine:{start.astimezone(TZ).isoformat()}"


def _model_block(block: ScheduleBlock, context: DayContext) -> ScheduleBlock:
    # Protected blocks already use keys assigned by the calendar or intention planner.
    if block.kind in ("hard_event", "intention"):
        return block
    key = f"sleep:{block.wake_date}" if block.kind == "sleep" else _routine_key(block.start_at)
    return _apply_residence(block.model_copy(update={"key": key}), context)


def origin_blocks(
    origin_at: datetime, *, wake_at: datetime, sleep_at: datetime, location: str
) -> tuple[ScheduleBlock, ...]:
    if origin_at >= wake_at:
        return ()
    previous_day = wake_at.astimezone(TZ).date() - timedelta(days=1)
    blocks: list[ScheduleBlock] = []
    if origin_at < sleep_at:
        blocks.append(
            ScheduleBlock(
                key=f"night_rest:{previous_day}",
                wake_date=previous_day,
                start_at=origin_at,
                end_at=sleep_at,
                kind="rest",
                title="夜里休息",
                location=location,
                phone_availability="brief",
            )
        )
    blocks.append(_sleep_block(previous_day, max(origin_at, sleep_at), wake_at, location))
    return tuple(blocks)


def _hard_block(wake_date: date, event: CalendarEvent, location: str) -> ScheduleBlock:
    return ScheduleBlock(
        key=f"hard:{event.key}",
        wake_date=wake_date,
        start_at=event.start_at,
        end_at=event.end_at,
        kind="hard_event",
        title=event.title,
        location=event.location or location,
        phone_availability="unavailable",
        event_key=event.key,
    )


def _gaps(
    blocks: Sequence[ScheduleBlock], start: datetime, end: datetime
) -> list[tuple[datetime, datetime]]:
    gaps = []
    cursor = start
    for block in blocks:
        if not cursor <= block.start_at < block.end_at <= end:
            raise ValueError("固定日程互相重叠或超出起床、入睡边界")
        if cursor < block.start_at:
            gaps.append((cursor, block.start_at))
        cursor = block.end_at
    if cursor < end:
        gaps.append((cursor, end))
    return gaps


def _required_count(blocks: Sequence[ScheduleBlock], wake_at: datetime, sleep_at: datetime) -> int:
    return len(blocks) + len(_gaps(blocks, wake_at, sleep_at))


def validate_day_plan(
    blocks: Sequence[ScheduleBlock],
    *,
    wake_at: datetime,
    sleep_at: datetime,
    next_wake_at: datetime,
    fixed_blocks: Sequence[ScheduleBlock],
    body: BodyState | None = None,
    intention_blocks: Sequence[ScheduleBlock] = (),
    preserved_blocks: Sequence[ScheduleBlock] = (),
) -> None:
    """The same constraints apply to suggested and template schedules."""
    if not wake_at < sleep_at < next_wake_at:
        raise ValueError("起床、入睡和次日起床时间顺序错误")
    cap = max(8, _required_count(fixed_blocks, wake_at, sleep_at))
    if not 5 <= len(blocks) - 1 <= cap:
        raise ValueError("活动块数量超出容量")
    wake_date = wake_at.astimezone(TZ).date()
    cursor = wake_at
    indexed: dict[str, ScheduleBlock] = {}
    for block in blocks:
        if block.start_at != cursor or block.wake_date != wake_date or block.key in indexed:
            raise ValueError("日程块必须连续、同属醒来日，且标识唯一")
        indexed[block.key] = block
        cursor = block.end_at
    last = blocks[-1]
    if (
        last.kind != "sleep"
        or last.start_at != sleep_at
        or last.end_at != next_wake_at
        or last.phone_availability != "unavailable"
        or any(block.kind == "sleep" for block in blocks[:-1])
    ):
        raise ValueError("日程结尾必须有唯一完整睡眠块")
    required = {block.key: block for block in (*fixed_blocks, *intention_blocks, *preserved_blocks)}
    if any(indexed.get(key) != block for key, block in required.items()):
        raise ValueError("缺少或改动了硬事件或已确认打算")
    if any(
        block.kind in ("hard_event", "intention") and block.key not in required for block in blocks
    ):
        raise ValueError("排入了未经确认的硬事件或打算")
    if body is not None and _needs_rest(body):
        flexible = [block for block in blocks[:-1] if block.key not in required]
        if last.outdoors or any(
            block.outdoors or block.kind in ("walk", "study") for block in flexible
        ):
            raise ValueError("身体需要休息，常规日程不能排入户外或高消耗活动")
        if flexible and not any(block.kind == "rest" for block in blocks[:-1]):
            raise ValueError("身体需要休息，常规日程必须保留休整块")


validate_schedule = validate_day_plan


def _intention_candidates(
    intent: PlannedIntention, gaps: Sequence[tuple[datetime, datetime]], wake_at: datetime
) -> list[datetime]:
    duration = timedelta(minutes=intent.duration_minutes)
    preferred = (
        local_at(intent.target_date, intent.preferred_at) if intent.preferred_at else wake_at
    )
    options: set[datetime] = set()
    for start, end in gaps:
        latest = end - duration
        if latest >= start:
            options.update((start, latest, min(max(start, preferred), latest)))
    return sorted(options, key=lambda at: (at < preferred, abs(at - preferred), at))


def _place_intentions(
    occupied: tuple[ScheduleBlock, ...],
    intentions: Iterable[PlannedIntention],
    *,
    context: DayContext,
    wake_at: datetime,
    sleep_at: datetime,
    cap: int,
    available_at: datetime,
) -> tuple[tuple[ScheduleBlock, ...], tuple[PlannedIntention, ...]]:
    blocks = list(occupied)
    updated: list[PlannedIntention] = []
    for intent in sorted(intentions, key=lambda item: (item.confirmed_at, item.key)):
        if (
            intent.status != "confirmed"
            or intent.target_date != wake_at.astimezone(TZ).date()
            or intent.confirmed_at > available_at
        ):
            continue
        gaps = _gaps(blocks, wake_at, sleep_at)
        for start in _intention_candidates(intent, gaps, wake_at):
            proposed = ScheduleBlock(
                key=f"intention:{intent.key}",
                wake_date=intent.target_date,
                start_at=start,
                end_at=start + timedelta(minutes=intent.duration_minutes),
                kind="intention",
                title=intent.plan_text,
                location=intent.location_hint or _residence_location(context, start),
                phone_availability="normal",
                can_elaborate=True,
                intention_key=intent.key,
            )
            proposed = _apply_residence(
                proposed, context, follows_residence=not intent.location_hint
            )
            candidate = sorted((*blocks, proposed), key=lambda b: b.start_at)
            candidate_gaps = _gaps(candidate, wake_at, sleep_at)
            unfilled = sum((end - start for start, end in candidate_gaps), timedelta())
            if len(candidate) + len(candidate_gaps) <= cap and unfilled >= timedelta(
                microseconds=max(0, 5 - len(candidate))
            ):
                blocks = candidate
                updated.append(
                    intent.model_copy(update={"status": "scheduled", "scheduled_at": start})
                )
                break
        else:
            updated.append(intent.model_copy(update={"status": "deferred"}))
    return tuple(blocks), tuple(updated)


def _fill_gaps(
    occupied: Sequence[ScheduleBlock],
    wake_at: datetime,
    sleep_at: datetime,
    cap: int,
    context: DayContext,
) -> list[tuple[datetime, datetime]]:
    gaps = _gaps(occupied, wake_at, sleep_at)
    wake_date = wake_at.astimezone(TZ).date()
    # Break around meals first. The other boundaries can disappear on a packed day.
    priorities = [
        local_at(wake_date, boundary)
        for boundary in (
            time(12),
            time(13, 30),
            time(17, 30),
            time(19),
            time(23),
            time(15),
            time(20),
        )
    ]
    if context.home_visit is not None:
        priorities[:0] = [context.home_visit.arrive_at, context.home_visit.leave_at]
    for at in priorities:
        if len(occupied) + len(gaps) >= cap:
            break
        for index, (start, end) in enumerate(gaps):
            if start + timedelta(minutes=15) <= at <= end - timedelta(minutes=15):
                gaps[index : index + 1] = [(start, at), (at, end)]
                break
    while len(occupied) + len(gaps) < 5 and gaps:
        index = max(range(len(gaps)), key=lambda i: gaps[i][1] - gaps[i][0])
        start, end = gaps[index]
        middle = start + (end - start) / 2
        if not start < middle < end:
            break
        gaps[index : index + 1] = [(start, middle), (middle, end)]
    return gaps


def _activity(
    start: datetime, end: datetime, *, wake_date: date, location: str, body: BodyState
) -> ScheduleBlock:
    middle = (start + (end - start) / 2).astimezone(TZ)
    hour = middle.hour
    kind: BlockKind
    title: str
    phone: PhoneAvailability = "normal"
    if 12 <= hour < 14 or 17 <= hour < 19:
        kind, title = "meal", "吃饭"
    elif _needs_rest(body):
        kind, title = "rest", "休息"
        phone = "brief"
    elif 14 <= hour < 17:
        kind, title, phone = "study", "看资料", "brief"
    elif 19 <= hour < 20 and body.cold < 35:
        kind, title = "walk", "出去走走"
    elif hour >= 23 or hour < 6:
        kind, title = "rest", "睡前休息"
    else:
        kind, title = "leisure", "做点自己的事"
        phone = "free"
    return ScheduleBlock(
        key=_routine_key(start),
        wake_date=wake_date,
        start_at=start,
        end_at=end,
        kind=kind,
        title=title,
        location=location,
        phone_availability=phone,
        outdoors=kind == "walk",
        can_elaborate=True,
    )


def _needs_rest(body: BodyState) -> bool:
    return body.period_pain == "high" or body.illness is not None or body.fatigue >= 60


def _residence_location(context: DayContext, at: datetime) -> str:
    visit = context.home_visit
    residence = "dorm" if visit is not None else context.residence
    for change in context.residence_changes:
        if change.at <= at:
            residence = change.residence
    if visit is not None and visit.arrive_at <= at < visit.leave_at:
        residence = "home"
    return "家" if residence == "home" else "宿舍"


def _apply_residence(
    block: ScheduleBlock, context: DayContext, *, follows_residence: bool | None = None
) -> ScheduleBlock:
    if follows_residence is None:
        # Intention locations are resolved when the original hint is still available.
        follows_residence = block.kind not in ("hard_event", "intention") and block.location in (
            "家",
            "宿舍",
        )
    if not follows_residence:
        return block
    boundaries = {change.at for change in context.residence_changes}
    if context.home_visit is not None:
        boundaries.update((context.home_visit.arrive_at, context.home_visit.leave_at))
    location = _residence_location(context, block.start_at)
    last_location = location
    changes = []
    for at in sorted(boundaries):
        if block.start_at < at < block.end_at:
            next_location = _residence_location(context, at)
            if next_location != last_location:
                changes.append(BlockLocationChange(at=at, location=next_location))
                last_location = next_location
    return block.model_copy(update={"location": location, "location_changes": tuple(changes)})


def _merge_routine(
    blocks: list[ScheduleBlock],
    protected: set[str],
) -> list[ScheduleBlock]:
    merged: list[ScheduleBlock] = []
    remaining = len(blocks)
    for block in blocks:
        if (
            remaining > 5
            and merged
            and block.key not in protected
            and merged[-1].key not in protected
            and block.kind not in ("hard_event", "intention")
            and (merged[-1].kind, merged[-1].title, merged[-1].location)
            == (block.kind, block.title, block.location)
        ):
            merged[-1] = merged[-1].model_copy(update={"end_at": block.end_at})
            remaining -= 1
        else:
            merged.append(block)
    return merged


def _template(
    context: DayContext,
    occupied: tuple[ScheduleBlock, ...],
    sleep: ScheduleBlock,
    constraints: _ScheduleConstraints,
    cap: int,
) -> tuple[ScheduleBlock, ...]:
    wake_at = constraints["wake_at"]
    protected = {block.key for block in constraints["preserved_blocks"]}
    gaps = _fill_gaps(occupied, wake_at, sleep.start_at, cap, context)
    activities = [
        _activity(
            start,
            end,
            wake_date=sleep.wake_date,
            location=_residence_location(context, start),
            body=constraints["body"],
        )
        for start, end in gaps
    ]
    if (
        activities
        and _needs_rest(constraints["body"])
        and not any(block.kind == "rest" for block in (*occupied, *activities))
    ):
        index = max(
            range(len(activities)), key=lambda i: activities[i].end_at - activities[i].start_at
        )
        activities[index] = activities[index].model_copy(
            update={"kind": "rest", "title": "休息", "phone_availability": "brief"},
        )
    template = (
        *_merge_routine(
            sorted((*occupied, *activities), key=lambda block: block.start_at), protected
        ),
        sleep,
    )
    validate_day_plan(template, **constraints)
    return tuple(
        block if block.key in protected else _apply_residence(block, context) for block in template
    )


def plan_day(
    context: DayContext,
    *,
    wake_at: datetime,
    sleep_at: datetime,
    next_wake_at: datetime,
    body: BodyState,
    intentions: Iterable[PlannedIntention] = (),
    proposed_blocks: Sequence[ScheduleBlock] | None = None,
) -> DaySchedule:
    wake_date = wake_at.astimezone(TZ).date()
    location = "家" if context.residence == "home" else "宿舍"
    fixed = tuple(
        _hard_block(wake_date, event, location)
        for event in context.fixed_events
        if event.end_at > wake_at and event.start_at < sleep_at
    )
    cap = max(8, _required_count(fixed, wake_at, sleep_at))
    occupied, updated = _place_intentions(
        fixed,
        intentions,
        context=context,
        wake_at=wake_at,
        sleep_at=sleep_at,
        cap=cap,
        available_at=wake_at,
    )
    constraints: _ScheduleConstraints = {
        "wake_at": wake_at,
        "sleep_at": sleep_at,
        "next_wake_at": next_wake_at,
        "fixed_blocks": fixed,
        "intention_blocks": tuple(block for block in occupied if block.kind == "intention"),
        "body": body,
        "preserved_blocks": (),
    }
    if proposed_blocks is not None:
        try:
            validate_day_plan(proposed_blocks, **constraints)
        except ValueError:
            pass  # Fall back to the same hard constraints.
        else:
            return DaySchedule(
                blocks=tuple(_model_block(block, context) for block in proposed_blocks),
                intentions=updated,
                source="model",
            )
    sleep = _sleep_block(wake_date, sleep_at, next_wake_at, location)
    return DaySchedule(
        blocks=_template(context, occupied, sleep, constraints, cap), intentions=updated
    )


def replan_day(
    context: DayContext,
    blocks: tuple[ScheduleBlock, ...],
    *,
    now: datetime,
    body: BodyState,
    intentions: Iterable[PlannedIntention],
) -> DaySchedule:
    """Offer confirmed intentions the remaining gaps without changing protected blocks."""
    wake = blocks[0].start_at
    sleep = blocks[-1]
    fixed = tuple(block for block in blocks[:-1] if block.kind == "hard_event")
    preserved = tuple(
        block for block in blocks[:-1] if block.start_at <= now or block.kind == "intention"
    )
    protected = {block.key for block in (*fixed, *preserved)}
    cap = max(8, _required_count(fixed, wake, sleep.start_at))
    occupied, updated = _place_intentions(
        tuple(block for block in blocks[:-1] if block.key in protected),
        intentions,
        context=context,
        wake_at=wake,
        sleep_at=sleep.start_at,
        cap=cap,
        available_at=now,
    )
    if all(intention.status != "scheduled" for intention in updated):
        return DaySchedule(blocks=blocks, intentions=updated)
    constraints: _ScheduleConstraints = {
        "wake_at": wake,
        "sleep_at": sleep.start_at,
        "next_wake_at": sleep.end_at,
        "fixed_blocks": fixed,
        "intention_blocks": tuple(block for block in occupied if block.kind == "intention"),
        "body": body,
        "preserved_blocks": preserved,
    }
    return DaySchedule(
        blocks=_template(context, occupied, sleep, constraints, cap), intentions=updated
    )
