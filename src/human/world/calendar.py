"""Role calendar queries in Beijing time."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import TYPE_CHECKING, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict

from human.core.clock import TZ

if TYPE_CHECKING:
    from human.persona.pack import CalendarSpec, TermSpec

type Residence = Literal["dorm", "home"]
_ONE_DAY = timedelta(days=1)


class CalendarEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    title: str
    start_at: AwareDatetime
    end_at: AwareDatetime
    hard: bool = False
    kind: Literal["event", "class"] = "event"
    location: str | None = None


class HomeVisit(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    arrive_at: AwareDatetime
    leave_at: AwareDatetime


class ResidenceChange(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    at: AwareDatetime
    residence: Residence


class DayContext(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    day: date
    phase: str
    semester: str | None
    residence: Residence
    events: tuple[CalendarEvent, ...]
    home_visit: HomeVisit | None
    residence_changes: tuple[ResidenceChange, ...] = ()

    @property
    def fixed_events(self) -> tuple[CalendarEvent, ...]:
        return tuple(event for event in self.events if event.hard)


def local_at(day: date, clock_time: time = time.min) -> datetime:
    return datetime.combine(day, clock_time, tzinfo=TZ)


def _term_at(calendar: CalendarSpec, at: datetime) -> TermSpec | None:
    return next(
        (
            term
            for term in calendar.terms
            if term.start_at <= at and (term.end_at is None or at < term.end_at)
        ),
        None,
    )


def _home_visit(calendar: CalendarSpec, day: date) -> HomeVisit | None:
    rule = calendar.weekend_home
    if rule is None or day.weekday() < 5:
        return None
    saturday = day - timedelta(days=day.weekday() - 5)
    days_since_anchor = (saturday - rule.anchor).days
    if days_since_anchor < 0 or days_since_anchor % (7 * rule.every_weeks):
        return None
    arrive = local_at(saturday, rule.arrive_at)
    leave = local_at(saturday + _ONE_DAY, rule.leave_at)
    term = _term_at(calendar, arrive)
    if term is None or term.residence != "dorm":
        return None
    if any(
        event.hard and event.start_at < leave and arrive < event.end_at for event in calendar.events
    ):
        return None
    return HomeVisit(arrive_at=arrive, leave_at=leave)


def day_context(calendar: CalendarSpec, when: date | datetime) -> DayContext:
    """Query the role's residence at a precise time, or at noon for a date."""
    if isinstance(when, datetime):
        if when.utcoffset() is None:
            raise ValueError("时间必须带时区")
        at = when.astimezone(TZ)
    else:
        at = local_at(when, time(12))
    day = at.date()
    start = local_at(day)
    end = local_at(day + _ONE_DAY) if day < date.max else datetime.max.replace(tzinfo=TZ)
    events = [
        CalendarEvent(
            key=event.key,
            title=event.title,
            start_at=event.start_at,
            end_at=event.end_at,
            hard=event.hard,
            location=event.location,
        )
        for event in calendar.events
        if event.start_at < end and start < event.end_at
    ]
    for item in calendar.classes:
        if item.weekday != day.weekday():
            continue
        class_start = local_at(day, item.start_at)
        term_at_class = _term_at(calendar, class_start)
        if term_at_class is not None and term_at_class.residence == "home":
            continue
        class_end = local_at(day, item.end_at)
        if any(
            event.hard and event.start_at < class_end and class_start < event.end_at
            for event in events
        ):
            continue  # A one-off hard event replaces the conflicting recurring class.
        events.append(
            CalendarEvent(
                key=f"class:{item.key}:{day}",
                title=item.title,
                start_at=class_start,
                end_at=class_end,
                hard=True,
                kind="class",
                location=item.location or "教室",
            )
        )
    term = _term_at(calendar, at)
    visit = _home_visit(calendar, day)
    residence: Residence = term.residence if term is not None else "home"
    if visit is not None and visit.arrive_at <= at < visit.leave_at:
        residence = "home"
    return DayContext(
        day=day,
        phase=term.phase if term is not None else "日常",
        semester=term.semester if term is not None else None,
        residence=residence,
        events=tuple(sorted(events, key=lambda event: (event.start_at, event.key))),
        home_visit=visit,
        residence_changes=tuple(
            ResidenceChange(at=after.start_at, residence=after.residence)
            for before, after in zip(calendar.terms, calendar.terms[1:])
            if before.residence != after.residence and start <= after.start_at < end + _ONE_DAY
        ),
    )


def scheduled_wake(
    calendar: CalendarSpec, day: date, *, first: bool = False
) -> tuple[datetime, bool]:
    context = day_context(calendar, day)
    noon = local_at(day, time(12))
    events = tuple(
        event for event in context.fixed_events if event.start_at.astimezone(TZ).date() == day
    )
    morning_events = tuple(event for event in events if event.start_at < noon)
    wake = calendar.wake_at
    if first and calendar.first_wake_at is not None:
        wake = calendar.first_wake_at
    elif calendar.school_wake_at is not None and any(
        event.kind == "class" for event in morning_events
    ):
        wake = min(wake, calendar.school_wake_at)
    base = local_at(day, wake)
    first_event = min((event.start_at for event in events), default=base)
    return min(base, first_event), bool(morning_events)
