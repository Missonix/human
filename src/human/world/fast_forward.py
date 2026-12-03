"""Offline world initialization, replay and JSON snapshots."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from datetime import date, datetime, time, timedelta
from operator import attrgetter
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictInt

from human.body import (
    BodyState,
    IllnessState,
    finish_meal,
    finish_sleep,
    project_body,
    wake_delay_minutes,
)
from human.core.clock import TZ
from human.core.relationship import SignalKind
from human.persona.facts import FactEntry
from human.persona.pack import CalendarSpec, CharacterPack, NpcSpec, load_character
from human.world.calendar import day_context, local_at, scheduled_wake
from human.world.director import WorldEvent, WorldRelationshipSignal, direct_day
from human.world.schedule import (
    DaySchedule,
    PlannedIntention,
    ScheduleBlock,
    ScheduleSource,
    active_block,
    bedtime,
    origin_blocks,
    plan_day,
    replan_day,
)
from human.world.seed import effect_number
from human.world.storylines import StorylineState, apply_fact_transitions, select_phases
from human.world.weather import Weather, fallback_weather

_ONE_DAY = timedelta(days=1)
WORLD_RULES_VERSION = "m3-v1"
type WorldSeed = Annotated[StrictInt, Field(ge=1, le=2**63 - 1)]
type BodySample = tuple[AwareDatetime, BodyState]


def _validate_rules_version(version: str) -> None:
    if version != WORLD_RULES_VERSION:
        raise ValueError(f"不支持世界规则版本 {version!r}，当前版本为 {WORLD_RULES_VERSION!r}")


class WorldAlarm(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[
        "block_end",
        "plan_day",
        "calendar",
        "storyline_milestone",
        "director",
        "illness_end",
        "intention",
    ]
    at: AwareDatetime
    effect_key: str


class WorldState(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    character_slug: str
    world_seed: WorldSeed
    rules_version: Annotated[str, Field(min_length=1)]
    data_version: str
    world_progress_at: AwareDatetime
    body: BodyState
    storylines: tuple[StorylineState, ...]
    storyline_history: tuple[StorylineState, ...]
    npcs: tuple[NpcSpec, ...]
    facts: tuple[FactEntry, ...]
    blocks: tuple[ScheduleBlock, ...]
    planned_intentions: tuple[PlannedIntention, ...] = ()
    events: tuple[WorldEvent, ...] = ()
    weather_days: tuple[Weather, ...] = ()
    next_alarm: WorldAlarm | None = None

    def to_json(self) -> str:
        return self.model_dump_json()

    @classmethod
    def from_json(cls, payload: str | bytes) -> Self:
        return cls.model_validate_json(payload)


class AdvanceResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    state: WorldState
    events: tuple[WorldEvent, ...]
    # Body anchors at the starting instant and each applied alarm. The final projection is in state.
    body_history: tuple[BodySample, ...]
    alarms: tuple[WorldAlarm, ...] = ()
    schedule_source: ScheduleSource | None = None


def check_world_gap(world_progress_at: datetime, now: datetime) -> None:
    """M3 allows all forward gaps. M7 can gate callers here before any effects."""


def _mandatory_events(
    pack: CharacterPack, phases: Iterable[StorylineState]
) -> tuple[WorldEvent, ...]:
    family_visits = (
        {"new_years_eve": "grandma", "spring_festival": "grandma"}
        if pack.voice.slug == "jiang-haiyi" and any(npc.key == "grandma" for npc in pack.npcs)
        else {}
    )
    calendar_events = (
        WorldEvent(
            effect_key=f"calendar:{item.key}",
            at=item.start_at,
            source="calendar",
            summary=item.title,
            npc_key=family_visits.get(item.key),
            relationship_signal=(
                WorldRelationshipSignal(kind=SignalKind.SHARED_EXPERIENCE)
                if item.key in family_visits
                else None
            ),
        )
        for item in pack.calendar.events
        if item.start_at >= pack.origin_at
    )
    milestones = (
        WorldEvent(
            effect_key=phase.effect_key,
            at=phase.started_at,
            source="storyline_milestone",
            summary=phase.statement,
        )
        for phase in phases
        if phase.started_at > pack.origin_at
    )
    return tuple(
        sorted((*calendar_events, *milestones), key=lambda event: (event.at, event.effect_key))
    )


def _class_events(calendar: CalendarSpec, day: date) -> tuple[WorldEvent, ...]:
    return tuple(
        WorldEvent(
            effect_key=f"calendar:{item.key}",
            at=item.start_at,
            source="calendar",
            summary=item.title,
        )
        for item in day_context(calendar, day).fixed_events
        if item.kind == "class"
    )


def _director_at(day: date, origin: datetime) -> datetime:
    return max(local_at(day, time(12)), origin)


def _next_alarm(
    state: WorldState, pack: CharacterPack, mandatory: tuple[WorldEvent, ...]
) -> WorldAlarm:
    now = state.world_progress_at
    day = now.astimezone(TZ).date()
    sleep = state.blocks[-1]
    alarm = WorldAlarm(
        kind="plan_day",
        at=sleep.end_at,
        effect_key=f"plan_day:{sleep.end_at.astimezone(TZ).date()}",
    )
    candidates = [alarm]
    for block in reversed(state.blocks):
        if block.end_at <= now:
            break
        if block.kind == "meal":
            candidates.append(
                WorldAlarm(kind="block_end", at=block.end_at, effect_key=f"block_end:{block.key}")
            )
    director_time = _director_at(day, pack.origin_at)
    if director_time <= now:
        director_time = _director_at(day + _ONE_DAY, pack.origin_at)
    candidates.append(
        WorldAlarm(
            kind="director",
            at=director_time,
            effect_key=f"director:{director_time.astimezone(TZ).date()}",
        )
    )

    for event in (
        *mandatory,
        *_class_events(pack.calendar, day),
        *_class_events(pack.calendar, day + _ONE_DAY),
    ):
        if event.at > now:
            kind: Literal["calendar", "storyline_milestone"]
            kind = "calendar" if event.source == "calendar" else "storyline_milestone"
            candidates.append(WorldAlarm(kind=kind, at=event.at, effect_key=event.effect_key))
    illness = state.body.illness
    if illness is not None and illness.expected_end_at > now:
        candidates.append(
            WorldAlarm(
                kind="illness_end",
                at=illness.expected_end_at,
                effect_key=f"illness_end:{illness.started_at.isoformat()}",
            )
        )
    for intention in state.planned_intentions:
        if intention.status != "confirmed":
            continue
        deadline = local_at(intention.target_date + _ONE_DAY)
        pending_at = intention.confirmed_at if intention.confirmed_at > now else deadline
        if pending_at > now:
            candidates.append(
                WorldAlarm(
                    kind="intention",
                    at=pending_at,
                    effect_key=f"intention:{intention.key}",
                )
            )
    # At equal instants _apply_instant handles all effects together.
    return min(candidates, key=attrgetter("at"))


def _body_at(state: WorldState, at: datetime, weather: Weather) -> BodyState:
    block = active_block(state.blocks, at)
    return project_body(
        state.body,
        at,
        temperature_c=weather.temperature_c,
        precipitation_mm=weather.precipitation_mm,
        outdoors=block is not None and block.outdoors,
        sleeping=block is not None and block.kind == "sleep",
    )


def _planned_bedtime(
    state: WorldState, pack: CharacterPack, wake: datetime
) -> tuple[datetime, datetime]:
    calendar = pack.calendar
    day = wake.astimezone(TZ).date()
    next_day = day + _ONE_DAY
    sleep = bedtime(day, calendar.sleep_at)
    normal_sleep = bedtime(day, calendar.normal_sleep_at or calendar.sleep_at)
    next_wake, hard_morning = scheduled_wake(calendar, next_day)
    hard_deadline = min(
        (
            event.start_at
            for event in day_context(calendar, next_day).fixed_events
            if event.start_at.astimezone(TZ).date() == next_day
        ),
        default=None,
    )
    if effect_number(state.world_seed, state.rules_version, f"bedtime:{day}") % 5 == 0:
        sleep += timedelta(minutes=60)
    # Keep mandatory activities even if a role's evening event runs late.
    hard = day_context(calendar, day).fixed_events
    latest_end = max((event.end_at for event in hard if event.end_at > wake), default=None)
    if latest_end is not None and latest_end >= sleep:
        sleep = latest_end + timedelta(minutes=15)
    if sleep >= next_wake:
        if hard_deadline is not None and sleep >= hard_deadline:
            if latest_end is not None and latest_end >= hard_deadline:
                raise ValueError("硬事件持续到次日硬日历起床之后")
            sleep = hard_deadline - timedelta(minutes=1)
            next_wake = hard_deadline
        else:
            next_wake = sleep + timedelta(minutes=45)
    delay = wake_delay_minutes(
        state.body,
        sleep,
        next_wake,
        normal_sleep_at=normal_sleep,
        hard_morning=hard_morning,
    )
    delayed = next_wake + timedelta(minutes=delay)
    return sleep, min(delayed, hard_deadline) if hard_deadline is not None else delayed


def _plan(
    state: WorldState,
    pack: CharacterPack,
    at: datetime,
    body: BodyState,
    proposed_blocks: Sequence[ScheduleBlock] | None = None,
) -> tuple[WorldState, ScheduleSource]:
    sleep, next_wake = _planned_bedtime(state, pack, at)
    context = day_context(pack.calendar, at)
    if at == pack.origin_at:
        context = context.model_copy(
            update={
                "events": tuple(
                    event.model_copy(update={"start_at": at})
                    if event.hard and event.start_at < at < event.end_at
                    else event
                    for event in context.events
                )
            }
        )
    planned = plan_day(
        context,
        wake_at=at,
        sleep_at=sleep,
        next_wake_at=next_wake,
        body=body,
        intentions=(intent for intent in state.planned_intentions if intent.confirmed_at < at),
        proposed_blocks=proposed_blocks,
    )
    return _commit_schedule(state, at, planned, replace_from=len(state.blocks)), planned.source


def _record_intentions(
    state: WorldState,
    at: datetime,
    updated: Iterable[PlannedIntention],
) -> WorldState:
    decisions = {intention.key: intention for intention in updated}
    if not decisions:
        return state
    return state.model_copy(
        update={
            "planned_intentions": tuple(
                decisions.get(intention.key, intention) for intention in state.planned_intentions
            ),
            "events": (
                *state.events,
                *(
                    _deferral(intent, at)
                    for intent in decisions.values()
                    if intent.status == "deferred"
                ),
            ),
        }
    )


def _commit_schedule(
    state: WorldState,
    at: datetime,
    planned: DaySchedule,
    *,
    replace_from: int,
) -> WorldState:
    state = state.model_copy(
        update={"blocks": (*state.blocks[:replace_from], *planned.blocks)},
    )
    return _record_intentions(state, at, planned.intentions)


def _deferral(intention: PlannedIntention, at: datetime) -> WorldEvent:
    return WorldEvent(
        effect_key=f"intention:{intention.key}:deferred",
        at=at,
        source="planning",
        summary=f"打算顺延：{intention.plan_text}",
    )


def initial_world_state(pack: CharacterPack, *, world_seed: int, rules_version: str) -> WorldState:
    _validate_rules_version(rules_version)
    origin = pack.origin_at.astimezone(TZ)
    day = origin.date()
    context = day_context(pack.calendar, origin)
    sleep_tonight = bedtime(day, pack.calendar.sleep_at)
    wake_day = day + _ONE_DAY if origin >= sleep_tonight else day
    first_wake, _ = scheduled_wake(pack.calendar, wake_day, first=True)
    previous_bedtime = min(
        bedtime(wake_day - _ONE_DAY, pack.calendar.sleep_at), first_wake - timedelta(minutes=1)
    )
    during_hard = any(event.start_at <= origin < event.end_at for event in context.fixed_events)
    blocks = (
        ()
        if during_hard
        else origin_blocks(
            origin,
            wake_at=first_wake,
            sleep_at=previous_bedtime,
            location="家" if context.residence == "home" else "宿舍",
        )
    )
    body = BodyState(
        last_meal_at=origin - timedelta(hours=5),
        cold_sensitivity=pack.body.cold_sensitivity,
        last_period_start_date=pack.body.last_period_start_date,
        period_cycle_days=pack.body.period_cycle_days,
        last_wake_at=None if blocks else origin,
    )
    phases = select_phases(pack.storylines, world_seed=world_seed, rules_version=rules_version)
    mandatory = _mandatory_events(pack, phases)
    started = tuple(phase for phase in phases if phase.started_at == origin)
    state = WorldState(
        character_slug=pack.voice.slug,
        world_seed=world_seed,
        rules_version=rules_version,
        data_version=pack.data_version,
        world_progress_at=origin,
        body=body,
        storylines=started,
        storyline_history=started,
        npcs=pack.npcs,
        facts=pack.facts.initial,
        blocks=blocks,
        events=tuple(
            event
            for event in (*mandatory, *_class_events(pack.calendar, day))
            if event.at == origin
        ),
    )
    weather = fallback_weather(pack.location, day)
    body = _body_at(state, origin, weather)
    if not blocks:
        state, _ = _plan(state, pack, origin, body)
    if _director_at(day, origin) == origin:
        state = _direct(state, pack, origin)
    return state.model_copy(
        update={
            "body": _body_at(state, origin, weather),
            "next_alarm": _next_alarm(state, pack, mandatory),
        }
    )


def _direct(state: WorldState, pack: CharacterPack, at: datetime) -> WorldState:
    events = direct_day(
        state.events,
        at,
        origin_at=pack.origin_at,
        world_seed=state.world_seed,
        rules_version=state.rules_version,
    )
    body = state.body
    illness = next((event for event in events if event.illness_kind is not None), None)
    if illness is not None and body.illness is None and illness.illness_kind is not None:
        duration = (
            2
            + effect_number(
                state.world_seed,
                state.rules_version,
                f"{illness.effect_key}:duration",
            )
            % 3
        )
        body = body.model_copy(
            update={
                "illness": IllnessState(
                    kind=illness.illness_kind,
                    started_at=at,
                    expected_end_at=at + timedelta(days=duration),
                    severity="mild",
                )
            }
        )
    return state.model_copy(update={"events": (*state.events, *events), "body": body})


def _apply_instant(
    state: WorldState,
    pack: CharacterPack,
    at: datetime,
    weather: Weather,
    phases: tuple[StorylineState, ...],
    mandatory: tuple[WorldEvent, ...],
    proposed_blocks: Sequence[ScheduleBlock] | None = None,
) -> tuple[WorldState, ScheduleSource | None]:
    body = state.body
    last = state.blocks[-1]
    for block in reversed(state.blocks):
        if block.end_at < at:
            break
        if block.end_at == at and block.kind == "meal":
            body = finish_meal(body, at)
            break
    woke = at == last.end_at
    if woke:
        usual = pack.calendar.normal_sleep_at or pack.calendar.sleep_at
        # The first sleep is a truncated view of the preceding night.
        started = last.start_at
        if last.start_at == pack.origin_at and last.wake_date < at.astimezone(TZ).date():
            started = min(started, bedtime(last.wake_date, pack.calendar.sleep_at))
        body = finish_sleep(body, started, at, normal_sleep_at=bedtime(last.wake_date, usual))

    day = at.astimezone(TZ).date()
    triggered = tuple(
        event for event in (*mandatory, *_class_events(pack.calendar, day)) if event.at == at
    )
    keys = {event.effect_key for event in triggered}
    facts = apply_fact_transitions(
        state.facts,
        (change for change in pack.facts.transitions if change.source_event_key in keys),
    )
    storylines = {story.key: story for story in state.storylines}
    advanced = tuple(phase for phase in phases if phase.effect_key in keys)
    for phase in advanced:
        storylines[phase.key] = phase
    state = state.model_copy(
        update={
            "body": body,
            "facts": facts,
            "storylines": tuple(storylines.values()),
            "storyline_history": (*state.storyline_history, *advanced),
            "events": (*state.events, *triggered),
            "world_progress_at": at,
        }
    )
    state = state.model_copy(update={"body": _body_at(state, at, weather)})
    source = None
    if woke:
        state, source = _plan(state, pack, at, state.body, proposed_blocks)
    if _director_at(day, pack.origin_at) == at:
        state = _direct(state, pack, at)
    state = state.model_copy(update={"body": _body_at(state, at, weather)})
    return reconcile_intentions(state, pack, at), source


def _known_intentions(
    state: WorldState, intents: Iterable[PlannedIntention], target: datetime
) -> WorldState:
    plans = {intent.key: intent for intent in state.planned_intentions}
    for intent in intents:
        if intent.confirmed_at <= target:
            plans.setdefault(intent.key, intent)
    return state.model_copy(
        update={
            "planned_intentions": tuple(
                sorted(plans.values(), key=lambda i: (i.confirmed_at, i.key))
            ),
        }
    )


def reconcile_intentions(state: WorldState, pack: CharacterPack, now: datetime) -> WorldState:
    """Replan confirmed intentions against the unstarted part of the committed day."""
    today = now.astimezone(TZ).date()
    pending = [
        intent
        for intent in state.planned_intentions
        if intent.status == "confirmed" and intent.confirmed_at <= now
    ]
    if not pending:
        return state
    state = _record_intentions(
        state,
        now,
        (
            intent.model_copy(update={"status": "deferred"})
            for intent in pending
            if intent.target_date < today
        ),
    )
    same_day = [intent for intent in pending if intent.target_date == today]
    if not same_day or state.blocks[-1].wake_date != today:
        return state
    first = len(state.blocks) - 1
    while first and state.blocks[first - 1].wake_date == today:
        first -= 1
    context = day_context(pack.calendar, state.blocks[first].start_at)
    planned = replan_day(
        context,
        state.blocks[first:],
        now=now,
        body=state.body,
        intentions=same_day,
    )
    return _commit_schedule(state, now, planned, replace_from=first)


def advance_world(
    state: WorldState,
    target_time: datetime,
    *,
    weather_for_day: Callable[[date], Weather] | None = None,
    planned_intentions: Iterable[PlannedIntention] = (),
    pack: CharacterPack | None = None,
    proposed_blocks: Sequence[ScheduleBlock] | None = None,
) -> AdvanceResult:
    if target_time.utcoffset() is None:
        raise ValueError("时间必须带时区")
    target = target_time.astimezone(TZ)
    if target < state.world_progress_at:
        raise ValueError("世界推进不能早于连续水位")
    _validate_rules_version(state.rules_version)
    pack = pack or load_character(state.character_slug)
    if pack.data_version != state.data_version or pack.voice.slug != state.character_slug:
        raise ValueError("世界快照与当前角色包的数据版本不匹配")
    check_world_gap(state.world_progress_at, target)
    count = len(state.events)
    state = reconcile_intentions(
        _known_intentions(state, planned_intentions, target), pack, state.world_progress_at
    )
    phases = select_phases(
        pack.storylines, world_seed=state.world_seed, rules_version=state.rules_version
    )
    mandatory = _mandatory_events(pack, phases)
    body_history = [(state.world_progress_at, state.body)]
    if target == state.world_progress_at:
        refreshed = state.model_copy(update={"next_alarm": _next_alarm(state, pack, mandatory)})
        return AdvanceResult(
            state=refreshed, events=state.events[count:], body_history=tuple(body_history)
        )

    weather_days = {item.day: item for item in state.weather_days}

    def weather_at(at: datetime) -> Weather:
        day = at.astimezone(TZ).date()
        if day not in weather_days:
            weather = (
                weather_for_day(day) if weather_for_day else fallback_weather(pack.location, day)
            )
            if weather.day != day:
                raise ValueError("天气日期与请求日期不一致")
            weather_days[day] = weather
        return weather_days[day]

    # Commit weather per day even if a split falls in the middle of a sleeping block.
    day = state.world_progress_at.astimezone(TZ).date()
    while day <= target.date():
        weather_at(local_at(day))
        day += _ONE_DAY
    alarm = _next_alarm(state, pack, mandatory)
    fired: list[WorldAlarm] = []
    schedule_source = None
    while alarm.at <= target:
        fired.append(alarm)
        state, source = _apply_instant(
            state,
            pack,
            alarm.at,
            weather_at(alarm.at),
            phases,
            mandatory,
            proposed_blocks if alarm.at == target else None,
        )
        if alarm.at == target:
            schedule_source = source
        body_history.append((state.world_progress_at, state.body))
        alarm = _next_alarm(state, pack, mandatory)
    state = state.model_copy(
        update={
            "body": _body_at(state, target, weather_at(target)),
            "world_progress_at": target,
            "next_alarm": alarm,
            "weather_days": tuple(weather_days.values()),
        }
    )
    return AdvanceResult(
        state=state,
        events=state.events[count:],
        body_history=tuple(body_history),
        alarms=tuple(fired),
        schedule_source=schedule_source,
    )
