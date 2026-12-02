from datetime import date, datetime, time, timedelta
from pathlib import Path

import pytest

from human.body import (
    BodyState,
    IllnessState,
    describe_body,
    finish_meal,
    phone_interval_factor,
    project_body,
    wake_delay_minutes,
)
from human.persona.facts import all_facts_at, check_key_facts, facts_at
from human.persona.pack import CalendarEventSpec, load_character
from human.world.calendar import CalendarEvent, DayContext, day_context
from human.world.director import WorldEvent, direct_day, event_allowed, negative_cooldown
from human.world.fast_forward import (
    WORLD_RULES_VERSION,
    WorldState,
    advance_world,
    initial_world_state,
)
from human.world.schedule import PlannedIntention, active_block, origin_blocks, plan_day
from human.world.weather import Weather

pytestmark = pytest.mark.unit
_TEST_CHARACTERS = Path(__file__).resolve().parents[1] / "fixtures" / "characters"


def at(when: str) -> datetime:
    return datetime.fromisoformat(when + "+08:00")


def initial(seed: int = 1) -> WorldState:
    return initial_world_state(load_character(), world_seed=seed, rules_version=WORLD_RULES_VERSION)


def test_fast_forward_alarm_history_preserves_the_next_alarm_at_historical_cutoffs() -> None:
    start = initial()
    exam = at("2026-12-12T15:00")
    before_exam = advance_world(start, exam - timedelta(seconds=1))
    through_exam = advance_world(start, exam)
    assert start.next_alarm is not None
    assert through_exam.alarms[0] == start.next_alarm
    assert through_exam.alarms[:-1] == before_exam.alarms
    assert before_exam.state.next_alarm == through_exam.alarms[-1]
    assert through_exam.alarms[-1].at == exam
    assert through_exam.state.next_alarm is not None
    assert through_exam.state.next_alarm.at > exam
    assert all(a.at < b.at for a, b in zip(through_exam.alarms, through_exam.alarms[1:]))


def test_fast_forward_body_checkpoints_preserve_wake_and_meal_anchors() -> None:
    start = initial(seed=42)
    cutoff = at("2026-12-11T15:29")
    wake = at("2026-12-11T10:00")
    meal = at("2026-12-11T13:30")
    advance = advance_world(start, cutoff)
    history = dict(advance.body_history)

    assert advance.body_history[0] == (start.world_progress_at, start.body)
    assert history[wake].last_wake_at == wake
    assert history[wake].last_meal_at < wake
    assert history[meal].last_meal_at == meal
    assert history[meal].hunger == 0
    assert advance.state.body.last_meal_at == meal
    assert advance.state.body.hunger > 0


def test_live_wake_accepts_model_detail_without_moving_fixed_blocks() -> None:
    start = initial()
    assert start.next_alarm is not None
    wake = start.next_alarm.at
    fallback = advance_world(start, wake).state
    latest = fallback.blocks[len(start.blocks) :]
    flexible = next(block for block in latest if block.can_elaborate)
    title = "把明信片按颜色整理"
    proposed = tuple(
        block.model_copy(update={"title": title}) if block is flexible else block
        for block in latest
    )
    model_day = advance_world(start, wake, proposed_blocks=proposed)
    assert model_day.schedule_source == "model"
    assert any(block.title == title for block in model_day.state.blocks)
    hard = next(block for block in latest if block.kind == "hard_event")
    rejected = tuple(
        block.model_copy(update={"location": "图书馆"}) if block.key == hard.key else block
        for block in proposed
    )
    fallback_day = advance_world(start, wake, proposed_blocks=rejected)
    assert fallback_day.schedule_source == "template"
    assert fallback_day.state == fallback


@pytest.mark.parametrize(
    ("stamp", "kind"),
    [("00:00", "rest"), ("00:30", "rest"), ("02:30", "sleep")],
)
def test_origin_has_exactly_one_active_block(stamp: str, kind: str) -> None:
    state = initial()
    assert state.next_alarm is not None
    assert state.next_alarm.effect_key == "plan_day:2026-11-26"
    assert state.next_alarm.at == at("2026-11-26T08:00")
    now = at(f"2026-11-26T{stamp}")
    assert sum(block.start_at <= now < block.end_at for block in state.blocks) == 1
    block = active_block(state.blocks, now)
    assert block is not None and block.kind == kind
    assert block.wake_date == date(2026, 11, 25)
    if kind == "sleep":
        assert block.phone_availability == "unavailable"
        clipped = origin_blocks(
            now, wake_at=state.next_alarm.at, sleep_at=block.start_at, location="宿舍"
        )
        assert len(clipped) == 1 and clipped[0].start_at == now and clipped[0].kind == "sleep"


def test_ordinary_late_night_keeps_wake_date_and_delays_next_wake() -> None:
    state = advance_world(initial(), at("2026-11-27T11:00")).state
    old_day = date(2026, 11, 26)
    before_bed = active_block(state.blocks, at("2026-11-27T02:29"))
    sleep = active_block(state.blocks, at("2026-11-27T02:30"))
    next_day = active_block(state.blocks, at("2026-11-27T11:00"))
    assert before_bed is not None and before_bed.wake_date == old_day and before_bed.kind != "sleep"
    assert sleep is not None and sleep.wake_date == old_day and sleep.kind == "sleep"
    assert sleep.end_at == at("2026-11-27T11:00")
    assert next_day is not None and next_day.wake_date == date(2026, 11, 27)
    assert state.body.last_wake_at == at("2026-11-27T11:00")
    assert state.body.sleep_debt_minutes == 60
    assert all(
        block.end_at == following.start_at
        for block, following in zip(state.blocks, state.blocks[1:])
    )


def test_evening_origin_inside_sleep_starts_with_a_truncated_sleep_block() -> None:
    pack = load_character("lin-su", character_root=_TEST_CHARACTERS)
    origin = at("2026-11-26T23:30")
    calendar = pack.calendar.model_copy(update={"sleep_at": time(22), "first_wake_at": time(8)})
    local_pack = pack.model_copy(update={"origin_at": origin, "calendar": calendar})
    state = initial_world_state(local_pack, world_seed=1, rules_version=WORLD_RULES_VERSION)
    assert len(state.blocks) == 1
    sleep = state.blocks[0]
    assert (sleep.kind, sleep.start_at, sleep.end_at) == ("sleep", origin, at("2026-11-27T08:00"))
    assert state.next_alarm is not None and state.next_alarm.effect_key == "plan_day:2026-11-27"
    advanced = advance_world(state, sleep.end_at, pack=local_pack).state
    current = active_block(advanced.blocks, sleep.end_at)
    assert current is not None and current.wake_date == sleep.end_at.date()


def test_late_wake_cannot_cross_noon_hard_event_and_one_off_cancel_class() -> None:
    pack = load_character()
    hard = CalendarEventSpec(
        key="hard_noon",
        title="中午考试",
        start_at=at("2026-11-27T12:00"),
        end_at=at("2026-11-27T13:00"),
        hard=True,
        location="考场",
    )
    class_override = CalendarEventSpec(
        key="hard_thursday",
        title="当天补考",
        start_at=at("2026-11-26T14:00"),
        end_at=at("2026-11-26T15:00"),
        hard=True,
    )
    calendar = pack.calendar.model_copy(
        update={
            "wake_at": time(11, 30),
            "events": (hard, class_override),
        }
    )
    local_pack = pack.model_copy(update={"calendar": calendar})
    seeded = initial_world_state(local_pack, world_seed=1, rules_version=WORLD_RULES_VERSION)
    world = advance_world(seeded, hard.start_at, pack=local_pack).state
    assert [event.key for event in day_context(calendar, class_override.start_at).fixed_events] == [
        class_override.key
    ]
    current = active_block(world.blocks, hard.start_at)
    assert current is not None and current.event_key == hard.key and current.location == "考场"
    assert current.start_at == hard.start_at
    assert current.phone_availability == "unavailable"


def test_calendar_stages_exact_events_and_alternate_weekend_visits() -> None:
    calendar = load_character().calendar
    before_visit = day_context(calendar, at("2026-11-28T11:29"))
    during_visit = day_context(calendar, at("2026-11-28T11:30"))
    end_visit = day_context(calendar, at("2026-11-29T19:00"))
    assert before_visit.residence == end_visit.residence == "dorm"
    assert during_visit.residence == "home"
    assert day_context(calendar, date(2026, 12, 5)).home_visit is None
    exam_day = day_context(calendar, date(2026, 12, 12))
    assert exam_day.residence == "dorm" and exam_day.home_visit is None
    assert [(event.start_at, event.end_at) for event in exam_day.fixed_events] == [
        (at("2026-12-12T15:00"), at("2026-12-12T17:25")),
    ]

    for year_day, key in [
        (date(2026, 12, 19), "xiaoyu_kaoyan"),
        (date(2026, 12, 20), "xiaoyu_kaoyan"),
        (date(2027, 1, 4), "finals"),
        (date(2027, 1, 15), "finals"),
        (date(2027, 1, 18), "winter_home"),
        (date(2027, 2, 5), "new_years_eve"),
        (date(2027, 2, 6), "spring_festival"),
    ]:
        assert key in {event.key for event in day_context(calendar, year_day).events}
    assert day_context(calendar, date(2027, 1, 16)).phase != "finals"
    assert day_context(calendar, at("2027-01-18T00:00")).residence == "home"
    before_return = day_context(calendar, at("2027-02-20T23:59"))
    returned = day_context(calendar, at("2027-02-21T00:00"))
    assert before_return.residence == "home"
    assert (returned.residence, returned.semester) == ("dorm", "大四下学期")


def test_hard_blocks_get_nine_slots_intentions_move_in_order_and_keep_deferred() -> None:
    wake = at("2026-11-26T08:00")
    sleep = at("2026-11-26T21:00")
    next_wake = at("2026-11-27T08:00")
    events = tuple(
        CalendarEvent(
            key=f"hard_{hour}",
            title="必到活动",
            start_at=wake.replace(hour=hour),
            end_at=wake.replace(hour=hour + 1),
            hard=True,
        )
        for hour in (9, 11, 13, 15)
    )
    context = DayContext(
        day=wake.date(),
        phase="fall",
        semester=None,
        residence="dorm",
        events=events,
        home_visit=None,
    )
    first = PlannedIntention(
        key="first",
        target_date=wake.date(),
        confirmed_at=wake - timedelta(hours=2),
        plan_text="之前说过要去拿东西",
        preferred_at=time(13, 15),
    )
    second = PlannedIntention(
        key="second",
        target_date=wake.date(),
        confirmed_at=wake - timedelta(hours=1),
        plan_text="后来又说要去见朋友",
        preferred_at=time(13, 15),
        duration_minutes=120,
    )
    arguments = {
        "wake_at": wake,
        "sleep_at": sleep,
        "next_wake_at": next_wake,
        "body": BodyState(last_meal_at=wake),
        "intentions": (second, first),
    }
    planned = plan_day(context, **arguments)
    assert len(planned.blocks) == 10 and planned.blocks[-1].kind == "sleep"
    assert [item.event_key for item in planned.blocks if item.kind == "hard_event"] == [
        event.key for event in events
    ]
    assert [(item.key, item.status, item.scheduled_at) for item in planned.intentions] == [
        ("first", "scheduled", wake.replace(hour=14)),
        ("second", "deferred", None),
    ]
    first_routine = planned.blocks[0]
    assert first_routine.kind not in ("hard_event", "intention")
    suggestion = (first_routine.model_copy(update={"title": "在屋里理收据"}), *planned.blocks[1:])
    assert plan_day(context, proposed_blocks=suggestion, **arguments).blocks == suggestion
    assert plan_day(context, proposed_blocks=suggestion[1:], **arguments) == planned


def test_oversize_intention_cannot_eliminate_remaining_activity_blocks() -> None:
    wake = at("2026-12-06T08:00")
    sleep = at("2026-12-07T00:00")
    context = day_context(load_character("lin-su", character_root=_TEST_CHARACTERS).calendar, wake)
    all_day = PlannedIntention(
        key="whole_day",
        target_date=wake.date(),
        confirmed_at=wake - timedelta(days=1),
        plan_text="一次占满全部时间",
        duration_minutes=16 * 60,
    )
    plan = plan_day(
        context,
        wake_at=wake,
        sleep_at=sleep,
        next_wake_at=wake + timedelta(days=1),
        body=BodyState(last_meal_at=wake),
        intentions=(all_day,),
    )
    assert plan.intentions[0].status == "deferred"
    assert 5 <= len(plan.blocks) - 1 <= 8


def test_body_cycle_meals_weather_recovery_and_phone_multiplier() -> None:
    start = at("2026-12-10T08:00")
    body = BodyState(
        last_meal_at=start - timedelta(hours=5),
        last_wake_at=start,
        last_period_start_date=start.date(),
        cold_sensitivity=1.2,
    )
    indoors = project_body(body, start, temperature_c=9, precipitation_mm=4)
    outdoors = project_body(body, start, temperature_c=9, precipitation_mm=4, outdoors=True)
    assert outdoors.cold > indoors.cold and indoors.hunger > 50
    assert finish_meal(indoors, start).hunger == 0
    assert "肚子疼" in describe_body(indoors, start)
    assert all(
        project_body(
            body, start + timedelta(days=offset), temperature_c=20, precipitation_mm=0
        ).period_pain
        == expected
        for offset, expected in ((0, "high"), (1, "high"), (2, "none"), (30, "high"), (31, "high"))
    )
    next_day = start + timedelta(days=2)
    recovered = project_body(body, next_day, temperature_c=20, precipitation_mm=0)
    assert phone_interval_factor(indoors) > phone_interval_factor(recovered)
    ill = body.model_copy(
        update={
            "illness": IllnessState(
                kind="感冒",
                started_at=start,
                expected_end_at=next_day,
                severity="mild",
            )
        }
    )
    while_ill = project_body(
        ill, next_day - timedelta(seconds=1), temperature_c=20, precipitation_mm=0
    )
    assert while_ill.illness is not None
    assert "感冒" in describe_body(while_ill, next_day - timedelta(seconds=1))
    assert project_body(ill, next_day, temperature_c=20, precipitation_mm=0).illness is None

    late = at("2026-12-11T02:00")
    usual = at("2026-12-11T01:45")
    assert wake_delay_minutes(body, late, late + timedelta(hours=7), normal_sleep_at=usual) == 45
    assert wake_delay_minutes(body, late, late + timedelta(hours=1), normal_sleep_at=usual) == 120
    assert (
        wake_delay_minutes(
            body, late, late + timedelta(hours=1), normal_sleep_at=usual, hard_morning=True
        )
        == 0
    )


def test_fact_history_has_precise_cutovers_and_separate_subjects() -> None:
    state = advance_world(initial(), at("2027-02-21T00:00")).state
    for now, attempts, status in [
        (at("2026-12-12T14:59"), 2, "not_taken"),
        (at("2026-12-12T16:00"), 2, "in_exam"),
        (at("2026-12-12T17:25"), 3, "awaiting_result"),
    ]:
        facts = facts_at(state.facts, now, subject="self")
        assert (facts["cet6_attempts"].value, facts["cet6_status"].value) == (attempts, status)
    assert facts["cet6_attempts"].effective_from == now
    assert facts["cet6_attempts"].source_event_key == "storyline:cet6:exam_completed"
    exam_block = active_block(state.blocks, at("2026-12-12T16:00"))
    assert exam_block is not None and exam_block.end_at == now
    assert exam_block.phone_availability == "unavailable"
    before_return = at("2027-02-20T23:59")
    return_at = at("2027-02-21T00:00")
    assert facts_at(state.facts, before_return, subject="self")["residence"].value == "home"
    all_facts = all_facts_at(state.facts, return_at)
    assert all_facts["self", "semester"].value == "大四下学期"
    assert all_facts["self", "residence"].value == "dorm"
    assert all_facts["self", "winter_home"].value == "returned_to_campus"
    assert any(subject != "self" and key == "residence" for subject, key in all_facts)
    by_story = {story.key: story for story in state.storylines}
    assert by_story["winter_home"].started_at == return_at
    assert by_story["offer_decision"].branch in {"spring", "testing"}
    assert by_story["thesis_proposal"].stage == "submitted"
    assert by_story["xiaoyu_kaoyan"].stage == "exam_completed"
    assert by_story["cet6"].stage == "exam_completed"
    candidate = "我已经考过三次六级了"
    assert check_key_facts(candidate, facts_at(state.facts, at("2026-12-10T12:00"), subject="self"))
    assert not check_key_facts(
        candidate, facts_at(state.facts, at("2026-12-13T12:00"), subject="self")
    )


def test_director_every_sliding_window_and_required_exam_during_cooldown() -> None:
    state = advance_world(initial(seed=4), at("2027-03-08T23:00")).state
    daily = {
        state.world_progress_at.date() - timedelta(days=offset): {}
        for offset in range((state.world_progress_at.date() - date(2026, 11, 26)).days + 1)
    }
    optional = [event for event in state.events if event.source == "director"]
    for event in optional:
        counts = daily[event.at.date()]
        counts[event.severity] = counts.get(event.severity, 0) + 1
    days = sorted(daily)
    assert all(1 <= daily[day].get("minor", 0) <= 3 for day in days)
    for index, day in enumerate(days):
        if index >= 6:
            assert 1 <= sum(daily[d].get("medium", 0) for d in days[index - 6 : index + 1]) <= 2
        assert sum(daily[d].get("major", 0) for d in days[max(0, index - 29) : index + 1]) <= 1
    for index, event in enumerate(optional):
        assert event_allowed(event, optional[:index])
    exam_key = "calendar:cet6_exam"
    before_exam = at("2026-12-12T15:00")
    history = [event for event in state.events if event.at < before_exam]
    assert any(event.severity == "major" and event.valence == "negative" for event in history)
    assert negative_cooldown(history, before_exam)
    assert [event.at for event in state.events if event.effect_key == exam_key] == [before_exam]
    assert "storyline:cet6:exam_completed" in {event.effect_key for event in state.events}


def test_seventh_day_medium_falls_back_to_neutral_or_positive_under_buffer() -> None:
    now = at("2026-12-02T12:00")
    bad_major = WorldEvent(
        effect_key="recent_major",
        at=now - timedelta(days=1),
        source="director",
        summary="遇到一件坏事",
        severity="major",
        valence="negative",
    )
    bad_medium = WorldEvent(
        effect_key="recent_medium",
        at=now - timedelta(hours=2),
        source="director",
        summary="遇到一件坏事",
        severity="medium",
        valence="negative",
    )
    assert negative_cooldown((bad_medium,), bad_medium.at + timedelta(hours=23, minutes=59))
    assert not negative_cooldown((bad_medium,), bad_medium.at + timedelta(hours=24))
    assert negative_cooldown((bad_major,), bad_major.at + timedelta(hours=71, minutes=59))
    assert not negative_cooldown((bad_major,), bad_major.at + timedelta(hours=72))
    selected = direct_day(
        (bad_major,),
        now,
        origin_at=now - timedelta(days=6),
        world_seed=1,
        rules_version=WORLD_RULES_VERSION,
    )
    assert [event.valence for event in selected if event.severity == "medium"] in [
        ["neutral"],
        ["positive"],
    ]
    mandatory = WorldEvent(
        effect_key="milestone", at=now, source="storyline_milestone", summary="按时发生"
    )
    assert event_allowed(mandatory, (bad_major,))


def test_snapshot_json_reload_and_midnight_split_match_whole_world_state() -> None:
    before = at("2026-11-27T00:30")
    target = at("2026-12-13T08:00")
    intents = (
        PlannedIntention(
            key="on_time",
            target_date=date(2026, 11, 27),
            confirmed_at=before,
            plan_text="午饭前还书",
            preferred_at=time(11, 30),
        ),
        PlannedIntention(
            key="too_long",
            target_date=date(2026, 11, 28),
            confirmed_at=before,
            plan_text="没有空档",
            duration_minutes=3000,
        ),
        PlannedIntention(
            key="late_today",
            target_date=date(2026, 11, 28),
            confirmed_at=at("2026-11-28T13:17"),
            plan_text="今早再来不及",
        ),
    )

    def offline_weather(day: date) -> Weather:
        return Weather(day=day, temperature_c=7 + day.day / 5, precipitation_mm=2)

    kwargs = {"weather_for_day": offline_weather, "planned_intentions": intents}
    one_go = advance_world(initial(), target, **kwargs).state
    split = advance_world(initial(), before, **kwargs).state
    payload = split.to_json()
    assert WorldState.from_json(payload) == split
    two_part = advance_world(split, target, **kwargs).state
    del split
    reloaded = advance_world(WorldState.from_json(payload), target, **kwargs).state
    assert one_go == two_part == reloaded
    assert one_go.to_json() == two_part.to_json() == reloaded.to_json()
    assert advance_world(one_go, target, **kwargs).state == one_go
    assert one_go.world_progress_at == target
    assert one_go.next_alarm is not None and one_go.next_alarm.at > target
    assert [(item.key, item.status) for item in one_go.planned_intentions] == [
        ("on_time", "scheduled"),
        ("too_long", "deferred"),
        ("late_today", "scheduled"),
    ]
    assert {event.effect_key for event in one_go.events if event.source == "planning"} == {
        "intention:too_long:deferred",
    }
    for left, right in zip(one_go.blocks, one_go.blocks[1:]):
        assert left.end_at == right.start_at


def test_seed_bounds_and_data_version_are_validated() -> None:
    for invalid in (0, -1, 2**63, True):
        with pytest.raises(ValueError, match="world_seed"):
            initial(seed=invalid)
    assert initial(seed=2**63 - 1).world_seed == 2**63 - 1
    state = initial()
    stale = state.model_copy(update={"data_version": "old"})
    with pytest.raises(ValueError, match="数据版本不匹配"):
        advance_world(stale, at("2026-11-26T01:00"))


@pytest.mark.parametrize(
    ("before", "cutover", "later", "old_location", "new_location"),
    [
        ("2027-01-17T23:59", "2027-01-18T00:00", "2027-01-18T03:00", "宿舍", "家"),
        ("2027-02-20T23:59", "2027-02-21T00:00", "2027-02-21T03:00", "家", "宿舍"),
    ],
)
def test_residence_cutover_covers_previous_wake_date_and_sleep(
    before: str,
    cutover: str,
    later: str,
    old_location: str,
    new_location: str,
) -> None:
    state = advance_world(initial(), at(later)).state
    state = WorldState.from_json(state.to_json())
    old = active_block(state.blocks, at(before))
    crossing = active_block(state.blocks, at(cutover))
    sleeping = active_block(state.blocks, at(later))
    assert old is not None and old.location == old_location
    assert crossing is not None and crossing.location == new_location
    assert sleeping is not None and sleeping.location == new_location and sleeping.kind == "sleep"
    assert old.wake_date == crossing.wake_date == sleeping.wake_date == at(before).date()


@pytest.mark.parametrize(
    ("location_hint", "after_location"),
    [(None, "家"), ("宿舍", "宿舍")],
    ids=["inherits-residence", "explicit-location"],
)
def test_cross_midnight_intention_follows_residence_only_without_location_hint(
    location_hint: str | None, after_location: str
) -> None:
    confirmed = at("2027-01-17T12:00")
    before = at("2027-01-17T23:59")
    cutover = at("2027-01-18T00:00")
    intention = PlannedIntention(
        key="notes",
        target_date=confirmed.date(),
        confirmed_at=confirmed,
        preferred_at=time(23, 55),
        duration_minutes=10,
        plan_text="记笔记",
        location_hint=location_hint,
    )
    snapshot = advance_world(initial(), before, planned_intentions=(intention,)).state
    state = advance_world(WorldState.from_json(snapshot.to_json()), cutover).state
    assert state == advance_world(initial(), cutover, planned_intentions=(intention,)).state
    assert facts_at(state.facts, before, subject="self")["residence"].value == "dorm"
    assert facts_at(state.facts, cutover, subject="self")["residence"].value == "home"

    old = active_block(state.blocks, before)
    current = active_block(state.blocks, cutover)
    assert old is not None and old.intention_key == "notes" and old.location == "宿舍"
    assert current is not None and current.key == old.key
    assert current.start_at == at("2027-01-17T23:55")
    assert current.end_at == at("2027-01-18T00:05")
    assert current.wake_date == confirmed.date()
    assert current.location == after_location


def test_shared_schedule_validation_rejects_exertion_while_unwell() -> None:
    wake = at("2026-11-26T08:00")
    context = day_context(load_character().calendar, wake)
    body = BodyState(last_meal_at=wake, fatigue=100, period_pain="high")
    kwargs = {
        "wake_at": wake,
        "sleep_at": at("2026-11-27T01:30"),
        "next_wake_at": at("2026-11-27T10:00"),
        "body": body,
    }
    fallback = plan_day(context, **kwargs)
    candidate = tuple(
        block.model_copy(update={"title": "出去跑步", "kind": "walk", "outdoors": True})
        if block.kind == "rest"
        else block
        for block in fallback.blocks
    )
    assert any(block.kind == "walk" for block in candidate)
    assert any(block.kind == "hard_event" for block in fallback.blocks)
    assert plan_day(context, proposed_blocks=candidate, **kwargs) == fallback
    all_indoor = tuple(
        block.model_copy(update={"title": "玩会儿游戏", "kind": "leisure"})
        if block.kind == "rest"
        else block
        for block in fallback.blocks
    )
    assert not any(block.kind == "rest" or block.outdoors for block in all_indoor)
    assert plan_day(context, proposed_blocks=all_indoor, **kwargs) == fallback


def test_severe_body_keeps_rest_even_when_all_flexible_gaps_are_mealtimes() -> None:
    wake = at("2026-11-27T12:00")
    context = day_context(load_character().calendar, wake)
    plan = plan_day(
        context,
        wake_at=wake,
        sleep_at=at("2026-11-27T13:55"),
        next_wake_at=at("2026-11-28T09:00"),
        body=BodyState(last_meal_at=wake, fatigue=100),
    )
    assert {block.kind for block in plan.blocks} == {"meal", "rest", "sleep"}


def test_rules_version_mismatch_is_rejected_after_reload_before_replay() -> None:
    state = initial()
    outdated = WorldState.from_json(state.model_copy(update={"rules_version": "old"}).to_json())
    with pytest.raises(ValueError, match="规则版本"):
        advance_world(outdated, at("2026-11-26T12:00"))
    with pytest.raises(ValueError, match="规则版本"):
        initial_world_state(load_character(), world_seed=1, rules_version="other")


@pytest.mark.parametrize("stamp", ["08:00", "09:15", "12:00"])
def test_same_day_confirmation_fits_future_blocks_and_replays_identically(stamp: str) -> None:
    confirmed = at(f"2026-11-26T{stamp}")
    scheduled = at("2026-11-26T19:00")
    target = at("2026-11-27T03:00")
    intention = PlannedIntention(
        key="same_day",
        target_date=confirmed.date(),
        confirmed_at=confirmed,
        duration_minutes=15,
        plan_text="还书",
        preferred_at=time(19),
        location_hint="图书馆",
    )
    before = advance_world(initial(), confirmed - timedelta(seconds=1)).state
    already_advanced = advance_world(before, confirmed).state
    original = active_block(already_advanced.blocks, confirmed)
    one_go = advance_world(initial(), target, planned_intentions=(intention,)).state
    split = advance_world(before, confirmed, planned_intentions=(intention,)).state
    same_instant = advance_world(already_advanced, confirmed, planned_intentions=(intention,)).state
    assert split == same_instant
    reloaded = advance_world(WorldState.from_json(split.to_json()), target).state
    assert one_go == reloaded
    assert one_go.planned_intentions[0].scheduled_at == scheduled
    assert active_block(one_go.blocks, confirmed) == original
    new_block = active_block(one_go.blocks, scheduled)
    assert new_block is not None and new_block.intention_key == intention.key
    assert new_block.location == "图书馆"
    assert any(
        block.kind == "hard_event" and block.start_at == at("2026-11-26T13:30")
        for block in one_go.blocks
    )


def test_same_day_confirmation_at_capacity_preserves_schedule_and_records_deferral() -> None:
    pack = load_character()
    wake = at("2026-11-26T08:00")
    calendar = pack.calendar.model_copy(
        update={
            "events": tuple(
                CalendarEventSpec(
                    key=f"hard_{hour}",
                    title="必到活动",
                    start_at=wake.replace(hour=hour),
                    end_at=wake.replace(hour=hour + 1),
                    hard=True,
                )
                for hour in (9, 11, 13, 15)
            )
        }
    )
    local_pack = pack.model_copy(update={"calendar": calendar})
    opened = initial_world_state(local_pack, world_seed=1, rules_version=WORLD_RULES_VERSION)
    before = advance_world(opened, wake, pack=local_pack).state
    confirmed = wake + timedelta(minutes=30)
    intention = PlannedIntention(
        key="at_cap",
        target_date=wake.date(),
        confirmed_at=confirmed,
        duration_minutes=15,
        plan_text="还书",
        preferred_at=time(19),
    )
    after = advance_world(before, confirmed, pack=local_pack, planned_intentions=(intention,)).state
    assert sum(block.wake_date == wake.date() for block in before.blocks) == 10
    assert after.blocks == before.blocks
    assert after.planned_intentions[0].status == "deferred"
    assert [
        (event.at, event.effect_key) for event in after.events if event.source == "planning"
    ] == [
        (confirmed, "intention:at_cap:deferred"),
    ]
