"""Pure models of the character's physical state."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from human.core.clock import TZ

type Score = Annotated[int, Field(ge=0, le=100)]
type PeriodPain = Literal["none", "high"]
MIN_SLEEP_MINUTES = 390


class IllnessState(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    started_at: AwareDatetime
    expected_end_at: AwareDatetime
    severity: Literal["mild", "moderate"]

    @model_validator(mode="after")
    def check_duration(self) -> IllnessState:
        if not timedelta(days=2) <= self.expected_end_at - self.started_at <= timedelta(days=4):
            raise ValueError("生病应持续 2–4 天")
        return self


class BodyState(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    fatigue: Score = 0
    sleep_debt_minutes: Annotated[int, Field(ge=0)] = 0
    last_wake_at: AwareDatetime | None = None
    last_late_minutes: Annotated[int, Field(ge=0)] = 0
    hunger: Score = 0
    last_meal_at: AwareDatetime
    cold: Score = 0
    cold_sensitivity: Annotated[float, Field(ge=0)] = 1.0
    period_cycle_days: Annotated[int, Field(ge=2)] = 30
    last_period_start_date: date | None = None
    period_pain: PeriodPain = "none"
    illness: IllnessState | None = None


def _period_start(state: BodyState, now: datetime) -> date | None:
    anchor = state.last_period_start_date
    today = now.astimezone(TZ).date()
    if anchor is None or today < anchor:
        return anchor
    return anchor + timedelta(
        days=((today - anchor).days // state.period_cycle_days) * state.period_cycle_days
    )


def _score(value: float) -> int:
    return max(0, min(100, round(value)))


def project_body(
    state: BodyState,
    now: datetime,
    *,
    temperature_c: float,
    precipitation_mm: float,
    outdoors: bool = False,
    sleeping: bool = False,
) -> BodyState:
    """Evaluate a time from durable sleep, meal, period and illness anchors."""
    hours_since_meal = (now - state.last_meal_at).total_seconds() / 3600
    last_period_start = _period_start(state, now)
    period_pain = (
        last_period_start is not None
        and 0 <= (now.astimezone(TZ).date() - last_period_start).days < 2
    )
    illness = state.illness
    if illness is not None and now >= illness.expected_end_at:
        illness = None
    ill = illness is not None and illness.started_at <= now
    awake_hours = 0.0
    if not sleeping and state.last_wake_at is not None:
        awake_hours = max(0.0, (now - state.last_wake_at).total_seconds() / 3600)
    fatigue = (
        max(0.0, awake_hours - 4) * 4
        + state.sleep_debt_minutes / 7
        + state.last_late_minutes / 5
        + (22 if period_pain else 0)
        + (18 if ill else 0)
    )
    chill = max(0.0, 18 - temperature_c) * (4 if outdoors else 2)
    dampness = min(precipitation_mm, 10) * (2 if outdoors else 0.5)
    return state.model_copy(
        update={
            "fatigue": _score(fatigue),
            "hunger": _score(hours_since_meal * 12),
            "cold": _score((chill + dampness) * state.cold_sensitivity),
            "period_pain": "high" if period_pain else "none",
            "last_period_start_date": last_period_start,
            "illness": illness,
        }
    )


def finish_meal(state: BodyState, at: datetime) -> BodyState:
    return state.model_copy(update={"last_meal_at": at, "hunger": 0})


def finish_sleep(
    state: BodyState, sleep_at: datetime, wake_at: datetime, *, normal_sleep_at: datetime
) -> BodyState:
    slept = int((wake_at - sleep_at).total_seconds() // 60)
    late = max(0, int((sleep_at - normal_sleep_at).total_seconds() // 60))
    debt = max(0, state.sleep_debt_minutes + MIN_SLEEP_MINUTES - slept) + late
    return state.model_copy(
        update={
            "last_wake_at": wake_at,
            "last_late_minutes": late,
            "sleep_debt_minutes": debt,
        }
    )


def wake_delay_minutes(
    state: BodyState,
    sleep_at: datetime,
    wake_at: datetime,
    *,
    normal_sleep_at: datetime,
    hard_morning: bool = False,
) -> int:
    if hard_morning:
        return 0
    planned_sleep = int((wake_at - sleep_at).total_seconds() // 60)
    lateness = int((sleep_at - normal_sleep_at).total_seconds() // 60)
    deficit = max(lateness, MIN_SLEEP_MINUTES - planned_sleep)
    if deficit <= 0:
        return 0
    return max(45, min(120, deficit + state.sleep_debt_minutes // 4))


def phone_interval_factor(state: BodyState) -> float:
    return (
        1.0
        + state.fatigue / 200
        + (0.5 if state.period_pain == "high" else 0)
        + (0.3 if state.illness is not None else 0)
    )


def describe_body(state: BodyState, now: datetime) -> str:
    symptoms = []
    period_start = _period_start(state, now)
    if period_start is not None and 0 <= (now.astimezone(TZ).date() - period_start).days < 2:
        symptoms.append("生理期头两天，肚子疼，没什么精神")
    if (
        state.illness is not None
        and state.illness.started_at <= now < state.illness.expected_end_at
    ):
        symptoms.append(state.illness.kind + "，身体不太舒服")
    if state.fatigue >= 50:
        symptoms.append("有点困")
    if state.hunger >= 55:
        symptoms.append("饿了")
    if state.cold >= 45:
        symptoms.append("觉得冷")
    return "，".join(symptoms) if symptoms else "身体没什么不舒服"
