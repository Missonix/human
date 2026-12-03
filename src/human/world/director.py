"""Optional event pacing and the mandatory calendar/storyline event envelope."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from human.core.clock import TZ
from human.core.relationship import RomanticIntent, SignalKind
from human.world.seed import effect_number

type EventSource = Literal["calendar", "storyline_milestone", "director", "planning", "browse"]
type Severity = Literal["minor", "medium", "major"]
type Valence = Literal["neutral", "positive", "negative"]


class WorldRelationshipSignal(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: SignalKind
    romantic_intent: RomanticIntent = "none"
    reason: str | None = Field(default=None, max_length=240)


class WorldEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    effect_key: str
    at: AwareDatetime
    source: EventSource
    summary: str
    severity: Severity | None = None
    valence: Valence = "neutral"
    illness_kind: str | None = None
    npc_key: str | None = None
    relationship_signal: WorldRelationshipSignal | None = None

    @model_validator(mode="after")
    def validate_source(self) -> WorldEvent:
        if (self.source == "director") != (self.severity is not None):
            raise ValueError("只有导演事件使用导演事件等级")
        if self.illness_kind is not None and (
            self.source != "director" or self.valence != "negative"
        ):
            raise ValueError("生病由负面导演事件触发")
        if self.relationship_signal is not None and not self.npc_key:
            raise ValueError("世界事件的关系信号必须绑定 NPC。")
        return self


def negative_cooldown(history: Iterable[WorldEvent], at: datetime) -> bool:
    for event in history:
        if event.source != "director" or event.valence != "negative" or event.at > at:
            continue
        if event.severity == "medium" and at - event.at < timedelta(days=1):
            return True
        if event.severity == "major" and at - event.at < timedelta(days=3):
            return True
    return False


def event_allowed(event: WorldEvent, history: Sequence[WorldEvent]) -> bool:
    if any(old.effect_key == event.effect_key for old in history):
        return False
    if event.source != "director":
        return True
    stage = event.severity
    if stage == "minor":
        today = event.at.astimezone(TZ).date()
        return (
            sum(
                old.source == "director"
                and old.severity == "minor"
                and old.at.astimezone(TZ).date() == today
                and old.at <= event.at
                for old in history
            )
            < 3
        )
    if event.valence == "negative" and negative_cooldown(history, event.at):
        return False
    days, cap = (7, 2) if stage == "medium" else (30, 1)
    return (
        sum(
            old.source == "director"
            and old.severity == stage
            and timedelta(0) <= event.at - old.at < timedelta(days=days)
            for old in history
        )
        < cap
    )


_EVENTS: dict[Severity, dict[Valence, str]] = {
    "minor": {
        "neutral": "今天碰到一件无关紧要的小事",
        "positive": "有件小事比预期顺利",
        "negative": "日常里出了个小岔子",
    },
    "medium": {
        "neutral": "熟人的安排有变化，得重新商量一下",
        "positive": "一件拖着没定的事有了好进展",
        "negative": "有点感冒，原先的安排需要缓一缓",
    },
    "major": {
        "neutral": "接下来一段时间的主要安排有了变动",
        "positive": "等了很久的事情总算有了好消息",
        "negative": "原本指望的一项重要安排突然落空",
    },
}
_VALENCES: tuple[Valence, ...] = ("neutral", "positive", "negative")


def direct_day(
    history: Sequence[WorldEvent],
    at: datetime,
    *,
    origin_at: datetime,
    world_seed: int,
    rules_version: str,
) -> tuple[WorldEvent, ...]:
    """Choose one day's optional events while honoring quotas and cooldowns."""
    day = at.astimezone(TZ).date()
    prefix = f"director:{day}"
    eligible = [
        event
        for event in history
        if event.source == "director" and timedelta(0) <= at - event.at < timedelta(days=30)
    ]
    emitted: list[WorldEvent] = []

    def roll(key: str) -> int:
        return effect_number(world_seed, rules_version, key)

    def emit(severity: Severity, index: int = 0, *, force: bool = False) -> None:
        key = f"{prefix}:{severity}:{index}"
        candidates = _VALENCES
        if force and negative_cooldown((*eligible, *emitted), at):
            candidates = _VALENCES[:2]
        valence = candidates[roll(key) % len(candidates)]
        event = WorldEvent(
            effect_key=key,
            at=at,
            source="director",
            severity=severity,
            valence=valence,
            summary=_EVENTS[severity][valence],
            illness_kind="感冒" if severity == "medium" and valence == "negative" else None,
        )
        if event_allowed(event, (*eligible, *emitted)):
            emitted.append(event)

    if roll(f"{prefix}:major:enabled") % 17 == 0:
        emit("major")
    last_six_days_have_medium = any(
        event.severity == "medium" and day - event.at.astimezone(TZ).date() <= timedelta(days=6)
        for event in eligible
    )
    force_medium = (
        day - origin_at.astimezone(TZ).date() >= timedelta(days=6) and not last_six_days_have_medium
    )
    if force_medium or roll(f"{prefix}:medium:enabled") % 5 == 0:
        emit("medium", force=force_medium)
    for index in range(1 + roll(f"{prefix}:minor:count") % 3):
        emit("minor", index)
    return tuple(emitted)
