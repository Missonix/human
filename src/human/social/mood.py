"""Mood projection, audience-safe descriptions, and reply pacing."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from math import cos, isfinite, tau
from typing import Protocol, runtime_checkable
from uuid import UUID

from human.body import BodyState
from human.config import SocialConfig, SocialMoodConfig
from human.core.clock import TZ
from human.memory.models import AudiencePolicy, TargetScene
from human.memory.privacy import is_visible_to
from human.social.models import NEGATIVE_STAGES, MoodState, RelationshipStage, SignalKind
from human.world.director import WorldEvent


def _bounded(value: float) -> float:
    return max(-1.0, min(1.0, value))


def _baseline(body: BodyState, now: datetime) -> tuple[float, float, float]:
    local = now.astimezone(TZ)
    hour = local.hour + local.minute / 60 + local.second / 3600
    daylight = cos(tau * (hour - 14) / 24)
    fatigue, hunger, cold = body.fatigue / 100, body.hunger / 100, body.cold / 100
    pain = body.period_pain == "high"
    ill = body.illness is not None and body.illness.started_at <= now < body.illness.expected_end_at
    return (
        _bounded(-0.10 * fatigue - 0.10 * hunger - 0.08 * cold - 0.14 * pain - 0.22 * ill),
        _bounded(0.06 * daylight - 0.10 * fatigue - 0.10 * hunger - 0.08 * cold - 0.16 * pain),
        _bounded(0.08 * daylight - 0.22 * fatigue - 0.04 * hunger - 0.06 * pain - 0.20 * ill),
    )


def project_mood(
    mood: MoodState, body: BodyState, now: datetime, config: SocialConfig
) -> MoodState:
    """Initialize an unanchored mood or rebound an anchored one toward today's baseline."""
    if now.utcoffset() is None:
        raise ValueError("心情投影时间必须带时区。")
    target_valence, target_calmness, target_energy = _baseline(body, now)
    if mood.updated_at is None:
        return MoodState(
            valence=target_valence, calmness=target_calmness, energy=target_energy, updated_at=now
        )
    hours = (now.astimezone(UTC) - mood.updated_at.astimezone(UTC)).total_seconds() / 3600
    if hours < 0:
        raise ValueError("心情投影时间不能早于已有状态。")

    def rebound(value: float, baseline: float, half_life_hours: float) -> float:
        retained = 2 ** (-hours / half_life_hours)
        return _bounded((1 - retained) * baseline + retained * value)

    return MoodState(
        valence=rebound(mood.valence, target_valence, config.mood.valence_half_life_hours),
        calmness=rebound(mood.calmness, target_calmness, config.mood.calmness_half_life_hours),
        energy=rebound(mood.energy, target_energy, config.mood.energy_half_life_hours),
        updated_at=now,
        audience=mood.audience,
        reason=mood.reason,
    )


def _apply_impulse(
    mood: MoodState,
    impulse: tuple[float, float, float],
    audience: AudiencePolicy,
    reason: str | None,
) -> MoodState:
    valence, calmness, energy = impulse
    return MoodState(
        valence=_bounded(mood.valence + valence),
        calmness=_bounded(mood.calmness + calmness),
        energy=_bounded(mood.energy + energy),
        updated_at=mood.updated_at,
        audience=audience,
        reason=reason,
    )


def apply_world_event_mood(
    mood: MoodState,
    event: WorldEvent,
    body: BodyState,
    config: SocialConfig,
    *,
    audience: AudiencePolicy,
) -> MoodState:
    """Apply one accepted event with the audience of its source."""
    projected = project_mood(mood, body, event.at, config)
    if event.valence == "neutral":
        return projected
    scale = {"minor": 0.18, "medium": 0.35, "major": 0.55}[event.severity or "minor"]
    impulse = (
        (scale, 0.30 * scale, 0.40 * scale)
        if event.valence == "positive"
        else (-scale, -0.80 * scale, -0.40 * scale)
    )
    return _apply_impulse(projected, impulse, audience, event.summary)


_RELATIONSHIP_IMPULSES: dict[SignalKind, tuple[float, float, float]] = {
    SignalKind.REMEMBERED_HER: (0.14, 0.08, 0.04),
    SignalKind.COMPANIONSHIP: (0.12, 0.10, 0.04),
    SignalKind.EMPATHY_SUPPORT: (0.16, 0.22, 0.02),
    SignalKind.SHARED_EXPERIENCE: (0.14, 0.05, 0.08),
    SignalKind.HUMOR_CLICK: (0.22, 0.08, 0.12),
    SignalKind.PROMISE_FULFILLED: (0.20, 0.15, 0.03),
    SignalKind.PRAISE_FLATTERY: (0.05, 0.02, 0.03),
    SignalKind.APOLOGY: (0.05, 0.15, 0.0),
    SignalKind.PERFUNCTORY: (-0.06, -0.03, -0.02),
    SignalKind.NEGLECT: (-0.08, -0.05, -0.03),
    SignalKind.PROMISE_BROKEN: (-0.22, -0.18, -0.06),
    SignalKind.BOUNDARY_PUSH: (-0.18, -0.22, -0.04),
    SignalKind.MINOR_OFFENSE: (-0.16, -0.24, -0.03),
    SignalKind.SEVERE_ABUSE: (-0.42, -0.48, -0.13),
    SignalKind.BETRAYAL: (-0.55, -0.50, -0.25),
    SignalKind.ROMANTIC_ADVANCE: (0.0, -0.08, 0.08),
    SignalKind.MUTUAL_SPARK: (0.22, 0.03, 0.18),
    SignalKind.BREAKUP: (-0.50, -0.30, -0.25),
}


def apply_relationship_mood(
    mood: MoodState,
    kind: SignalKind,
    body: BodyState,
    now: datetime,
    config: SocialConfig,
    *,
    audience: AudiencePolicy,
    reason: str | None = None,
    weight: float = 1.0,
) -> MoodState:
    """Apply an admitted signal using its scoring weight and audience."""
    if not isfinite(weight) or weight < 0:
        raise ValueError("关系信号对心情的影响权重必须为非负有限数。")
    projected = project_mood(mood, body, now, config)
    impulse = _RELATIONSHIP_IMPULSES.get(kind)
    if impulse is None or weight == 0:
        return projected
    valence, calmness, energy = impulse
    return _apply_impulse(
        projected, (weight * valence, weight * calmness, weight * energy), audience, reason
    )


def mood_glance_multiplier(mood: MoodState, config: SocialConfig) -> float:
    settings = config.mood
    if min(mood.calmness, mood.energy) <= settings.low_threshold:
        return settings.slow_glance_multiplier
    if min(mood.valence, mood.energy) >= settings.bright_threshold:
        return settings.bright_glance_multiplier
    return 1.0


@dataclass(frozen=True, slots=True)
class ReplyMessageBudget:
    preferred_min: int
    preferred_max: int
    max_messages: int
    guidance: str

    def __post_init__(self) -> None:
        if not 1 <= self.preferred_min <= self.preferred_max <= self.max_messages:
            raise ValueError("回复条数须满足 1 ≤ 建议下限 ≤ 建议上限 ≤ 最多条数。")


def reply_message_budget(
    mood: MoodState, stage: RelationshipStage, config: SocialConfig
) -> ReplyMessageBudget:
    settings = config.mood
    if stage in NEGATIVE_STAGES or mood.calmness <= settings.low_threshold:
        limits = settings.reply_tense
        tone = "话短一点，把要说的放在一起。"
    elif min(mood.valence, mood.energy) <= settings.low_threshold:
        limits = settings.reply_low
        tone = "有话简单说完就好，能一句说完就一句。"
    elif min(mood.valence, mood.energy) >= settings.bright_threshold:
        limits = settings.reply_bright
        tone = "这会儿有精神，想说的多就自然拆开，只有一句也不用硬凑。"
    else:
        limits = settings.reply_normal
        tone = "按平时的节奏回，每条说完一个意思。"
    preferred = (
        str(limits.preferred_min)
        if limits.preferred_min == limits.preferred_max
        else f"{limits.preferred_min} 到 {limits.preferred_max}"
    )
    return ReplyMessageBudget(
        limits.preferred_min,
        limits.preferred_max,
        limits.max_messages,
        f"{tone}想回的话，通常回 {preferred} 条。",
    )


class _KeyedMessage(Protocol):
    @property
    def key(self) -> str: ...


@runtime_checkable
class _OutboundPart(Protocol):
    @property
    def source_message_key(self) -> str: ...


def clamp_reply_messages[Message: _KeyedMessage | _OutboundPart](
    messages: Sequence[Message],
    budget: ReplyMessageBudget,
    *,
    protected_keys: frozenset[str] = frozenset(),
) -> tuple[Message, ...]:
    """After splitting, count actual outbound parts and keep every part of a protected key."""
    entries = [
        (
            message,
            (message.source_message_key if isinstance(message, _OutboundPart) else message.key)
            in protected_keys,
        )
        for message in messages
    ]
    free_slots = budget.max_messages - sum(protected for _, protected in entries)
    kept = []
    for message, protected in entries:
        if protected:
            kept.append(message)
        elif free_slots > 0:
            kept.append(message)
            free_slots -= 1
    return tuple(kept)


def describe_mood_for_peer(
    mood: MoodState,
    target_scene: TargetScene,
    target_members: frozenset[UUID] | None,
    *,
    config: SocialConfig | None = None,
    restricted: list[tuple[str, AudiencePolicy]] | None = None,
) -> str:
    settings = config.mood if config is not None else SocialMoodConfig()

    def phrase(value: float, low: str, neutral: str, high: str) -> str:
        if value <= settings.low_threshold:
            return low
        if value >= settings.bright_threshold:
            return high
        return neutral

    description = "，".join(
        (
            phrase(mood.valence, "有点低落", "心情一般", "心情挺好"),
            phrase(mood.calmness, "心里有点烦", "还算平静", "心里挺放松"),
            phrase(mood.energy, "没什么精神", "精神还行", "挺有精神"),
        )
    )
    if mood.reason and is_visible_to(mood.audience, target_scene, target_members):
        reason = " ".join(mood.reason.split())
        if reason:
            if restricted is not None and not mood.audience.is_general:
                restricted.append((reason, mood.audience))
            return f"{description}。影响你心情的事是「{reason}」。"
    return f"{description}。"
