"""Eligibility and deterministic ranking for ordinary proactive messages."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from uuid import UUID

from human.config import SocialConfig
from human.core.clock import TZ
from human.memory.models import AudiencePolicy
from human.memory.privacy import is_visible_to as is_visible_to
from human.social.models import (
    FRIEND_OR_CLOSER,
    ROMANTIC_STAGES,
    MoodState,
    RelationshipCard,
    RelationshipStage,
)
from human.world.schedule import PhoneAvailability


class ProactiveSource(StrEnum):
    SHARE_FEED = "share_feed"
    SHARE_SELF_EVENT = "share_self_event"
    MISS_PEER = "miss_peer"


_ELIGIBLE_STAGES = {
    ProactiveSource.SHARE_FEED: FRIEND_OR_CLOSER | {RelationshipStage.ACQUAINTANCE},
    ProactiveSource.SHARE_SELF_EVENT: FRIEND_OR_CLOSER,
    ProactiveSource.MISS_PEER: ROMANTIC_STAGES | {RelationshipStage.CLOSE_FRIEND},
}


@dataclass(frozen=True, slots=True)
class ProactiveCandidate:
    target_person_id: UUID
    source: ProactiveSource
    source_id: str
    cue: str
    audience: AudiencePolicy
    strength: float = 0.75

    def __post_init__(self) -> None:
        if not self.source_id.strip() or not self.cue.strip() or not 0 <= self.strength <= 1:
            raise ValueError("主动念头需要来源编号、提示文字和 0 到 1 之间的素材强度。")


@dataclass(frozen=True, slots=True)
class ProactiveContext:
    card: RelationshipCard
    mood: MoodState
    phone_availability: PhoneAvailability
    now: datetime
    global_today_count: int = 0
    last_proactive_at: datetime | None = None

    def __post_init__(self) -> None:
        if self.global_today_count < 0:
            raise ValueError("当日主动轮数不能为负。")
        if self.now.utcoffset() is None or (
            self.last_proactive_at is not None and self.last_proactive_at.utcoffset() is None
        ):
            raise ValueError("主动念头时间必须带时区。")


@dataclass(frozen=True, slots=True)
class ScoredProactiveCandidate:
    candidate: ProactiveCandidate
    willingness: float


def proactive_source_eligible(candidate: ProactiveCandidate, card: RelationshipCard) -> bool:
    """Check the intended peer, audience and source-specific stage together."""
    return (
        candidate.target_person_id == card.person_id
        and candidate.source in _ELIGIBLE_STAGES
        and card.stage in _ELIGIBLE_STAGES[candidate.source]
        and (candidate.source == ProactiveSource.MISS_PEER or candidate.audience.is_general)
        and is_visible_to(candidate.audience, "private", frozenset({card.person_id}))
    )


def _ordinary_proactive_allowed(context: ProactiveContext, config: SocialConfig) -> bool:
    card, mood, now = context.card, context.mood, context.now
    settings = config.proactive
    today_count = (
        card.proactive_today_count if card.proactive_day == now.astimezone(TZ).date() else 0
    )
    last = context.last_proactive_at
    return (
        context.phone_availability in ("normal", "free")
        and min(mood.valence, mood.calmness, mood.energy) >= settings.minimum_mood
        and today_count < settings.per_person_daily_limit
        and context.global_today_count < settings.global_daily_limit
        and card.consecutive_unanswered < settings.max_consecutive_unanswered
        and (
            last is None
            or now.astimezone(UTC) - last.astimezone(UTC)
            >= timedelta(hours=settings.cooldown_hours)
        )
    )


def _score_visible_candidate(
    candidate: ProactiveCandidate, context: ProactiveContext, config: SocialConfig
) -> ScoredProactiveCandidate | None:
    card, mood = context.card, context.mood
    if not proactive_source_eligible(candidate, card):
        return None
    relationship_fit = (card.familiarity + (card.affection + 100) / 2 + card.trust) / 300
    mood_fit = (mood.valence + mood.calmness + mood.energy + 3) / 6
    available = 1.0 if context.phone_availability == "free" else 0.7
    willingness = (
        0.40 * candidate.strength + 0.25 * relationship_fit + 0.20 * mood_fit + 0.15 * available
    ) * config.proactive.unanswered_decay**card.consecutive_unanswered
    if willingness < config.proactive.minimum_willingness:
        return None
    return ScoredProactiveCandidate(candidate, willingness)


def score_proactive_candidate(
    candidate: ProactiveCandidate, context: ProactiveContext, config: SocialConfig
) -> ScoredProactiveCandidate | None:
    """Rank one eligible source against a snapshot of send-time limits."""
    if not _ordinary_proactive_allowed(context, config):
        return None
    return _score_visible_candidate(candidate, context, config)


def select_proactive_candidate(
    candidates: Iterable[ProactiveCandidate], context: ProactiveContext, config: SocialConfig
) -> ScoredProactiveCandidate | None:
    """Pick one eligible source for this peer with stable ties across scans."""
    if not _ordinary_proactive_allowed(context, config):
        return None
    scores = (
        score
        for candidate in candidates
        if (score := _score_visible_candidate(candidate, context, config)) is not None
    )
    return min(
        scores,
        key=lambda score: (
            -score.willingness,
            score.candidate.source,
            score.candidate.source_id,
            score.candidate.cue,
            score.candidate.audience.scope_key,
        ),
        default=None,
    )
