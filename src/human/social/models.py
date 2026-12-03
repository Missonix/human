"""Immutable relationship, imprint and mood records shared by users and NPCs."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from math import isfinite
from typing import Literal
from uuid import UUID

from human.memory.models import AudiencePolicy
from human.memory.privacy import UNKNOWN_AUDIENCE
from human.memory.promises_logic import RelationshipTier


class RelationshipStage(StrEnum):
    STRANGER = "stranger"
    ACQUAINTANCE = "acquaintance"
    FRIEND = "friend"
    CLOSE_FRIEND = "close_friend"
    ROMANTIC_AMBIGUOUS = "romantic_ambiguous"
    DATING = "dating"
    COLD = "cold"
    DISGUSTED = "disgusted"
    BLOCKED = "blocked"


ROMANTIC_STAGES = frozenset({RelationshipStage.ROMANTIC_AMBIGUOUS, RelationshipStage.DATING})
NEGATIVE_STAGES = frozenset(
    {RelationshipStage.COLD, RelationshipStage.DISGUSTED, RelationshipStage.BLOCKED}
)
FRIEND_OR_CLOSER = ROMANTIC_STAGES | {RelationshipStage.FRIEND, RelationshipStage.CLOSE_FRIEND}

type RomanticIntent = Literal["none", "decline", "accept_ambiguous", "accept_dating"]


class SignalKind(StrEnum):
    REMEMBERED_HER = "remembered_her"
    COMPANIONSHIP = "companionship"
    EMPATHY_SUPPORT = "empathy_support"
    SHARED_EXPERIENCE = "shared_experience"
    HUMOR_CLICK = "humor_click"
    PROMISE_FULFILLED = "promise_fulfilled"
    PRAISE_FLATTERY = "praise_flattery"
    APOLOGY = "apology"
    BUSY_NOTICE = "busy_notice"
    PERFUNCTORY = "perfunctory"
    NEGLECT = "neglect"
    PROMISE_BROKEN = "promise_broken"
    BOUNDARY_PUSH = "boundary_push"
    MINOR_OFFENSE = "minor_offense"
    SEVERE_ABUSE = "severe_abuse"
    BETRAYAL = "betrayal"
    ROMANTIC_ADVANCE = "romantic_advance"
    MUTUAL_SPARK = "mutual_spark"
    BREAKUP = "breakup"
    AFFECTION_DECAY = "affection_decay"
    TRUST_RECOVERY = "trust_recovery"


@dataclass(frozen=True, slots=True)
class RelationshipCard:
    person_id: UUID
    stage: RelationshipStage = RelationshipStage.STRANGER
    familiarity: float = 0.0
    affection: float = 0.0
    trust: float = 15.0
    trust_ceiling: float = 100.0
    pre_betrayal_ceiling: float | None = None
    betrayal_at: datetime | None = None
    eligible_for_romance: bool = True
    high_affection_since: datetime | None = None
    dissatisfaction_warned_at: datetime | None = None
    busy_excuse_started_at: datetime | None = None
    busy_excuse_until: datetime | None = None
    busy_excuse_reason: str | None = None
    baseline_contact_hours: float = 168.0
    last_baseline_contact_at: datetime | None = None
    baseline_observed_hours: float = 0.0
    unexcused_silent_hours: float = 0.0
    billable_silent_hours: float = 0.0
    last_neglect_checked_at: datetime | None = None
    last_inbound_at: datetime | None = None
    last_outbound_at: datetime | None = None
    consecutive_unanswered: int = 0
    proactive_today_count: int = 0
    proactive_day: date | None = None
    blocked_at: datetime | None = None
    pending_unfriend_at: datetime | None = None
    unfriend_cancelled_at: datetime | None = None
    unfriended_at: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "stage", RelationshipStage(self.stage))
        if not (
            0 <= self.familiarity <= 100
            and -100 <= self.affection <= 100
            and 0 <= self.trust <= self.trust_ceiling <= 100
        ):
            raise ValueError("关系分越界或信任超过当前上限。")
        if (self.pre_betrayal_ceiling is None) != (self.betrayal_at is None) or (
            self.pre_betrayal_ceiling is not None
            and not self.trust_ceiling <= self.pre_betrayal_ceiling <= 100
        ):
            raise ValueError("背叛记录必须同时携带时刻和可恢复的原信任上限。")
        if not self.eligible_for_romance and self.stage in ROMANTIC_STAGES:
            raise ValueError("没有恋爱资格的联系人不能占用专一位置。")
        if not (
            isfinite(self.baseline_contact_hours)
            and self.baseline_contact_hours > 0
            and isfinite(self.unexcused_silent_hours)
            and self.unexcused_silent_hours >= 0
            and isfinite(self.baseline_observed_hours)
            and self.baseline_observed_hours >= 0
            and 0 <= self.billable_silent_hours <= self.unexcused_silent_hours
        ):
            raise ValueError("联系间隔和沉默时长必须是有效的小时数。")
        if min(self.consecutive_unanswered, self.proactive_today_count) < 0:
            raise ValueError("主动联络的计数不能为负数。")
        times = (
            self.betrayal_at,
            self.high_affection_since,
            self.dissatisfaction_warned_at,
            self.busy_excuse_started_at,
            self.busy_excuse_until,
            self.last_baseline_contact_at,
            self.last_neglect_checked_at,
            self.last_inbound_at,
            self.last_outbound_at,
            self.blocked_at,
            self.pending_unfriend_at,
            self.unfriend_cancelled_at,
            self.unfriended_at,
        )
        if any(at is not None and at.utcoffset() is None for at in times):
            raise ValueError("关系卡上的时间必须带时区。")
        start, end = self.busy_excuse_started_at, self.busy_excuse_until
        if (start is None) != (end is None) or (
            start is not None and end is not None and end <= start
        ):
            raise ValueError("忙碌豁免必须有有效的起止时间。")


@dataclass(frozen=True, slots=True)
class RelationshipImprint:
    text: str
    audience: AudiencePolicy
    created_at: datetime
    expires_at: datetime

    def __post_init__(self) -> None:
        if (
            not self.text.strip()
            or self.created_at.utcoffset() is None
            or self.expires_at.utcoffset() is None
            or self.expires_at <= self.created_at
        ):
            raise ValueError("情绪印记需要非空正文和有效的带时区期限。")


MAX_ACTIVE_IMPRINTS = 4


def active_imprints(
    imprints: Iterable[RelationshipImprint], now: datetime
) -> tuple[RelationshipImprint, ...]:
    """Keep the four newest active imprints for a relationship."""
    active = (imprint for imprint in imprints if imprint.created_at <= now < imprint.expires_at)
    return tuple(
        sorted(active, key=lambda imprint: imprint.created_at, reverse=True)[:MAX_ACTIVE_IMPRINTS]
    )


@dataclass(frozen=True, slots=True)
class MoodState:
    valence: float = 0.0
    calmness: float = 0.0
    energy: float = 0.0
    updated_at: datetime | None = None
    audience: AudiencePolicy = UNKNOWN_AUDIENCE
    reason: str | None = None

    def __post_init__(self) -> None:
        if any(
            not -1 <= dimension <= 1 for dimension in (self.valence, self.calmness, self.energy)
        ):
            raise ValueError("三维心情的取值必须在 -1 到 1 之间。")
        if self.updated_at is not None and self.updated_at.utcoffset() is None:
            raise ValueError("心情更新时间必须带时区。")


_M4_TIERS: dict[RelationshipStage, RelationshipTier] = {
    RelationshipStage.STRANGER: "stranger",
    RelationshipStage.ACQUAINTANCE: "acquaintance",
    RelationshipStage.FRIEND: "friend",
    RelationshipStage.CLOSE_FRIEND: "close_friend",
    RelationshipStage.ROMANTIC_AMBIGUOUS: "close_friend",
    RelationshipStage.DATING: "close_friend",
    RelationshipStage.COLD: "stranger",
    RelationshipStage.DISGUSTED: "stranger",
    RelationshipStage.BLOCKED: "stranger",
}


def stage_to_m4_tier(stage: RelationshipStage) -> RelationshipTier:
    return _M4_TIERS[stage]


@dataclass(frozen=True, slots=True)
class _InitialRelationship:
    stage: RelationshipStage
    familiarity: float
    affection: float
    trust: float
    trust_ceiling: float = 100.0
    eligible_for_romance: bool = True

    def card(self, person_id: UUID, baseline_contact_hours: float) -> RelationshipCard:
        return RelationshipCard(
            person_id,
            stage=self.stage,
            familiarity=self.familiarity,
            affection=self.affection,
            trust=self.trust,
            trust_ceiling=self.trust_ceiling,
            eligible_for_romance=self.eligible_for_romance,
            baseline_contact_hours=baseline_contact_hours,
        )


_TIER_INITIALS: dict[RelationshipTier, _InitialRelationship] = {
    "stranger": _InitialRelationship(RelationshipStage.STRANGER, 0, 0, 15),
    "acquaintance": _InitialRelationship(RelationshipStage.ACQUAINTANCE, 25, 12, 25),
    "friend": _InitialRelationship(RelationshipStage.FRIEND, 45, 32, 38),
    "close_friend": _InitialRelationship(RelationshipStage.CLOSE_FRIEND, 70, 60, 62),
}
_CLOSE_NPC = _InitialRelationship(RelationshipStage.CLOSE_FRIEND, 75, 68, 72)
_FAMILY_NPC = _InitialRelationship(
    RelationshipStage.CLOSE_FRIEND, 85, 75, 80, eligible_for_romance=False
)
_FRIEND_NPC = _InitialRelationship(RelationshipStage.FRIEND, 55, 35, 45)
_ACQUAINTANCE_NPC = _InitialRelationship(RelationshipStage.ACQUAINTANCE, 30, 15, 30)
_NPC_INITIALS = {
    "qiqi": _CLOSE_NPC,
    "ruolin": _CLOSE_NPC,
    "dad": _FAMILY_NPC,
    "mom": _FAMILY_NPC,
    "grandma": _FAMILY_NPC,
    "niangao": _FAMILY_NPC,
    "daju": _FAMILY_NPC,
    "xiaoyu": _FRIEND_NPC,
    "zhao_min": _FRIEND_NPC,
    "chen_zihao": _ACQUAINTANCE_NPC,
    "advisor": _ACQUAINTANCE_NPC,
    "counselor": _ACQUAINTANCE_NPC,
    "zhou_yi": _InitialRelationship(RelationshipStage.COLD, 65, -25, 20, trust_ceiling=45),
}


def initial_relationship_for_tier(
    person_id: UUID, tier: RelationshipTier = "stranger", *, baseline_contact_hours: float = 168.0
) -> RelationshipCard:
    return _TIER_INITIALS[tier].card(person_id, baseline_contact_hours)


def initial_relationship_for_npc(
    person_id: UUID, npc_key: str, *, baseline_contact_hours: float = 168.0
) -> RelationshipCard:
    """Apply a Jiang Haiyi seed profile, with the ordinary initial card for other keys."""
    initial = _NPC_INITIALS.get(npc_key, _TIER_INITIALS["stranger"])
    return initial.card(person_id, baseline_contact_hours)
