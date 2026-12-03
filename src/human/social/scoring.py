"""Pure relationship transitions. The caller owns source validation and ledger deduplication."""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from math import isfinite
from typing import Literal
from uuid import UUID

from human.config import RelationshipSignalScore, SocialConfig, StageScores
from human.core.clock import TZ
from human.social.models import (
    FRIEND_OR_CLOSER,
    NEGATIVE_STAGES,
    ROMANTIC_STAGES,
    RelationshipCard,
    RelationshipStage,
    RomanticIntent,
    SignalKind,
    initial_relationship_for_tier,
)

_HOURS_PER_DAY = 24.0
_SECONDS_PER_HOUR = 3600.0
_UNCLOSE_STAGES = frozenset({RelationshipStage.STRANGER, RelationshipStage.ACQUAINTANCE})
_ORDINARY_STAGES = (
    RelationshipStage.STRANGER,
    RelationshipStage.ACQUAINTANCE,
    RelationshipStage.FRIEND,
    RelationshipStage.CLOSE_FRIEND,
)
_ROMANTIC_SIGNALS = frozenset({SignalKind.ROMANTIC_ADVANCE, SignalKind.MUTUAL_SPARK})
_HARM_SIGNALS = frozenset(
    {
        SignalKind.BOUNDARY_PUSH,
        SignalKind.MINOR_OFFENSE,
        SignalKind.SEVERE_ABUSE,
        SignalKind.BETRAYAL,
    }
)
_RECONCILIATION_SIGNALS = frozenset(
    {
        SignalKind.REMEMBERED_HER,
        SignalKind.COMPANIONSHIP,
        SignalKind.EMPATHY_SUPPORT,
        SignalKind.SHARED_EXPERIENCE,
        SignalKind.HUMOR_CLICK,
        SignalKind.PROMISE_FULFILLED,
    }
)
_SYSTEM_SETTLEMENTS = frozenset(
    {SignalKind.NEGLECT, SignalKind.AFFECTION_DECAY, SignalKind.TRUST_RECOVERY}
)

type BusyNoticeMode = Literal["merge", "replace", "clear"]


@dataclass(frozen=True, slots=True)
class RelationshipChange:
    person_id: UUID
    kind: SignalKind
    applied_world_time: datetime
    delta_familiarity: float
    delta_affection: float
    delta_trust: float
    delta_trust_ceiling: float
    stage_before: RelationshipStage
    stage_after: RelationshipStage
    reason: str
    weight: float = 1.0

    @property
    def romantic_slot_released(self) -> bool:
        return self.stage_before in ROMANTIC_STAGES and self.stage_after not in ROMANTIC_STAGES


@dataclass(frozen=True, slots=True)
class RelationshipResult:
    card: RelationshipCard
    change: RelationshipChange | None


@dataclass(frozen=True, slots=True)
class NeglectSettlement(RelationshipResult):
    added_unexcused_hours: float = 0.0
    billable_hours: float = 0.0
    changes: tuple[RelationshipChange, ...] = ()


def _world_time(at: datetime) -> datetime:
    if at.utcoffset() is None:
        raise ValueError("关系结算需要带时区的世界时间。")
    return at.astimezone(TZ)


def romantic_slot_available(person_id: UUID, romantic_slot_person_id: UUID | None) -> bool:
    return romantic_slot_person_id is None or romantic_slot_person_id == person_id


def can_enter_blocked(
    card: RelationshipCard,
    kind: SignalKind,
    event_time: datetime,
    config: SocialConfig,
    *,
    affection_after: float,
) -> bool:
    if card.stage == RelationshipStage.BLOCKED:
        return False
    if kind == SignalKind.SEVERE_ABUSE and card.stage in _UNCLOSE_STAGES:
        return True
    warned_at = card.dissatisfaction_warned_at
    if warned_at is None or event_time <= warned_at:
        return False
    return (card.stage == RelationshipStage.DISGUSTED and kind in _HARM_SIGNALS) or (
        affection_after <= config.stages.blocked_enter_affection
        and (affection_after < card.affection or kind in _HARM_SIGNALS)
    )


def _meets(card: RelationshipCard, threshold: StageScores) -> bool:
    return (
        card.familiarity >= threshold.familiarity
        and card.affection >= threshold.affection
        and card.trust >= threshold.trust
    )


def _change(
    before: RelationshipCard,
    after: RelationshipCard,
    kind: SignalKind,
    now: datetime,
    reason: str,
    weight: float = 1.0,
) -> RelationshipChange:
    return RelationshipChange(
        before.person_id,
        kind,
        now,
        after.familiarity - before.familiarity,
        after.affection - before.affection,
        after.trust - before.trust,
        after.trust_ceiling - before.trust_ceiling,
        before.stage,
        after.stage,
        reason,
        weight,
    )


def _affection_clock(
    card: RelationshipCard, now: datetime, config: SocialConfig
) -> RelationshipCard:
    eligible = (
        card.eligible_for_romance
        and card.stage not in NEGATIVE_STAGES
        and card.affection >= config.stages.romantic_ambiguous.promote.affection
    )
    since = (card.high_affection_since or now) if eligible else None
    return replace(card, high_affection_since=since)


def _finish_stage(
    card: RelationshipCard,
    stage: RelationshipStage,
    now: datetime,
    config: SocialConfig,
) -> RelationshipCard:
    changes = replace(card, stage=stage)
    if stage in FRIEND_OR_CLOSER and card.stage not in FRIEND_OR_CLOSER:
        changes = replace(changes, dissatisfaction_warned_at=None)
    if stage == RelationshipStage.BLOCKED and card.stage != RelationshipStage.BLOCKED:
        changes = replace(
            changes,
            blocked_at=now,
            pending_unfriend_at=now + timedelta(hours=config.offense.unfriend_delay_hours),
        )
    return _affection_clock(changes, now, config)


def _has_reconciled(
    history: tuple[RelationshipChange, ...], now: datetime, config: SocialConfig
) -> bool:
    cold_since = max(
        (
            event.applied_world_time
            for event in history
            if event.stage_after == RelationshipStage.COLD
            and (event.stage_before != RelationshipStage.COLD or event.kind in _HARM_SIGNALS)
        ),
        default=None,
    )
    apology_at = max(
        (
            event.applied_world_time
            for event in history
            if event.kind == SignalKind.APOLOGY
            and event.stage_before == RelationshipStage.COLD
            and (cold_since is None or event.applied_world_time >= cold_since)
        ),
        default=None,
    )
    if apology_at is None or now - apology_at < timedelta(hours=config.stages.cold_reconcile_hours):
        return False
    positive_at = sorted(
        event.applied_world_time.astimezone(TZ)
        for event in history
        if event.applied_world_time > apology_at
        and event.stage_before == RelationshipStage.COLD
        and event.kind in _RECONCILIATION_SIGNALS
        and max(event.delta_affection, event.delta_trust, event.delta_familiarity) > 0
    )
    positive_at.append(now)
    positive_days = {positive_at[0].date()}
    session_gap = timedelta(hours=config.neglect.contact_session_gap_hours)
    for previous, current in zip(positive_at, positive_at[1:], strict=False):
        if current - previous >= session_gap:
            positive_days.add(current.date())
    return len(positive_days) >= config.stages.cold_reconcile_positive_days


def _negative_stage(
    before: RelationshipCard,
    card: RelationshipCard,
    kind: SignalKind,
    now: datetime,
    config: SocialConfig,
    history: tuple[RelationshipChange, ...],
    *,
    event_time: datetime,
) -> tuple[RelationshipStage, str] | None:
    stage, stages = card.stage, config.stages
    if can_enter_blocked(before, kind, event_time, config, affection_after=card.affection):
        bypass = kind == SignalKind.SEVERE_ABUSE and stage in _UNCLOSE_STAGES
        return RelationshipStage.BLOCKED, "severe_abuse_direct" if bypass else "warned_and_worsened"
    if kind == SignalKind.BREAKUP and stage in ROMANTIC_STAGES:
        return RelationshipStage.COLD, "breakup"
    if card.affection <= stages.disgusted_enter_affection and card.affection < before.affection:
        return RelationshipStage.DISGUSTED, "disgusted_threshold"
    if stage == RelationshipStage.DISGUSTED:
        if kind in _RECONCILIATION_SIGNALS and card.affection >= stages.disgusted_exit_affection:
            return RelationshipStage.COLD, "disgusted_reconciliation"
        return stage, kind.value
    if stage == RelationshipStage.COLD:
        if (
            kind in _RECONCILIATION_SIGNALS
            and card.affection >= stages.cold_exit_affection
            and (
                card.affection > before.affection
                or card.trust > before.trust
                or card.familiarity > before.familiarity
            )
            and _has_reconciled(history, now, config)
        ):
            return RelationshipStage.ACQUAINTANCE, "cold_reconciliation"
        return stage, kind.value
    if card.affection <= stages.cold_enter_affection:
        return RelationshipStage.COLD, "cold_threshold"
    if kind in _HARM_SIGNALS:
        since = now - timedelta(days=config.offense.cold_window_days)
        count = sum(
            event.kind in _HARM_SIGNALS and event.applied_world_time > since for event in history
        )
        if count + 1 >= config.offense.cold_after_count:
            return RelationshipStage.COLD, "repeated_boundary_harm"
    return None


def _ordinary_stage(
    card: RelationshipCard,
    kind: SignalKind,
    config: SocialConfig,
) -> tuple[RelationshipStage, str]:
    index = _ORDINARY_STAGES.index(card.stage)
    thresholds = (config.stages.acquaintance, config.stages.friend, config.stages.close_friend)
    retention = _retention(card.stage, config)
    if retention is not None and not _meets(card, retention[0]):
        return retention[1], retention[2]
    if index + 1 < len(_ORDINARY_STAGES) and kind in _RECONCILIATION_SIGNALS | _ROMANTIC_SIGNALS:
        promoted = _ORDINARY_STAGES[index + 1]
        if _meets(card, thresholds[index].promote):
            return promoted, "passed_promotion_threshold"
    return card.stage, kind.value


def _retention(
    stage: RelationshipStage, config: SocialConfig
) -> tuple[StageScores, RelationshipStage, str] | None:
    stages = config.stages
    if stage == RelationshipStage.DATING:
        return stages.dating.retain, RelationshipStage.ROMANTIC_AMBIGUOUS, "dating_cooling"
    lower = {
        RelationshipStage.ACQUAINTANCE: (stages.acquaintance.retain, RelationshipStage.STRANGER),
        RelationshipStage.FRIEND: (stages.friend.retain, RelationshipStage.ACQUAINTANCE),
        RelationshipStage.CLOSE_FRIEND: (stages.close_friend.retain, RelationshipStage.FRIEND),
    }.get(stage)
    return (*lower, "below_retention_threshold") if lower is not None else None


def _stage_after(
    before: RelationshipCard,
    card: RelationshipCard,
    kind: SignalKind,
    now: datetime,
    config: SocialConfig,
    history: tuple[RelationshipChange, ...],
    *,
    event_time: datetime,
    romantic_intent: RomanticIntent = "none",
    romantic_slot_person_id: UUID | None = None,
) -> tuple[RelationshipStage, str]:
    negative = _negative_stage(before, card, kind, now, config, history, event_time=event_time)
    if negative is not None:
        return negative

    stage, stages = card.stage, config.stages
    slot_available = romantic_slot_available(card.person_id, romantic_slot_person_id)
    if stage == RelationshipStage.DATING:
        if not _meets(card, stages.dating.retain):
            return RelationshipStage.ROMANTIC_AMBIGUOUS, "dating_cooling"
        return stage, kind.value
    if stage == RelationshipStage.ROMANTIC_AMBIGUOUS:
        if (
            kind == SignalKind.MUTUAL_SPARK
            and romantic_intent == "accept_dating"
            and romantic_slot_person_id == card.person_id
            and _meets(card, stages.romantic_ambiguous.retain)
            and _meets(card, stages.dating.promote)
        ):
            return RelationshipStage.DATING, "mutual_dating_confirmation"
        return stage, kind.value

    since = card.high_affection_since
    if (
        stage == RelationshipStage.CLOSE_FRIEND
        and card.eligible_for_romance
        and kind in _ROMANTIC_SIGNALS
        and romantic_intent == "accept_ambiguous"
        and _meets(card, stages.romantic_ambiguous.promote)
        and since is not None
        and now - since >= timedelta(days=stages.romantic_qualifying_days)
    ):
        if not slot_available:
            return stage, "romantic_slot_occupied"
        return RelationshipStage.ROMANTIC_AMBIGUOUS, "mutual_ambiguous_intent"
    return _ordinary_stage(card, kind, config)


def _apply_score(
    before: RelationshipCard,
    kind: SignalKind,
    now: datetime,
    config: SocialConfig,
    scores: tuple[float, float, float],
    history: tuple[RelationshipChange, ...] = (),
    *,
    event_time: datetime,
    reason: str | None = None,
    weight: float = 1.0,
    romantic_intent: RomanticIntent = "none",
    romantic_slot_person_id: UUID | None = None,
) -> RelationshipResult:
    familiarity, affection, trust = scores
    betrayal = kind == SignalKind.BETRAYAL
    ceiling = (
        before.trust_ceiling * config.betrayal.post_ratio if betrayal else before.trust_ceiling
    )
    scored = replace(
        before,
        familiarity=min(100.0, before.familiarity + familiarity),
        affection=max(-100.0, min(100.0, before.affection + affection)),
        trust=max(0.0, min(ceiling, before.trust + trust)),
        trust_ceiling=ceiling,
        pre_betrayal_ceiling=before.trust_ceiling if betrayal else before.pre_betrayal_ceiling,
        betrayal_at=now if betrayal else before.betrayal_at,
    )
    scored = _affection_clock(scored, now, config)
    stage, stage_reason = _stage_after(
        before,
        scored,
        kind,
        now,
        config,
        history,
        event_time=event_time,
        romantic_intent=romantic_intent,
        romantic_slot_person_id=romantic_slot_person_id,
    )
    updated = _finish_stage(scored, stage, now, config)
    audit_reason = reason if stage_reason == kind.value and reason else stage_reason
    return RelationshipResult(updated, _change(before, updated, kind, now, audit_reason, weight))


def _flattery(
    history: tuple[RelationshipChange, ...],
    now: datetime,
    config: SocialConfig,
    recent_count: int | None,
    lifetime_affection: float | None,
) -> tuple[float, float]:
    flattery = config.flattery
    previous = tuple(event for event in history if event.kind == SignalKind.PRAISE_FLATTERY)
    if recent_count is None:
        start = now - timedelta(days=flattery.window_days)
        recent_count = sum(event.applied_world_time > start for event in previous)
    if lifetime_affection is None:
        lifetime_affection = sum(max(event.delta_affection, 0.0) for event in previous)
    if recent_count < 0 or not isfinite(lifetime_affection) or lifetime_affection < 0:
        raise ValueError("夸奖历史计数与累计好感必须是非负有限数值。")
    factor = max(flattery.min_multiplier, 1 / (1 + flattery.decay_per_use * recent_count))
    remaining = flattery.affection_cap - lifetime_affection
    return factor, max(0.0, remaining)


def _apply_busy_notice(
    card: RelationshipCard,
    now: datetime,
    mode: BusyNoticeMode,
    until: datetime | None,
    reason: str | None,
) -> RelationshipResult:
    if mode == "clear":
        updated = replace(
            card, busy_excuse_started_at=None, busy_excuse_until=None, busy_excuse_reason=None
        )
    else:
        if until is None or _world_time(until) <= now:
            raise ValueError("忙碌报备需要晚于报备时间的结束时刻。")
        start = now
        old_start, old_end = card.busy_excuse_started_at, card.busy_excuse_until
        if (
            mode == "merge"
            and old_start is not None
            and old_end is not None
            and old_start <= until
            and now <= old_end
        ):
            start = min(now, old_start)
            until = max(until, old_end)
        updated = replace(
            card, busy_excuse_started_at=start, busy_excuse_until=until, busy_excuse_reason=reason
        )
    kind = SignalKind.BUSY_NOTICE
    return RelationshipResult(updated, _change(card, updated, kind, now, reason or kind.value))


def apply_relationship_signal(
    card: RelationshipCard,
    kind: SignalKind,
    now: datetime,
    config: SocialConfig,
    *,
    event_time: datetime | None = None,
    history: Iterable[RelationshipChange] = (),
    recent_praise_count: int | None = None,
    lifetime_praise_affection: float | None = None,
    romantic_intent: RomanticIntent = "none",
    romantic_slot_person_id: UUID | None = None,
    busy_until: datetime | None = None,
    busy_mode: BusyNoticeMode = "merge",
    reason: str | None = None,
) -> RelationshipResult:
    """Score a newly admitted signal using the already applied ledger history.

    Use `now` for settlement and audit. A signal can only follow a delivered warning
    if its source event happened after delivery. Either praise aggregate may be
    loaded from the ledger independently of the supplied history.
    """
    applied_at = _world_time(now)
    event_time = applied_at if event_time is None else _world_time(event_time)
    if kind in _SYSTEM_SETTLEMENTS:
        raise ValueError(f"{kind} 必须通过专用的冷落或日结算入口处理。")
    if card.stage == RelationshipStage.BLOCKED:
        return RelationshipResult(card, None)
    if kind == SignalKind.BUSY_NOTICE:
        return _apply_busy_notice(card, applied_at, busy_mode, busy_until, reason)

    previous = tuple(
        event
        for event in history
        if event.person_id == card.person_id and event.applied_world_time <= applied_at
    )
    base: RelationshipSignalScore = getattr(config.signal_scores, kind.value)
    familiarity, affection, trust = base.familiarity, base.affection, base.trust
    weight = 1.0
    if kind == SignalKind.PRAISE_FLATTERY:
        factor, remaining = _flattery(
            previous, applied_at, config, recent_praise_count, lifetime_praise_affection
        )
        applied = min(affection * factor, remaining, 100.0 - card.affection)
        weight = applied / affection if affection else 0.0
        affection = applied
    elif kind == SignalKind.APOLOGY:
        affection = min(affection, config.apology.max_affection)
        trust = min(trust, config.apology.max_trust)
    return _apply_score(
        card,
        kind,
        applied_at,
        config,
        (familiarity, affection, trust),
        previous,
        event_time=event_time,
        reason=reason,
        weight=weight,
        romantic_intent=romantic_intent,
        romantic_slot_person_id=romantic_slot_person_id,
    )


def _hours_between(start: datetime, end: datetime) -> float:
    return max(0.0, (end - start).total_seconds() / _SECONDS_PER_HOUR)


def _next_neglect_transition(
    card: RelationshipCard, when: datetime, rate: float, config: SocialConfig
) -> tuple[float, RelationshipStage, str] | None:
    """Find the next transition in billable hours at this stage's current rate."""
    stages = config.stages
    candidates: list[tuple[float, RelationshipStage, str]] = []
    if card.dissatisfaction_warned_at is not None and card.dissatisfaction_warned_at <= when:
        hours = max(0.0, card.affection - stages.blocked_enter_affection) / rate
        candidates.append((hours, RelationshipStage.BLOCKED, "warned_and_worsened"))
    if card.stage != RelationshipStage.COLD:
        if card.affection <= stages.disgusted_enter_affection:
            candidates.append((0.0, RelationshipStage.DISGUSTED, "disgusted_threshold"))
        hours = max(0.0, card.affection - stages.cold_enter_affection) / rate
        candidates.append((hours, RelationshipStage.COLD, "cold_threshold"))
        hours = max(0.0, config.neglect.cold_after_billable_hours - card.billable_silent_hours)
        candidates.append((hours, RelationshipStage.COLD, "sustained_neglect"))
        retention = _retention(card.stage, config)
        if retention is not None:
            scores, stage, reason = retention
            hours = max(0.0, card.affection - scores.affection) / rate
            if card.familiarity < scores.familiarity or card.trust < scores.trust:
                hours = 0.0
            candidates.append((hours, stage, reason))
    return min(candidates, key=lambda candidate: candidate[0], default=None)


def _unexcused_windows(
    card: RelationshipCard, start: datetime, end: datetime
) -> Iterable[tuple[datetime, datetime]]:
    excused_start, excused_end = card.busy_excuse_started_at, card.busy_excuse_until
    windows = (
        ((start, min(end, excused_start)), (max(start, excused_end), end))
        if excused_start is not None and excused_end is not None
        else ((start, end),)
    )
    for left, right in windows:
        if right <= left:
            continue
        warned_at = card.dissatisfaction_warned_at
        if warned_at is not None and left < warned_at < right:
            yield left, warned_at
            left = warned_at
        yield left, right


def _settle_unexcused_window(
    card: RelationshipCard, start: datetime, end: datetime, config: SocialConfig
) -> tuple[RelationshipCard, float, float, list[RelationshipChange]]:
    neglect = config.neglect
    rules = {
        RelationshipStage.ACQUAINTANCE: neglect.acquaintance,
        RelationshipStage.FRIEND: neglect.friend,
        RelationshipStage.CLOSE_FRIEND: neglect.close_friend,
        RelationshipStage.ROMANTIC_AMBIGUOUS: neglect.romantic_ambiguous,
        RelationshipStage.DATING: neglect.dating,
        RelationshipStage.COLD: neglect.cold,
    }
    remaining = _hours_between(start, end)
    billable = weighted = 0.0
    changes: list[RelationshipChange] = []
    while remaining > 0:
        rule = rules.get(card.stage)
        if rule is None:  # No charges accrue in stranger, disgusted or blocked.
            card = replace(card, unexcused_silent_hours=card.unexcused_silent_hours + remaining)
            break
        threshold = max(rule.min_hours, card.baseline_contact_hours * neglect.ratio)
        free = min(remaining, max(0.0, threshold - card.unexcused_silent_hours))
        card = replace(card, unexcused_silent_hours=card.unexcused_silent_hours + free)
        remaining -= free
        if remaining <= 0:
            break

        # Only the newly billable interval can affect the score. A transition
        # splits that interval so the next stage's thresholds and rate take effect.
        rate = neglect.daily_affection_penalty * rule.weight / _HOURS_PER_DAY
        boundary = (
            _next_neglect_transition(card, end - timedelta(hours=remaining), rate, config)
            if rate > 0
            else None
        )
        if boundary is not None and (
            boundary[0] < remaining
            or (
                boundary[0] == remaining
                and boundary[2] not in {"below_retention_threshold", "dating_cooling"}
            )
        ):
            charged, stage, reason = boundary
        else:
            charged, stage, reason = remaining, card.stage, SignalKind.NEGLECT.value
        remaining -= charged
        at = end - timedelta(hours=remaining)
        after = replace(
            card,
            affection=max(-100.0, card.affection - charged * rate),
            unexcused_silent_hours=card.unexcused_silent_hours + charged,
            billable_silent_hours=card.billable_silent_hours + charged,
        )
        after = _finish_stage(after, stage, at, config)
        changes.append(_change(card, after, SignalKind.NEGLECT, at, reason, rule.weight))
        billable += charged
        weighted += charged * rule.weight
        card = after
    return card, billable, weighted, changes


def settle_neglect_interval(
    card: RelationshipCard, start_at: datetime, end_at: datetime, config: SocialConfig
) -> NeglectSettlement:
    """Bill new unexcused silence, splitting at stage transitions inside a catch-up."""
    start, end = _world_time(start_at), _world_time(end_at)
    if card.last_neglect_checked_at is not None:
        start = max(start, card.last_neglect_checked_at)
    if end <= start:
        return NeglectSettlement(card, None)

    checked = replace(card, last_neglect_checked_at=end)
    last_contact = card.last_inbound_at or card.last_outbound_at
    if last_contact is None:
        return NeglectSettlement(checked, None)

    billable = weighted = 0.0
    changes: list[RelationshipChange] = []
    for left, right in _unexcused_windows(card, max(start, last_contact), end):
        checked, charged, weighted_charge, segment = _settle_unexcused_window(
            checked, left, right, config
        )
        billable += charged
        weighted += weighted_charge
        changes.extend(segment)
    change = None
    if changes:
        reason = next(
            (
                change.reason
                for change in reversed(changes)
                if change.stage_before != change.stage_after
            ),
            SignalKind.NEGLECT.value,
        )
        change = _change(
            card, checked, SignalKind.NEGLECT, end, reason, weighted / billable if billable else 0.0
        )
    return NeglectSettlement(
        checked,
        change,
        checked.unexcused_silent_hours - card.unexcused_silent_hours,
        billable,
        tuple(changes),
    )


def settle_inbound(card: RelationshipCard, at: datetime, config: SocialConfig) -> NeglectSettlement:
    """Settle silence on every inbound and sample contact intervals once per independent round."""
    at = _world_time(at)
    start = card.last_neglect_checked_at or card.last_inbound_at or card.last_outbound_at or at
    if at < start:
        return NeglectSettlement(card, None)
    settled = settle_neglect_interval(card, start, at, config)

    baseline = card.baseline_contact_hours
    anchor = card.last_baseline_contact_at or card.last_inbound_at
    observed = card.baseline_observed_hours + settled.card.unexcused_silent_hours
    if anchor is None:
        anchor, observed = at, 0.0
    elif (
        _hours_between(card.last_inbound_at or anchor, at)
        >= config.neglect.contact_session_gap_hours
    ):
        if observed > 0:
            baseline += (observed - baseline) * config.neglect.baseline_smoothing
        anchor, observed = at, 0.0

    updated = replace(
        settled.card,
        baseline_contact_hours=baseline,
        last_baseline_contact_at=anchor,
        baseline_observed_hours=observed,
        unexcused_silent_hours=0.0,
        billable_silent_hours=0.0,
        last_neglect_checked_at=at,
        last_inbound_at=at,
        consecutive_unanswered=0,
    )
    return replace(settled, card=updated)


def validate_neglect_calibration(config: SocialConfig) -> None:
    """Check the configured seven-day behavior through raw rates and actual transitions."""
    error = "7 天冷落须使熟人扣分大于零，且密友扣分至少为熟人的两倍。"
    neglect = config.neglect
    if neglect.daily_affection_penalty == 0:
        raise ValueError(error)
    daily_baseline = 24.0 * neglect.ratio
    acq_raw = max(0.0, 168.0 - max(neglect.acquaintance.min_hours, daily_baseline)) * (
        neglect.acquaintance.weight
    )
    close_raw = max(0.0, 168.0 - max(neglect.close_friend.min_hours, daily_baseline)) * (
        neglect.close_friend.weight
    )
    if not 0 < acq_raw <= close_raw / 2:
        raise ValueError(error)
    at = datetime(2026, 1, 1, tzinfo=TZ)
    end = at + timedelta(days=7)
    person = UUID(int=0)
    acquaintance = replace(
        initial_relationship_for_tier(person, "acquaintance", baseline_contact_hours=24),
        last_inbound_at=at,
    )
    close_friend = replace(
        initial_relationship_for_tier(person, "close_friend", baseline_contact_hours=24),
        last_inbound_at=at,
    )
    acquaintance_loss = (
        acquaintance.affection
        - settle_neglect_interval(acquaintance, at, end, config).card.affection
    )
    close_loss = (
        close_friend.affection
        - settle_neglect_interval(close_friend, at, end, config).card.affection
    )
    if not 0 < acquaintance_loss <= close_loss / 2:
        raise ValueError(error)


def decay_affection(
    card: RelationshipCard, now: datetime, config: SocialConfig
) -> RelationshipResult:
    """Apply the affection component of one deduplicated local-day settlement."""
    now = _world_time(now)
    if card.stage == RelationshipStage.BLOCKED:
        return RelationshipResult(card, None)
    policy = config.affection_decay
    baseline = getattr(policy.baselines, card.stage.value)
    drift = (baseline - card.affection) * policy.daily_rate
    if drift == 0:
        return RelationshipResult(card, None)
    return _apply_score(
        card, SignalKind.AFFECTION_DECAY, now, config, (0.0, drift, 0.0), event_time=now
    )


def recover_trust_ceiling(
    card: RelationshipCard,
    now: datetime,
    config: SocialConfig,
    *,
    had_positive_maintenance: bool,
    had_new_harm: bool,
) -> RelationshipResult:
    """Apply one deduplicated local day's positive maintenance to the ceiling only."""
    now = _world_time(now)
    anchor, betrayed = card.pre_betrayal_ceiling, card.betrayal_at
    if (
        card.stage == RelationshipStage.BLOCKED
        or anchor is None
        or betrayed is None
        or card.trust_ceiling >= anchor
        or had_new_harm
        or not had_positive_maintenance
    ):
        return RelationshipResult(card, None)
    days_since = (now.date() - betrayed.astimezone(TZ).date()).days
    if days_since <= 0:
        return RelationshipResult(card, None)
    policy = config.betrayal
    if days_since <= policy.guarded_days:
        guarded_ceiling = anchor * policy.guarded_ratio
        post_ceiling = anchor * policy.post_ratio
        increment = (guarded_ceiling - post_ceiling) / policy.guarded_days
        ceiling = min(
            guarded_ceiling, card.trust_ceiling + increment * policy.guarded_recovery_scale
        )
        reason = "guarded_trust_recovery"
    else:
        ceiling = min(anchor, card.trust_ceiling + anchor * policy.later_recovery_ratio_per_day)
        reason = "gradual_trust_recovery"
    if ceiling <= card.trust_ceiling:
        return RelationshipResult(card, None)
    updated = replace(card, trust_ceiling=ceiling)
    return RelationshipResult(
        updated, _change(card, updated, SignalKind.TRUST_RECOVERY, now, reason)
    )


def explain_relationship(changes: Iterable[RelationshipChange]) -> tuple[str, ...]:
    """Render the applied ledger without recomputing historical scores or stage decisions."""
    return tuple(
        f"{event.applied_world_time.astimezone(TZ).isoformat()} {event.kind.value} "
        f"{event.stage_before.value} → {event.stage_after.value} "
        f"熟悉 {event.delta_familiarity:+.2f} / 好感 {event.delta_affection:+.2f} / "
        f"信任 {event.delta_trust:+.2f} / 上限 {event.delta_trust_ceiling:+.2f} "
        f"({event.reason})"
        for event in sorted(changes, key=lambda event: event.applied_world_time)
    )
