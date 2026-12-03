"""Pure projections for learned words, their deliveries, and mentioned people."""

from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID

from human.config import MemoryEvolutionConfig
from human.core.clock import TZ
from human.core.events import EventType
from human.memory.consistency import facts_at
from human.memory.models import (
    AudiencePolicy,
    BitemporalFact,
    LearnedTerm,
    PersonMention,
    ScopedPersonProfile,
    SourceScene,
    TargetScene,
    TermExposure,
    VisibilityScope,
)
from human.memory.privacy import is_visible_to
from human.memory.tokenizer import contains_normalized_term, normalize_term

_DEFAULTS = MemoryEvolutionConfig()
_WEEK = timedelta(days=7)


def _session_key(conversation_id: UUID, first_message_id: UUID) -> str:
    return f"{conversation_id}:{first_message_id}"


def _same_round(earlier: datetime, later: datetime, gap: timedelta) -> bool:
    return (
        earlier.astimezone(TZ).date() == later.astimezone(TZ).date()
        and later.astimezone(UTC) - earlier.astimezone(UTC) < gap
    )


@dataclass(frozen=True, slots=True)
class InboundObservation:
    conversation_id: UUID
    source_message_id: UUID
    observed_world_time: datetime
    audience: AudiencePolicy


@dataclass(frozen=True, slots=True)
class InboundSessionMembership:
    observation: InboundObservation
    session_key: str


def resolve_inbound_sessions(
    observations: Iterable[InboundObservation],
    *,
    as_of: datetime,
    settings: MemoryEvolutionConfig = _DEFAULTS,
) -> dict[UUID, InboundSessionMembership]:
    """Connect adjacent inbound messages in timestamp order, independent of ingest order.

    Supply the trusted inbound history for every relevant conversation, including
    messages that carry no term exposure or person mention. A late bridge may merge
    two previous rounds. Persisted exposure and mention keys are not used here.
    """
    by_id: dict[UUID, InboundObservation] = {}
    for observation in observations:
        if observation.observed_world_time > as_of:
            continue
        observed = by_id.setdefault(observation.source_message_id, observation)
        if observed != observation:
            raise ValueError("同一入站消息的交流轮次证据不一致。")

    gap = timedelta(minutes=settings.term_session_gap_minutes)
    ordered = sorted(
        by_id.values(),
        key=lambda observation: (
            observation.conversation_id,
            observation.observed_world_time.astimezone(UTC),
            observation.source_message_id,
        ),
    )
    memberships: dict[UUID, InboundSessionMembership] = {}
    previous: InboundObservation | None = None
    key = ""
    for observation in ordered:
        if (
            previous is None
            or previous.conversation_id != observation.conversation_id
            or not _same_round(previous.observed_world_time, observation.observed_world_time, gap)
        ):
            key = _session_key(observation.conversation_id, observation.source_message_id)
        memberships[observation.source_message_id] = InboundSessionMembership(observation, key)
        previous = observation
    return memberships


def _require_session_key(
    sessions: Mapping[UUID, InboundSessionMembership], message_id: UUID, audience: AudiencePolicy
) -> str:
    membership = sessions.get(message_id)
    if membership is None:
        raise ValueError(f"入站历史缺少消息 {message_id}。")
    if membership.observation.audience != audience:
        raise ValueError(f"入站消息 {message_id} 的历史与证据受众不一致。")
    return membership.session_key


def _public_source(audience: AudiencePolicy) -> bool:
    return (
        audience.visibility_scope == VisibilityScope.PUBLIC
        and audience.source_scene == SourceScene.PUBLIC
    )


def _restricted_source(audience: AudiencePolicy) -> bool:
    return audience.visibility_scope == VisibilityScope.AUDIENCE and audience.source_scene in (
        SourceScene.PRIVATE,
        SourceScene.GROUP,
    )


def accepted_term_exposures(
    term: LearnedTerm, exposures: Iterable[TermExposure], *, as_of: datetime
) -> tuple[TermExposure, ...]:
    """Keep unique same-bucket evidence through the requested world time."""
    public = _public_source(term.audience)
    if term.origin != "learned" or not (public or _restricted_source(term.audience)):
        return ()
    accepted: dict[tuple[str, str], TermExposure] = {}
    for exposure in sorted(exposures, key=lambda item: item.observed_world_time):
        source = exposure.source_origin_key.strip()
        item_id = exposure.source_item_id.strip()
        if (
            exposure.term_id != term.term_id
            or exposure.audience != term.audience
            or exposure.observed_world_time > as_of
            or not source
            or not item_id
            or not contains_normalized_term(
                term.normalized_term, normalize_term(exposure.excerpt_text)
            )
        ):
            continue
        if public:
            if exposure.source_kind != "public_source" or not exposure.is_public_source:
                continue
            key = (source, item_id)
        else:
            if exposure.source_kind != "inbound_message":
                continue
            # An inbound message ID is unique within the character, regardless of aliases.
            try:
                key = ("", str(UUID(item_id)))
            except ValueError:
                continue
        accepted.setdefault(key, exposure)
    return tuple(accepted.values())


def _remaining_slots(now: datetime, event_times: Iterable[datetime], cap: int) -> int:
    return max(0, cap - sum(now - _WEEK < event_time <= now for event_time in event_times))


def _can_adopt(
    term: LearnedTerm,
    evidence: tuple[TermExposure, ...],
    settings: MemoryEvolutionConfig,
) -> bool:
    if _public_source(term.audience):
        sources = {exposure.source_origin_key.strip() for exposure in evidence}
        return len(sources) >= settings.term_public_adopt_sources
    threshold = (
        settings.term_reactivate_exposures
        if term.status == "faded"
        else settings.term_private_adopt_exposures
    )
    session_keys = {exposure.session_key for exposure in evidence}
    return len(evidence) >= threshold and len(session_keys) >= settings.term_private_adopt_sessions


@dataclass(frozen=True, slots=True)
class TermChange:
    term: LearnedTerm
    event: EventType | None = None


def evolve_terms(
    terms: Iterable[LearnedTerm],
    exposures: Iterable[TermExposure],
    *,
    role_fit_term_ids: Collection[UUID],
    recent_adoptions: Iterable[datetime],
    now: datetime,
    inbound_observations: Iterable[InboundObservation],
    settings: MemoryEvolutionConfig = _DEFAULTS,
) -> tuple[TermChange, ...]:
    """Project bedtime changes for one character using persisted, trusted evidence.

    Supply one timestamp per adoption event, including reactivations, and complete
    exposure histories for the input buckets. The inbound history must cover every
    inbound exposure through now. Persist each change with its event.
    """
    sessions = resolve_inbound_sessions(inbound_observations, as_of=now, settings=settings)
    by_term: defaultdict[UUID, list[TermExposure]] = defaultdict(list)
    for exposure in exposures:
        if exposure.source_kind == "inbound_message" and exposure.observed_world_time <= now:
            message_id = UUID(exposure.source_item_id.strip())
            session_key = _require_session_key(sessions, message_id, exposure.audience)
            exposure = replace(exposure, session_key=session_key)
        by_term[exposure.term_id].append(exposure)
    evidence_by_term = {
        term: accepted_term_exposures(term, by_term.get(term.term_id, ()), as_of=now)
        for term in terms
        if term.origin == "learned"
    }
    ordered_terms = sorted(
        evidence_by_term,
        key=lambda term: (
            evidence_by_term[term][0].observed_world_time if evidence_by_term[term] else now,
            term.normalized_term,
            term.audience.scope_key,
            term.term_id,
        ),
    )
    slots = _remaining_slots(now, recent_adoptions, settings.term_weekly_adopt_cap)
    age_limit = timedelta(days=settings.term_fade_days)
    changes: list[TermChange] = []
    for term in ordered_terms:
        evidence = evidence_by_term[term]
        last_seen = term.last_seen_world_time
        if evidence:
            last_observed = evidence[-1].observed_world_time
            if last_seen is None or last_observed > last_seen:
                last_seen = last_observed
        updated = replace(term, last_seen_world_time=last_seen)
        if term.status == "adopted":
            activity = (last_seen, term.last_used_world_time)
            last_activity = max((time for time in activity if time is not None), default=None)
            if last_activity is not None and now - last_activity > age_limit:
                changes.append(
                    TermChange(replace(updated, status="faded", faded_at=now), EventType.TERM_FADED)
                )
                continue
        elif term.term_id in role_fit_term_ids and slots:
            if term.status == "faded":
                faded_at = term.faded_at
                evidence = tuple(
                    exposure
                    for exposure in evidence
                    if faded_at is not None and exposure.observed_world_time > faded_at
                )
            if evidence and _can_adopt(term, evidence, settings):
                # The public branch's evidence contains only explicit public excerpts.
                changes.append(
                    TermChange(
                        replace(
                            updated,
                            status="adopted",
                            example_text=evidence[-1].excerpt_text,
                            adopted_at=now,
                            faded_at=None,
                        ),
                        EventType.TERM_ADOPTED,
                    )
                )
                slots -= 1
                continue
        if updated != term:
            changes.append(TermChange(updated))
    return tuple(changes)


def select_prompt_terms(
    terms: Iterable[LearnedTerm],
    target_scene: TargetScene,
    current_members: frozenset[UUID] | None,
    *,
    now: datetime,
    settings: MemoryEvolutionConfig = _DEFAULTS,
) -> tuple[LearnedTerm, ...]:
    """Apply cooldown to all visible buckets for a spelling before choosing one."""
    visible: defaultdict[str, list[LearnedTerm]] = defaultdict(list)
    for term in terms:
        if (
            term.origin == "learned"
            and term.status == "adopted"
            and term.normalized_term
            and is_visible_to(term.audience, target_scene, current_members)
        ):
            visible[term.normalized_term].append(term)
    cutoff = now - timedelta(hours=settings.term_cooldown_hours)
    chosen: list[LearnedTerm] = []
    for _, group in sorted(visible.items()):
        if any(
            term.last_used_world_time is not None and term.last_used_world_time > cutoff
            for term in group
        ):
            continue
        chosen.append(
            min(
                group,
                key=lambda term: (
                    term.audience.visibility_scope != VisibilityScope.PUBLIC,
                    term.audience.scope_key,
                    term.term_id,
                ),
            )
        )
    return tuple(chosen[: settings.term_prompt_max_items])


@dataclass(frozen=True, slots=True)
class OutboxTermUse:
    outbox_id: UUID
    term_id: UUID
    applied: bool = False


def bind_outbox_term_uses(
    outbox_id: UUID, body: str, selected_terms: Iterable[LearnedTerm]
) -> tuple[OutboxTermUse, ...]:
    """Bind a rendered reply to the injected buckets whose terms appear in its text."""
    normalized_body = normalize_term(body)
    used_ids = {
        term.term_id
        for term in selected_terms
        if term.origin == "learned"
        and term.status == "adopted"
        and contains_normalized_term(term.normalized_term, normalized_body)
    }
    return tuple(OutboxTermUse(outbox_id, term_id) for term_id in sorted(used_ids))


def apply_term_delivery(
    term: LearnedTerm, use: OutboxTermUse, delivered_at: datetime
) -> tuple[LearnedTerm, OutboxTermUse]:
    """Return the exact term update and receipt marker to persist atomically."""
    if term.term_id != use.term_id or term.origin != "learned":
        raise ValueError("词条用词回执必须绑定到原始词条桶。")
    if use.applied:
        return term, use
    last_used = term.last_used_world_time
    latest = delivered_at if last_used is None else max(last_used, delivered_at)
    return (
        replace(term, use_count=term.use_count + 1, last_used_world_time=latest),
        replace(use, applied=True),
    )


def candidate_person_bucket(display_name: str, audience: AudiencePolicy) -> tuple[str, str]:
    return normalize_term(display_name), audience.scope_key


def scoped_person_profile(
    profiles: Iterable[ScopedPersonProfile], person_id: UUID, audience: AudiencePolicy
) -> ScopedPersonProfile | None:
    """Find the profile in the exact bucket selected by the conversation."""
    if not (audience.is_general or _restricted_source(audience)):
        return None
    return next(
        (
            profile
            for profile in profiles
            if profile.person_id == person_id and profile.audience == audience
        ),
        None,
    )


@dataclass(frozen=True, slots=True)
class PersonCandidate:
    """Profile plus the promotion status for a mentioned NPC."""

    profile: ScopedPersonProfile
    status: Literal["candidate", "active"] = "candidate"


@dataclass(frozen=True, slots=True)
class PersonChange:
    candidate: PersonCandidate
    event: EventType | None = None


def _count_mentions(
    profile: ScopedPersonProfile,
    mentions: Iterable[PersonMention],
) -> ScopedPersonProfile | None:
    evidence: dict[UUID, PersonMention] = {}
    for mention in sorted(mentions, key=lambda item: item.observed_world_time):
        if mention.audience == profile.audience:
            evidence.setdefault(mention.source_message_id, mention)
    if not evidence:
        return None
    return replace(
        profile,
        mention_count=len(evidence),
        mention_sessions=len({mention.session_key for mention in evidence.values()}),
        last_mentioned_world_time=max(mention.observed_world_time for mention in evidence.values()),
    )


def promote_people(
    candidates: Iterable[PersonCandidate],
    mentions: Iterable[PersonMention],
    facts: Iterable[BitemporalFact],
    *,
    recent_promotions: Iterable[datetime],
    now: datetime,
    inbound_observations: Iterable[InboundObservation],
    settings: MemoryEvolutionConfig = _DEFAULTS,
) -> tuple[PersonChange, ...]:
    """Promote from same-bucket inbound mentions or current facts for one character.

    The inbound history must cover every inbound mention through now. Without
    supplied mentions, a current fact can still promote an unchanged profile.
    """
    sessions = resolve_inbound_sessions(inbound_observations, as_of=now, settings=settings)
    by_person: defaultdict[UUID, list[PersonMention]] = defaultdict(list)
    for mention in mentions:
        if mention.is_inbound and mention.observed_world_time <= now:
            session_key = _require_session_key(
                sessions, mention.source_message_id, mention.audience
            )
            by_person[mention.person_id].append(replace(mention, session_key=session_key))
    live_fact_subjects = {
        (fact.subject_person_id, fact.audience) for fact in facts_at(facts, now, now)
    }
    slots = _remaining_slots(now, recent_promotions, settings.person_weekly_promote_cap)
    ordered = sorted(
        set(candidates),
        key=lambda item: (
            *candidate_person_bucket(item.profile.display_name, item.profile.audience),
            item.profile.person_id,
        ),
    )
    changes: list[PersonChange] = []
    for candidate in ordered:
        profile = candidate.profile
        if candidate.status != "candidate" or not (
            _public_source(profile.audience) or _restricted_source(profile.audience)
        ):
            continue
        recounted = _count_mentions(profile, by_person.get(profile.person_id, ()))
        updated = recounted if recounted is not None else profile
        has_mentions = (
            recounted is not None
            and recounted.mention_count >= settings.person_promote_mentions
            and recounted.mention_sessions >= settings.person_promote_sessions
        )
        has_fact = (profile.person_id, profile.audience) in live_fact_subjects
        if slots and (has_mentions or has_fact):
            changes.append(
                PersonChange(PersonCandidate(updated, "active"), EventType.PERSON_PROMOTED)
            )
            slots -= 1
        elif profile != updated:
            changes.append(PersonChange(PersonCandidate(updated)))
    return tuple(changes)
