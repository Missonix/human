"""Pure promise, care and Digest batch contracts for the memory runtime."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from hashlib import sha256
from json import dumps
from typing import Literal
from unicodedata import normalize
from uuid import UUID

from human.memory.models import AudiencePolicy
from human.memory.privacy import can_supply_memory

type PromiseKind = Literal["promise", "care"]
type RelationshipTier = Literal["stranger", "acquaintance", "friend", "close_friend"]
type PromiseStatus = Literal[
    "pending",
    "asking",
    "awaiting",
    "fulfilled",
    "satisfied",
    "cancelled",
    "forgotten",
    "skipped",
    "exhausted",
]
type PromiseAction = Literal[
    "claim",
    "uncertain",
    "confirmed",
    "retry",
    "reschedule",
    "cancel",
    "satisfy",
    "forget",
    "skip",
]


ACTIVE_PROMISE_STATUSES: frozenset[PromiseStatus] = frozenset(("pending", "asking", "awaiting"))
_RECEIPT_STATUSES: frozenset[PromiseStatus] = frozenset(("asking", "awaiting"))
_TRANSITIONS: Mapping[PromiseAction, tuple[frozenset[PromiseStatus], PromiseStatus]] = {
    "claim": (frozenset(("pending",)), "asking"),
    "uncertain": (frozenset(("asking",)), "awaiting"),
    "confirmed": (_RECEIPT_STATUSES, "fulfilled"),
    "retry": (ACTIVE_PROMISE_STATUSES, "pending"),
    "reschedule": (ACTIVE_PROMISE_STATUSES, "pending"),
    "cancel": (ACTIVE_PROMISE_STATUSES, "cancelled"),
    "satisfy": (ACTIVE_PROMISE_STATUSES, "satisfied"),
    "forget": (frozenset(("pending",)), "forgotten"),
    "skip": (frozenset(("pending",)), "skipped"),
}


@dataclass(frozen=True, slots=True)
class PromiseState:
    promise_id: UUID
    due_world_time: datetime
    kind: PromiseKind = "promise"
    status: PromiseStatus = "pending"
    run_seq: int = 1
    asking_run_seq: int | None = None
    chances_used: int = 0


@dataclass(frozen=True, slots=True)
class PromiseReceipt:
    promise_id: UUID
    asking_run_seq: int


@dataclass(frozen=True, slots=True)
class PromiseTransition:
    state: PromiseState
    alarm: Literal["remove", "schedule", "unchanged"]
    cancel_unstarted_outbox: bool = False
    reconcile_old_run_seq: int | None = None


def receipt_matches_current_run(state: PromiseState, receipt: PromiseReceipt) -> bool:
    """Only the currently asking or awaiting round may change the promise."""
    return (
        state.promise_id == receipt.promise_id
        and state.status in _RECEIPT_STATUSES
        and state.run_seq == state.asking_run_seq == receipt.asking_run_seq
    )


def transition_promise(
    state: PromiseState,
    action: PromiseAction,
    *,
    receipt: PromiseReceipt | None = None,
    expected_run_seq: int | None = None,
    due_world_time: datetime | None = None,
    max_chances: int = 3,
) -> PromiseTransition | None:
    if action == "retry":
        if expected_run_seq is None:
            raise ValueError("重试必须指定失败所属的 expected_run_seq")
        if expected_run_seq != state.run_seq:
            return PromiseTransition(state, alarm="unchanged")
    allowed, status = _TRANSITIONS[action]
    if state.status not in allowed:
        return None
    if action == "skip" and state.kind != "care":
        return None
    if receipt is not None and not receipt_matches_current_run(state, receipt):
        return None
    if receipt is None and (
        action in ("uncertain", "confirmed") or (action == "retry" and state.status != "pending")
    ):
        return None
    if action == "reschedule" and due_world_time is None:
        raise ValueError("改期必须指定新截止时间")

    chances = state.chances_used
    if action == "retry":
        if max_chances <= 0:
            raise ValueError("重试次数上限必须为正数")
        chances += 1
        if chances >= max_chances:
            status = "exhausted"

    changing_active_ask = action in ("reschedule", "cancel", "satisfy")
    run_seq = state.run_seq + int(status == "pending")
    if action == "claim":
        asking_run_seq: int | None = run_seq
    elif status in ("awaiting", "fulfilled"):
        asking_run_seq = state.asking_run_seq
    else:
        asking_run_seq = None
    return PromiseTransition(
        replace(
            state,
            status=status,
            run_seq=run_seq,
            asking_run_seq=asking_run_seq,
            chances_used=chances,
            due_world_time=(
                due_world_time
                if action == "reschedule" and due_world_time is not None
                else state.due_world_time
            ),
        ),
        alarm="schedule" if status == "pending" else "remove",
        cancel_unstarted_outbox=changing_active_ask and state.status == "asking",
        reconcile_old_run_seq=(
            state.asking_run_seq if changing_active_ask and state.status == "awaiting" else None
        ),
    )


@dataclass(frozen=True, slots=True)
class PromiseGate:
    may_ask: bool
    transition: PromiseTransition | None = None


def check_promise_gate(
    state: PromiseState,
    *,
    now: datetime,
    relationship_tier: RelationshipTier = "stranger",
    already_satisfied: bool = False,
    asked: bool | None = None,
    forget_after: timedelta = timedelta(hours=48),
) -> PromiseGate:
    """Check a pending item after recovery finishes reconciling in-flight receipts."""
    if state.status != "pending":
        return PromiseGate(False)
    if now - state.due_world_time > forget_after:
        return PromiseGate(False, transition_promise(state, "forget"))
    if state.kind == "care" and relationship_tier == "stranger":
        return PromiseGate(False, transition_promise(state, "skip"))
    if already_satisfied:
        return PromiseGate(False, transition_promise(state, "satisfy"))
    if now < state.due_world_time:
        return PromiseGate(False)
    if state.kind == "care" and asked is False:
        return PromiseGate(False, transition_promise(state, "skip"))
    return PromiseGate(True)


def _normalized_terms(values: Iterable[str]) -> frozenset[str]:
    terms = (
        "".join(char for char in normalize("NFKC", value).casefold() if char.isalnum())
        for value in values
    )
    return frozenset(term for term in terms if term)


@dataclass(frozen=True, slots=True)
class ExclusiveEntities:
    names: frozenset[str] = frozenset()
    companies: frozenset[str] = frozenset()
    places: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "names", _normalized_terms(self.names))
        object.__setattr__(self, "companies", _normalized_terms(self.companies))
        object.__setattr__(self, "places", _normalized_terms(self.places))

    def conflicts_with(self, other: ExclusiveEntities) -> bool:
        return any(
            left and right and left != right
            for left, right in (
                (self.names, other.names),
                (self.companies, other.companies),
                (self.places, other.places),
            )
        )


@dataclass(frozen=True, slots=True)
class PromiseEvent:
    conversation_id: UUID
    person_id: UUID
    event_terms: frozenset[str]
    target_date: date
    entities: ExclusiveEntities = ExclusiveEntities()

    def __post_init__(self) -> None:
        normalized = _normalized_terms(self.event_terms)
        if not normalized:
            raise ValueError("约定事件必须有可区分的事件词项")
        object.__setattr__(self, "event_terms", normalized)


def event_fingerprint(event: PromiseEvent) -> str:
    """Keep different events from one source distinct, including same-day entities."""
    payload = (
        event.target_date.isoformat(),
        sorted(event.event_terms),
        sorted(event.entities.names),
        sorted(event.entities.companies),
        sorted(event.entities.places),
    )
    return sha256(dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class PromiseEvidenceKey:
    source_kind: Literal["reservation", "message"]
    source_id: UUID
    event_fingerprint: str


@dataclass(frozen=True, slots=True)
class PromiseCandidate:
    state: PromiseState
    event: PromiseEvent


@dataclass(frozen=True, slots=True)
class PromiseRegistration:
    action: Literal["create", "replay", "match", "upgrade", "terminal", "ambiguous"]
    promise_id: UUID | None = None


def same_promise_event(left: PromiseEvent, right: PromiseEvent) -> bool:
    """Match appointment identity without treating a generic shared word as enough."""
    if (
        left.conversation_id != right.conversation_id
        or left.person_id != right.person_id
        or left.target_date != right.target_date
        or left.entities.conflicts_with(right.entities)
    ):
        return False
    # A shared generic term alone must not merge two multi-term events.
    intersection = left.event_terms & right.event_terms
    union = left.event_terms | right.event_terms
    return len(intersection) * 3 >= len(union) * 2


def decide_promise_registration(
    event: PromiseEvent,
    kind: PromiseKind,
    evidence: PromiseEvidenceKey,
    *,
    registered_evidence: Mapping[PromiseEvidenceKey, UUID],
    nearby_candidates: Iterable[PromiseCandidate],
) -> PromiseRegistration:
    """Match only this character's nearby events, including all terminal statuses."""
    if evidence.event_fingerprint != event_fingerprint(event):
        raise ValueError("约定证据的事件指纹不匹配")
    if evidence in registered_evidence:
        return PromiseRegistration("replay", registered_evidence[evidence])
    matches = [item.state for item in nearby_candidates if same_promise_event(item.event, event)]
    if not matches:
        return PromiseRegistration("create")
    if len(matches) > 1:
        return PromiseRegistration("ambiguous")
    (current,) = matches
    if current.status not in ACTIVE_PROMISE_STATUSES:
        return PromiseRegistration("terminal", current.promise_id)
    if current.kind == "care" and kind == "promise":
        return PromiseRegistration("upgrade", current.promise_id)
    return PromiseRegistration("match", current.promise_id)


DIGEST_MAX_MESSAGES = 30
DIGEST_IDLE = timedelta(minutes=10)
DIGEST_CAP = timedelta(minutes=30)


@dataclass(frozen=True, slots=True)
class DigestMessage:
    conversation_id: UUID
    ingest_seq: int
    audience: AudiencePolicy


@dataclass(frozen=True, slots=True)
class DigestBatch:
    conversation_id: UUID
    expected_prev_seq: int
    to_ingest_seq: int
    audience: AudiencePolicy
    message_seqs: tuple[int, ...]

    @property
    def dedupe_key(self) -> str:
        return f"digest:{self.conversation_id}:{self.expected_prev_seq}:{self.to_ingest_seq}"

    def contains(self, ingest_seq: int) -> bool:
        return self.expected_prev_seq < ingest_seq <= self.to_ingest_seq

    @property
    def can_supply(self) -> bool:
        """Withheld batches still keep their cursor boundary."""
        return can_supply_memory(self.audience)

    def can_apply(self, current_cursor: int) -> bool:
        return current_cursor == self.expected_prev_seq


def freeze_digest_batch(
    conversation_id: UUID, expected_prev_seq: int, messages: Iterable[DigestMessage]
) -> DigestBatch | None:
    """Freeze the next at most 30 messages in the same audience, in ingest order."""
    if expected_prev_seq < 0:
        raise ValueError("Digest 游标不能为负数")
    pending = sorted(
        (
            item
            for item in messages
            if item.conversation_id == conversation_id and item.ingest_seq > expected_prev_seq
        ),
        key=lambda item: item.ingest_seq,
    )
    if not pending:
        return None
    audience = pending[0].audience
    seqs: list[int] = []
    for item in pending:
        if item.audience != audience or len(seqs) == DIGEST_MAX_MESSAGES:
            break
        if seqs and item.ingest_seq == seqs[-1]:
            raise ValueError("Digest 消息入账序必须唯一")
        seqs.append(item.ingest_seq)
    return DigestBatch(conversation_id, expected_prev_seq, seqs[-1], audience, tuple(seqs))


def digest_due(
    *,
    now: datetime,
    pending_count: int,
    first_pending_world_time: datetime | None,
    last_pending_world_time: datetime | None,
    last_digest_world_time: datetime | None,
) -> datetime | None:
    """Choose the earliest count, idle or cap trigger."""
    if pending_count == 0:
        return None
    if (
        pending_count < 0
        or first_pending_world_time is None
        or last_pending_world_time is None
        or last_pending_world_time < first_pending_world_time
    ):
        raise ValueError("Digest 待处理消息的数量或时间范围无效")
    if pending_count >= DIGEST_MAX_MESSAGES:
        return now
    idle_due = last_pending_world_time + DIGEST_IDLE
    cap_due = first_pending_world_time + DIGEST_CAP
    if last_digest_world_time is not None and (
        last_digest_world_time + DIGEST_CAP >= first_pending_world_time
    ):
        cap_due = last_digest_world_time + DIGEST_CAP
    return max(now, min(idle_due, cap_due))
