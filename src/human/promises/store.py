"""Promise state transitions in the caller's private-chat transaction."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from hashlib import sha256
from json import dumps
from re import findall
from typing import TYPE_CHECKING, Annotated, Any, Literal
from unicodedata import east_asian_width, normalize
from uuid import UUID

from psycopg import DataError
from pydantic import AfterValidator, AwareDatetime, BaseModel, ValidationError

from human.core.clock import TZ
from human.core.events import EventType
from human.core.ids import new_id
from human.memory.models import CommitmentChangeDraft, CommitmentDraft
from human.memory.promises_logic import (
    ACTIVE_PROMISE_STATUSES,
    ExclusiveEntities,
    PromiseCandidate,
    PromiseEvent,
    PromiseEvidenceKey,
    PromiseKind,
    PromiseState,
    PromiseTransition,
    RelationshipTier,
    check_promise_gate,
    decide_promise_registration,
    event_fingerprint,
    same_promise_event,
    transition_promise,
)
from human.memory.tokenizer import ChineseTokenizer
from human.mind.chat import DuePromise
from human.promises.dates import PromiseDateRules, resolve
from human.promises.topics import has_promise_topic, validate_promise_topic

if TYPE_CHECKING:
    from human.store.chat import ChatTransaction

type PendingOutcome = Literal["pause", "version", "failed"]
type CancellationReason = Literal[
    "version",
    "pause",
    "restart_unstarted",
    "earlier_entry",
    "restart_partial",
    "commitment_change",
    "romantic_exclusivity",
    "relationship_blocked",
    "care_ineligible",
    "proactive_expired",
]
type OutboxOutcome = (
    CancellationReason | Literal["confirmed", "uncertain", "failed", "exclusivity_rethink"]
)

_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
_OUTCOME_TERMS = frozenset(("结果", "情况", "进展"))


class _ReservationPayload(BaseModel):
    topic: Annotated[str, AfterValidator(validate_promise_topic)]
    when_text: str
    validation_basis: AwareDatetime
    date_rules: PromiseDateRules


@dataclass(frozen=True, slots=True)
class _AppointmentDraft:
    event: PromiseEvent
    evidence: PromiseEvidenceKey
    topic: str
    when: str
    due: datetime
    kind: PromiseKind


@dataclass(frozen=True, slots=True)
class _ReceiptSource:
    promise_id: UUID
    topic: str
    due: datetime
    rescheduled: bool


def _topic_key(topic: str) -> str:
    halfwidth = "".join(
        normalize("NFKC", char) if east_asian_width(char) == "F" else char for char in topic
    )
    return "".join(halfwidth.split()).translate(_ASCII_LOWER)


def _appointment_key(conversation_id: UUID, topic_key: str, due: datetime) -> str:
    identity = dumps(
        [str(conversation_id), topic_key, due.astimezone(TZ).date().isoformat()],
        ensure_ascii=False,
    )
    return sha256(identity.encode()).hexdigest()


async def _remove_alarms(tx: ChatTransaction, promise_id: UUID) -> None:
    await tx.conn.execute(
        """
        UPDATE public.mailbox SET status = 'superseded'
        WHERE character_id = %s AND kind = 'promise_due' AND status = 'pending'
        AND split_part(ref, ':', 1) = %s
        """,
        (tx.character_id, str(promise_id)),
    )


async def _apply_transition(
    tx: ChatTransaction,
    conversation_id: UUID,
    transition: PromiseTransition,
    *,
    when_text: str | None = None,
    dedupe_key: str | None = None,
) -> None:
    state = transition.state
    await tx.conn.execute(
        """
        UPDATE public.promises SET status = %s, run_seq = %s, asking_run_seq = %s,
            chances_used = %s, due_world_time = %s, when_text = COALESCE(%s, when_text),
            dedupe_key = COALESCE(%s, dedupe_key),
            asking_outbox_id = NULL
        WHERE character_id = %s AND promise_id = %s
        """,
        (
            state.status,
            state.run_seq,
            state.asking_run_seq,
            state.chances_used,
            state.due_world_time,
            when_text,
            dedupe_key,
            tx.character_id,
            state.promise_id,
        ),
    )
    await _remove_alarms(tx, state.promise_id)
    if transition.alarm == "schedule":
        await tx.schedule(
            conversation_id,
            "promise_due",
            f"{state.promise_id}:{state.run_seq}",
            max(tx.now, state.due_world_time),
        )


async def _can_ask(
    tx: ChatTransaction,
    conversation_id: UUID,
    state: PromiseState,
    tier: RelationshipTier,
    *,
    already_satisfied: bool = False,
    asked: bool | None = None,
) -> bool:
    gate = check_promise_gate(
        state,
        now=tx.now,
        relationship_tier=tier,
        already_satisfied=already_satisfied,
        asked=asked,
        forget_after=timedelta(hours=tx.config.runtime.promise_forget_hours),
    )
    if gate.transition is not None:
        await _apply_transition(tx, conversation_id, gate.transition)
    return gate.may_ask


async def _pending_rows(tx: ChatTransaction, conversation_id: UUID) -> list[tuple[Any, ...]]:
    return await (
        await tx.conn.execute(
            """
            SELECT promise_id, due_world_time, kind, p.status, run_seq, asking_run_seq,
                   chances_used, topic, when_text, relationship_tier
            FROM public.promises p JOIN public.people USING (character_id, person_id)
            WHERE p.character_id = %s AND p.conversation_id = %s AND p.status = 'pending'
                AND due_world_time <= %s
            ORDER BY due_world_time, promise_id FOR UPDATE OF p
            """,
            (tx.character_id, conversation_id, tx.now),
        )
    ).fetchall()


async def get_pending(tx: ChatTransaction, conversation_id: UUID, ref: str) -> DuePromise | None:
    promise_id, run_seq = ref.split(":")
    for row in await _pending_rows(tx, conversation_id):
        if str(row[0]) == promise_id and row[4] == int(run_seq):
            state = PromiseState(*row[:7])
            if await _can_ask(tx, conversation_id, state, row[9]):
                return DuePromise(
                    handle="P1",
                    promise_id=state.promise_id,
                    run_seq=state.run_seq,
                    topic=row[7],
                    when_text=row[8],
                    kind=state.kind,
                )
    return None


async def list_due(tx: ChatTransaction, conversation_id: UUID) -> list[DuePromise]:
    result: list[DuePromise] = []
    for row in await _pending_rows(tx, conversation_id):
        state = PromiseState(*row[:7])
        if await _can_ask(tx, conversation_id, state, row[9]):
            result.append(
                DuePromise(
                    handle=f"P{len(result) + 1}",
                    promise_id=state.promise_id,
                    run_seq=state.run_seq,
                    topic=row[7],
                    when_text=row[8],
                    kind=state.kind,
                )
            )
    return result


async def list_active(tx: ChatTransaction, conversation_id: UUID) -> list[DuePromise]:
    rows = await (
        await tx.conn.execute(
            """
            SELECT promise_id, run_seq, topic, when_text, kind FROM public.promises
            WHERE character_id = %s AND conversation_id = %s
            AND status IN ('pending', 'asking', 'awaiting')
            ORDER BY due_world_time, promise_id
            """,
            (tx.character_id, conversation_id),
        )
    ).fetchall()
    return [
        DuePromise(
            handle=f"A{index}",
            promise_id=row[0],
            run_seq=row[1],
            topic=row[2],
            when_text=row[3],
            kind=row[4],
        )
        for index, row in enumerate(rows, 1)
    ]


async def resolve_due_decision(
    tx: ChatTransaction,
    conversation_id: UUID,
    entry: DuePromise,
    *,
    asked: bool,
    already_satisfied: bool,
) -> bool:
    for row in await _pending_rows(tx, conversation_id):
        state = PromiseState(*row[:7])
        if (state.promise_id, state.run_seq) == (entry.promise_id, entry.run_seq):
            may_ask = await _can_ask(
                tx,
                conversation_id,
                state,
                row[9],
                already_satisfied=already_satisfied,
                asked=asked,
            )
            return may_ask and asked
    return False


async def claim(
    tx: ChatTransaction, conversation_id: UUID, entry: DuePromise, outbox_id: UUID
) -> bool:
    updated = await tx.conn.execute(
        """
        UPDATE public.promises SET status = 'asking', asking_outbox_id = %s, asking_run_seq = run_seq
        WHERE character_id = %s AND conversation_id = %s AND promise_id = %s
            AND status = 'pending' AND run_seq = %s
        """,
        (outbox_id, tx.character_id, conversation_id, entry.promise_id, entry.run_seq),
    )
    return updated.rowcount == 1


async def advance_pending(
    tx: ChatTransaction, conversation_id: UUID, ref: str, reason: PendingOutcome
) -> bool:
    promise_id, run_seq = ref.split(":")
    return await _reschedule(
        tx, UUID(promise_id), reason, conversation_id=conversation_id, run_seq=int(run_seq)
    )


async def settle_outbox(
    tx: ChatTransaction, promise_id: UUID | None, outbox_id: UUID, outcome: OutboxOutcome
) -> bool:
    if promise_id is None:
        return False
    if outcome == "exclusivity_rethink":
        # The rejected outbox cannot be delivered. Its replacement thought owns
        # the same round, so release the claim without spending an attempt.
        updated = await tx.conn.execute(
            """
            UPDATE public.promises p SET status = 'pending', asking_outbox_id = NULL, asking_run_seq = NULL
            FROM public.outbox o
            WHERE p.character_id = %s AND p.promise_id = %s AND p.asking_outbox_id = %s
                AND p.status = 'asking' AND p.asking_run_seq = p.run_seq
                AND o.character_id = p.character_id AND o.outbox_id = p.asking_outbox_id
                AND o.fulfills_promise_run_seq = p.run_seq AND o.status = 'cancelled'
            """,
            (tx.character_id, promise_id, outbox_id),
        )
        return updated.rowcount == 1
    if outcome in ("care_ineligible", "relationship_blocked"):
        updated = await tx.conn.execute(
            """
            UPDATE public.promises
            SET status = CASE WHEN kind = 'care' THEN 'skipped' ELSE 'cancelled' END,
                asking_outbox_id = NULL, asking_run_seq = NULL
            WHERE character_id = %s AND promise_id = %s AND asking_outbox_id = %s
              AND status IN ('asking', 'awaiting') AND asking_run_seq = run_seq
            """,
            (tx.character_id, promise_id, outbox_id),
        )
        if updated.rowcount:
            await _remove_alarms(tx, promise_id)
        return updated.rowcount == 1
    if outcome == "confirmed":
        updated = await tx.conn.execute(
            """
            UPDATE public.promises SET status = 'fulfilled', fulfilled_by_outbox_id = %s
            WHERE character_id = %s AND promise_id = %s AND asking_outbox_id = %s
                AND status IN ('asking', 'awaiting')
                AND asking_run_seq = run_seq AND EXISTS (
                    SELECT 1 FROM public.outbox o WHERE o.outbox_id = %s
                    AND o.fulfills_promise_run_seq = public.promises.asking_run_seq
                )
            """,
            (outbox_id, tx.character_id, promise_id, outbox_id, outbox_id),
        )
        return updated.rowcount == 1
    if outcome == "uncertain":
        updated = await tx.conn.execute(
            """
            UPDATE public.promises SET status = 'awaiting'
            WHERE character_id = %s AND promise_id = %s AND asking_outbox_id = %s
                AND status = 'asking' AND asking_run_seq = run_seq AND EXISTS (
                    SELECT 1 FROM public.outbox o WHERE o.outbox_id = %s
                    AND o.fulfills_promise_run_seq = public.promises.asking_run_seq
                )
            """,
            (tx.character_id, promise_id, outbox_id, outbox_id),
        )
        return updated.rowcount == 1
    return await _reschedule(tx, promise_id, outcome, outbox_id=outbox_id)


async def care_is_ineligible(tx: ChatTransaction, promise_id: UUID | None) -> bool:
    if promise_id is None:
        return False
    row = await (
        await tx.conn.execute(
            """
            SELECT 1 FROM public.promises p
            JOIN public.conversations c USING (character_id, conversation_id)
            JOIN public.people peer
              ON peer.character_id = c.character_id AND peer.person_id = c.peer_person_id
            WHERE p.character_id = %s AND p.promise_id = %s AND p.kind = 'care'
              AND peer.relationship_tier = 'stranger'
            """,
            (tx.character_id, promise_id),
        )
    ).fetchone()
    return row is not None


async def _reschedule(
    tx: ChatTransaction,
    promise_id: UUID,
    reason: CancellationReason | Literal["failed"],
    *,
    conversation_id: UUID | None = None,
    run_seq: int | None = None,
    outbox_id: UUID | None = None,
) -> bool:
    previous = await (
        await tx.conn.execute(
            """
            SELECT conversation_id, run_seq, chances_used, interrupts, due_world_time
            FROM public.promises
            WHERE character_id = %s AND promise_id = %s
                AND ((status = 'pending' AND run_seq = %s AND conversation_id = %s)
                    OR (asking_outbox_id = %s
                        AND (status = 'asking' OR (%s AND status = 'awaiting'))))
            FOR UPDATE
            """,
            (tx.character_id, promise_id, run_seq, conversation_id, outbox_id, reason == "failed"),
        )
    ).fetchone()
    if previous is None:
        return False

    room_id, round_number, chances, interrupts, due = previous
    settings = tx.config.runtime
    exhausted = False
    if reason in ("pause", "restart_unstarted", "commitment_change"):
        delay = timedelta()
    elif reason == "version" and interrupts < settings.promise_max_interrupts:
        interrupts += 1
        delay = timedelta(minutes=settings.promise_interrupt_minutes)
    else:
        chances += 1
        exhausted = chances >= settings.promise_max_chances
        delay = timedelta(minutes=settings.promise_retry_minutes)

    next_round = round_number if exhausted else round_number + 1
    updated = await tx.conn.execute(
        """
        UPDATE public.promises SET status = %s, run_seq = %s, chances_used = %s, interrupts = %s,
            asking_outbox_id = NULL, asking_run_seq = NULL
        WHERE character_id = %s AND promise_id = %s
            AND ((status = 'pending' AND run_seq = %s AND conversation_id = %s)
                OR (asking_outbox_id = %s
                    AND (status = 'asking' OR (%s AND status = 'awaiting'))))
        """,
        (
            "exhausted" if exhausted else "pending",
            next_round,
            chances,
            interrupts,
            tx.character_id,
            promise_id,
            run_seq,
            conversation_id,
            outbox_id,
            reason == "failed",
        ),
    )
    if updated.rowcount != 1:
        return False
    if exhausted:
        await tx.event(
            EventType.PROMISE_EXHAUSTED,
            promise_id=str(promise_id),
            reason=reason,
            chances_used=chances,
        )
    else:
        # Keep the original due time so ordinary replies can ask during the retry cooldown.
        # The due-mail handler consumes alarms from older rounds without reopening them.
        next_alarm = tx.now + delay
        if reason == "commitment_change":
            await tx.conn.execute(
                """
                INSERT INTO public.promise_requeue_rounds (character_id, promise_id, previous_run_seq)
                VALUES (%s, %s, %s)
                """,
                (tx.character_id, promise_id, round_number),
            )
            pending_alarm = await (
                await tx.conn.execute(
                    """
                    UPDATE public.mailbox SET status = 'superseded'
                    WHERE character_id = %s AND conversation_id = %s
                        AND kind = 'promise_due' AND ref = %s AND status = 'pending'
                    RETURNING due_world_time
                    """,
                    (tx.character_id, room_id, f"{promise_id}:{round_number}"),
                )
            ).fetchone()
            next_alarm = max(tx.now, due, pending_alarm[0] if pending_alarm else due)
        await tx.schedule(room_id, "promise_due", f"{promise_id}:{next_round}", next_alarm)
    return True


async def commit_reservations(
    tx: ChatTransaction, outbox_id: UUID, conversation_id: UUID, delivered_at: datetime
) -> bool:
    rows = await (
        await tx.conn.execute(
            """
            SELECT reservation_id, payload, kind FROM public.reservations
            WHERE character_id = %s AND outbox_id = %s AND kind IN ('promise', 'care')
                AND status = 'reserved'
            ORDER BY reservation_id FOR UPDATE
            """,
            (tx.character_id, outbox_id),
        )
    ).fetchall()
    if not rows:
        return False

    peer = await (
        await tx.conn.execute(
            """
            SELECT peer_person_id FROM public.conversations
            WHERE character_id = %s AND conversation_id = %s FOR UPDATE
            """,
            (tx.character_id, conversation_id),
        )
    ).fetchone()
    assert peer is not None
    created = False
    claimed_for_outbox: set[UUID] = set()
    tokenizer = ChineseTokenizer()
    for reservation_id, raw, kind in rows:
        rejected = EventType.PROMISE_DATE_UNRESOLVED
        registered = False
        claims = claimed_for_outbox.copy()
        try:
            # A malformed reservation cannot roll back the accepted channel receipt.
            async with tx.conn.transaction():
                payload = _ReservationPayload.model_validate(raw)
                due = resolve(payload.when_text, delivered_at, payload.date_rules) or resolve(
                    payload.when_text, payload.validation_basis, payload.date_rules
                )
                if due is not None and peer[0] is not None:
                    registered = await _register(
                        tx,
                        conversation_id,
                        peer[0],
                        reservation_id,
                        payload,
                        due,
                        kind,
                        claims,
                        tokenizer,
                    )
            if due is not None and peer[0] is not None:
                claimed_for_outbox = claims
                created = created or registered
                continue
        except (ValueError, DataError):
            rejected = EventType.PROMISE_RESERVATION_REJECTED
        await tx.conn.execute(
            """UPDATE public.reservations SET status = 'released' WHERE reservation_id = %s""",
            (reservation_id,),
        )
        await tx.event(
            rejected,
            reservation_id=str(reservation_id),
            outbox_id=str(outbox_id),
        )
    return created


async def _register(
    tx: ChatTransaction,
    conversation_id: UUID,
    person_id: UUID,
    reservation_id: UUID,
    payload: _ReservationPayload,
    due: datetime,
    kind: PromiseKind,
    claimed_for_outbox: set[UUID],
    tokenizer: ChineseTokenizer,
) -> bool:
    event = _event(conversation_id, person_id, payload.topic, due, tokenizer)
    evidence = PromiseEvidenceKey("reservation", reservation_id, event_fingerprint(event))
    exact = await _recorded_appointments(tx, "reservation", (reservation_id,))
    promise_id, created = await _register_evidence(
        tx,
        _AppointmentDraft(event, evidence, payload.topic, payload.when_text, due, kind),
        tokenizer,
        claimed_for_outbox,
        exact.get(evidence),
        (),
    )
    if promise_id is None:
        await tx.conn.execute(
            "UPDATE public.reservations SET status = 'released' WHERE reservation_id = %s",
            (reservation_id,),
        )
        return False
    await tx.conn.execute(
        """
        INSERT INTO public.promise_sources (promise_id, reservation_id)
        VALUES (%s, %s) ON CONFLICT DO NOTHING
        """,
        (promise_id, reservation_id),
    )
    await tx.conn.execute(
        "UPDATE public.reservations SET status = 'committed' WHERE reservation_id = %s",
        (reservation_id,),
    )
    sources = await (
        await tx.conn.execute(
            """
            SELECT source.message_id, source.direction,
                   coalesce(source.sent_world_time, source.received_world_time)
            FROM public.reservations r
            JOIN public.outbox o ON o.character_id = r.character_id AND o.outbox_id = r.outbox_id
            JOIN public.messages spoken ON spoken.character_id = o.character_id
                AND spoken.outbox_id = o.outbox_id AND spoken.direction = 'outbound'
            LEFT JOIN public.decision_records d ON d.character_id = o.character_id
                AND d.decision_id = o.decision_id
            JOIN public.messages source ON source.character_id = spoken.character_id
                AND source.conversation_id = spoken.conversation_id
            WHERE r.character_id = %s AND r.reservation_id = %s AND spoken.conversation_id = %s
                AND (source.message_id = spoken.message_id OR (r.kind IN ('promise', 'care')
                    AND source.direction = 'inbound'
                    AND (d.input_snapshot -> 'trigger_inbound_message_ids') ? source.message_id::text))
            """,
            (tx.character_id, reservation_id, conversation_id),
        )
    ).fetchall()
    for source_id, direction, source_time in sources:
        original_due = due
        if direction == "inbound":
            original_due = resolve(payload.when_text, source_time, payload.date_rules) or due
        await _remember_message_source(tx, promise_id, source_id, payload.topic, original_due)
    return created


def _event(
    conversation_id: UUID,
    person_id: UUID,
    topic: str,
    due: datetime,
    tokenizer: ChineseTokenizer,
) -> PromiseEvent:
    validate_promise_topic(topic)
    normalized = normalize("NFKC", topic).casefold()
    entities = ExclusiveEntities(
        companies=frozenset(
            findall(r"(?:[a-z0-9]+|[\u3400-\u9fff]{2,8})\s*(?:公司|集团)", normalized)
        ),
        places=frozenset(
            findall(r"(?:在|去|到)\s*([\u3400-\u9fff]{2,8}(?:医院|学校|校区|门店))", normalized)
        ),
        names=frozenset(
            findall(r"(?:和|跟|陪|找)\s*([\u3400-\u9fff]{2,4})(?:一起|面试|复诊|开会)", normalized)
        ),
    )
    return PromiseEvent(
        conversation_id,
        person_id,
        frozenset(term for term in tokenizer.tokenize(normalized) if has_promise_topic(term))
        or frozenset((normalized,)),
        due.astimezone(TZ).date(),
        entities,
    )


def _same_source_event(
    event: PromiseEvent,
    original: PromiseEvent,
    *,
    due: datetime,
    original_due: datetime,
    moved: bool,
) -> bool:
    if due != original_due:
        return False
    if same_promise_event(event, original):
        return True
    if not moved:
        return False
    # A replay of a moved appointment may add an outcome label to its original topic.
    # Keep every distinguishing term (e.g. 模拟 in 模拟面试).
    core = event.event_terms - _OUTCOME_TERMS
    return (
        bool(core)
        and core == original.event_terms - _OUTCOME_TERMS
        and same_promise_event(
            replace(event, event_terms=core), replace(original, event_terms=core)
        )
    )


async def _receipt_sources(
    tx: ChatTransaction,
    conversation_id: UUID,
    source_ids: Collection[UUID],
) -> dict[tuple[UUID, UUID], list[_ReceiptSource]]:
    if not source_ids:
        return {}
    receipts: defaultdict[tuple[UUID, UUID], list[_ReceiptSource]] = defaultdict(list)
    rows = await (
        await tx.conn.execute(
            """
            SELECT s.source_message_id, p.person_id, p.promise_id, s.original_topic, s.original_due_world_time,
                   EXISTS (
                       SELECT 1 FROM public.promise_update_evidences e
                       WHERE e.character_id = p.character_id AND e.promise_id = p.promise_id
                           AND e.action = 'reschedule'
                   )
            FROM public.promise_message_sources s
            JOIN public.promises p USING (character_id, promise_id)
            WHERE s.character_id = %s AND p.conversation_id = %s
                AND s.source_message_id = ANY(%s::uuid[])
            """,
            (tx.character_id, conversation_id, list(source_ids)),
        )
    ).fetchall()
    for source_id, person_id, promise_id, topic, due, rescheduled in rows:
        if has_promise_topic(topic):
            receipts[source_id, person_id].append(
                _ReceiptSource(promise_id, topic, due, rescheduled)
            )

    # Older receipts still link to their reservation and frozen read window.
    reservations = await (
        await tx.conn.execute(
            """
            SELECT source.message_id, p.person_id, s.promise_id, r.payload, spoken.sent_world_time,
                   CASE WHEN source.direction = 'inbound'
                        THEN coalesce(source.sent_world_time, source.received_world_time) END,
                   EXISTS (SELECT 1 FROM public.promise_update_evidences e
                           WHERE e.character_id = p.character_id AND e.promise_id = p.promise_id
                               AND e.action = 'reschedule')
            FROM public.messages source
            JOIN public.messages spoken USING (character_id, conversation_id)
            JOIN public.reservations r ON r.character_id = spoken.character_id
                AND r.outbox_id = spoken.outbox_id
            JOIN public.promise_sources s ON s.reservation_id = r.reservation_id
            JOIN public.promises p ON p.character_id = source.character_id
                AND p.promise_id = s.promise_id AND p.conversation_id = source.conversation_id
            JOIN public.outbox o ON o.character_id = spoken.character_id AND o.outbox_id = spoken.outbox_id
            JOIN public.batches b ON b.character_id = o.character_id AND b.batch_id = o.batch_id
            JOIN public.thoughts t ON t.character_id = b.character_id AND t.thought_id = b.thought_id
                AND t.conversation_id = source.conversation_id
            LEFT JOIN public.decision_records d ON d.decision_id = o.decision_id
            WHERE source.character_id = %s AND source.message_id = ANY(%s::uuid[])
                AND source.conversation_id = %s AND spoken.direction = 'outbound'
                AND r.kind IN ('promise', 'care') AND r.status = 'committed'
                AND NOT EXISTS (
                    SELECT 1 FROM public.promise_message_sources recorded
                    WHERE recorded.character_id = source.character_id
                        AND recorded.source_message_id = source.message_id
                        AND recorded.promise_id = p.promise_id
                )
                AND (source.message_id = spoken.message_id OR (source.direction = 'inbound'
                    AND CASE WHEN d.input_snapshot ? 'trigger_inbound_message_ids'
                        THEN (d.input_snapshot -> 'trigger_inbound_message_ids') ? source.message_id::text
                        ELSE (d.input_snapshot -> 'message_ids') ? source.message_id::text
                            AND t.trigger_kind <> 'promise'
                            AND t.promise_retry_ref IS NULL
                            AND source.channel_seq <= t.read_watermark_seq
                            AND source.channel_seq > coalesce((
                                SELECT max(previous.read_watermark_seq) FROM public.thoughts previous
                                WHERE previous.character_id = t.character_id
                                  AND previous.conversation_id = t.conversation_id
                                  AND previous.trigger_kind = 'read'
                                  AND previous.read_watermark_seq < t.read_watermark_seq
                            ), 0)
                    END))
            """,
            (tx.character_id, list(source_ids), conversation_id),
        )
    ).fetchall()
    for (
        source_id,
        person_id,
        promise_id,
        raw,
        delivered_at,
        inbound_at,
        rescheduled,
    ) in reservations:
        try:
            reservation = _ReservationPayload.model_validate(raw)
        except ValidationError:
            continue
        original_due = resolve(
            reservation.when_text, delivered_at, reservation.date_rules
        ) or resolve(reservation.when_text, reservation.validation_basis, reservation.date_rules)
        if original_due is None:
            continue
        if inbound_at is not None:
            original_due = (
                resolve(reservation.when_text, inbound_at, reservation.date_rules) or original_due
            )
        receipts[source_id, person_id].append(
            _ReceiptSource(promise_id, reservation.topic, original_due, rescheduled)
        )
    return dict(receipts)


def _original_message_appointments(
    draft: _AppointmentDraft,
    tokenizer: ChineseTokenizer,
    receipt_sources: Sequence[_ReceiptSource],
    claimed_for_source: set[UUID],
) -> set[UUID]:
    """Match this message's original appointment, even after moving the current date."""
    event = draft.event
    matches: set[UUID] = set()
    for source in receipt_sources:
        if source.promise_id in claimed_for_source:
            continue
        original = _event(
            event.conversation_id, event.person_id, source.topic, source.due, tokenizer
        )
        if _same_source_event(
            event,
            original,
            due=draft.due,
            original_due=source.due,
            moved=source.rescheduled,
        ):
            matches.add(source.promise_id)
    return matches


async def _remember_message_source(
    tx: ChatTransaction, promise_id: UUID, source_id: UUID, topic: str, due: datetime
) -> None:
    await tx.conn.execute(
        """
        INSERT INTO public.promise_message_sources
            (character_id, promise_id, source_message_id, original_topic, original_due_world_time)
        VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING
        """,
        (tx.character_id, promise_id, source_id, topic, due),
    )


async def _recorded_appointments(
    tx: ChatTransaction,
    source_kind: Literal["reservation", "message"],
    source_ids: Collection[UUID],
) -> dict[PromiseEvidenceKey, UUID]:
    if not source_ids:
        return {}
    rows = await (
        await tx.conn.execute(
            """
            SELECT source_id, event_fingerprint, promise_id FROM public.promise_evidences
            WHERE character_id = %s AND source_kind = %s AND source_id = ANY(%s::uuid[])
            """,
            (tx.character_id, source_kind, list(source_ids)),
        )
    ).fetchall()
    return {
        PromiseEvidenceKey(source_kind, source_id, fingerprint): pid
        for source_id, fingerprint, pid in rows
    }


def _pin_receipt_sources(
    drafts: Mapping[UUID, list[_AppointmentDraft]],
    receipts: Mapping[tuple[UUID, UUID], Sequence[_ReceiptSource]],
    exact: dict[PromiseEvidenceKey, UUID],
) -> None:
    for source_id, proposals in drafts.items():
        for draft in proposals:
            if draft.evidence in exact:
                continue
            topic_key = _topic_key(draft.topic)
            candidates = {
                source.promise_id
                for source in receipts.get((source_id, draft.event.person_id), ())
                if source.due == draft.due and _topic_key(source.topic) == topic_key
            }
            if len(candidates) == 1:
                (exact[draft.evidence],) = candidates


async def _register_evidence(
    tx: ChatTransaction,
    draft: _AppointmentDraft,
    tokenizer: ChineseTokenizer,
    claimed_for_source: set[UUID],
    exact_id: UUID | None,
    receipt_sources: Sequence[_ReceiptSource],
) -> tuple[UUID | None, bool]:
    event, evidence = draft.event, draft.evidence
    conversation_id, person_id = event.conversation_id, event.person_id
    topic, when, due, kind = draft.topic, draft.when, draft.due, draft.kind
    source_id = evidence.source_id
    if exact_id is not None:
        if evidence.source_kind == "message":
            await _record_evidence(tx, exact_id, evidence, topic, due)
        await _promote_care(tx, exact_id, kind)
        claimed_for_source.add(exact_id)
        return exact_id, False
    original_ids = _original_message_appointments(
        draft, tokenizer, receipt_sources, claimed_for_source
    )
    if len(original_ids) > 1:
        await tx.event(
            EventType.PROMISE_DEDUPLICATION_AMBIGUOUS,
            conversation_id=str(conversation_id),
            source_id=str(source_id),
        )
        return None, False
    if original_ids:
        (original_id,) = original_ids
        await _promote_care(tx, original_id, kind)
        await _record_evidence(tx, original_id, evidence, topic, due)
        claimed_for_source.add(original_id)
        await tx.event(
            EventType.PROMISE_DEDUPLICATED, promise_id=str(original_id), source_id=str(source_id)
        )
        return original_id, False
    rows = await (
        await tx.conn.execute(
            """
            SELECT promise_id, due_world_time, kind, status, run_seq, asking_run_seq,
                chances_used, topic
            FROM public.promises
            WHERE character_id = %s AND conversation_id = %s AND person_id = %s
            AND due_world_time BETWEEN %s AND %s
            """,
            (
                tx.character_id,
                conversation_id,
                person_id,
                due - timedelta(days=1),
                due + timedelta(days=1),
            ),
        )
    ).fetchall()
    decision = decide_promise_registration(
        event,
        kind,
        evidence,
        registered_evidence={},
        nearby_candidates=(
            PromiseCandidate(
                PromiseState(*row[:7]),
                _event(conversation_id, person_id, row[7], row[1], tokenizer),
            )
            for row in rows
            if row[0] not in claimed_for_source and has_promise_topic(row[7])
        ),
    )
    promise_id = decision.promise_id
    created = False
    can_schedule = False
    if decision.action == "ambiguous":
        await tx.event(
            EventType.PROMISE_DEDUPLICATION_AMBIGUOUS,
            conversation_id=str(conversation_id),
            source_id=str(source_id),
        )
        return None, False
    if promise_id is None:
        topic_key = _topic_key(topic)
        dedupe_key = _appointment_key(conversation_id, topic_key, due)
        inserted = await (
            await tx.conn.execute(
                """
                INSERT INTO public.promises (
                    promise_id, character_id, conversation_id, person_id, topic, topic_key,
                    when_text, due_world_time, status, dedupe_key, kind
                ) SELECT %(id)s, %(character)s, %(room)s, %(person)s, %(topic)s, %(topic_key)s,
                    %(when)s, %(due)s,
                    CASE
                        WHEN r.stage = 'blocked' AND %(kind)s = 'promise' THEN 'cancelled'
                        WHEN r.stage IN ('cold', 'disgusted', 'blocked') AND %(kind)s = 'care'
                            THEN 'skipped'
                        ELSE 'pending'
                    END,
                    %(dedupe)s, %(kind)s
                FROM (SELECT 1) AS source
                LEFT JOIN public.relationships r
                  ON r.character_id = %(character)s AND r.person_id = %(person)s
                ON CONFLICT (dedupe_key) DO NOTHING RETURNING promise_id, status
                """,
                {
                    "id": new_id(),
                    "character": tx.character_id,
                    "room": conversation_id,
                    "person": person_id,
                    "topic": topic,
                    "topic_key": topic_key,
                    "when": when,
                    "due": due,
                    "dedupe": dedupe_key,
                    "kind": kind,
                },
            )
        ).fetchone()
        created = inserted is not None
        can_schedule = inserted is not None and inserted[1] == "pending"
        if inserted is None:
            inserted = await (
                await tx.conn.execute(
                    "SELECT promise_id FROM public.promises WHERE character_id = %s AND dedupe_key = %s",
                    (tx.character_id, dedupe_key),
                )
            ).fetchone()
        assert inserted is not None
        promise_id = inserted[0]
    assert promise_id is not None
    if can_schedule:
        await tx.schedule(conversation_id, "promise_due", f"{promise_id}:1", due)
    if not created:
        await _promote_care(tx, promise_id, kind)
        await tx.event(
            EventType.PROMISE_DEDUPLICATED, promise_id=str(promise_id), source_id=str(source_id)
        )
    await _record_evidence(tx, promise_id, evidence, topic, due)
    claimed_for_source.add(promise_id)
    return promise_id, created


async def _promote_care(tx: ChatTransaction, promise_id: UUID, kind: PromiseKind) -> None:
    if kind == "promise":
        await tx.conn.execute(
            """
            UPDATE public.promises SET kind = 'promise'
            WHERE character_id = %s AND promise_id = %s AND kind = 'care' AND status = ANY(%s::text[])
            """,
            (tx.character_id, promise_id, sorted(ACTIVE_PROMISE_STATUSES)),
        )


async def _record_evidence(
    tx: ChatTransaction, promise_id: UUID, evidence: PromiseEvidenceKey, topic: str, due: datetime
) -> None:
    await tx.conn.execute(
        """
        INSERT INTO public.promise_evidences
            (character_id, promise_id, source_kind, source_id, event_fingerprint)
        VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING
        """,
        (
            tx.character_id,
            promise_id,
            evidence.source_kind,
            evidence.source_id,
            evidence.event_fingerprint,
        ),
    )
    if evidence.source_kind == "message":
        await _remember_message_source(tx, promise_id, evidence.source_id, topic, due)


async def apply_digest_commitments(
    tx: ChatTransaction,
    conversation_id: UUID,
    commitments: Sequence[CommitmentDraft],
    updates: Sequence[CommitmentChangeDraft],
    source_message_ids: Collection[UUID],
    handles: Mapping[str, tuple[UUID, int]],
) -> frozenset[UUID]:
    if not commitments and not updates:
        return frozenset()
    rows = await (
        await tx.conn.execute(
            """
            SELECT m.message_id, m.sender_person_id, m.sent_world_time, m.direction,
                c.peer_person_id, m.ingest_seq
            FROM public.messages m JOIN public.conversations c USING (character_id, conversation_id)
            WHERE m.character_id = %s AND m.conversation_id = %s AND c.kind = 'private'
            AND m.message_id = ANY(%s::uuid[])
            ORDER BY m.ingest_seq FOR UPDATE OF c
            """,
            (tx.character_id, conversation_id, list(source_message_ids)),
        )
    ).fetchall()
    sources = {row[0]: row[1:] for row in rows}
    drafts: defaultdict[UUID, list[_AppointmentDraft]] = defaultdict(list)
    changes: defaultdict[UUID, list[CommitmentChangeDraft]] = defaultdict(list)
    tokenizer = ChineseTokenizer()
    for item in commitments:
        source = sources.get(item.source_message_id)
        if source is None or not has_promise_topic(item.topic):
            continue
        sender, at, direction, peer, _ = source
        expected_direction = "inbound" if item.kind == "care" else "outbound"
        if direction != expected_direction:
            continue
        due = resolve(item.when_text, at, tx.config.runtime.promise_dates)
        if due is not None:
            event = _event(conversation_id, sender or peer, item.topic, due, tokenizer)
            evidence = PromiseEvidenceKey(
                "message", item.source_message_id, event_fingerprint(event)
            )
            drafts[item.source_message_id].append(
                _AppointmentDraft(event, evidence, item.topic, item.when_text, due, item.kind)
            )
    for update in updates:
        if update.handle in handles:
            changes[update.source_message_id].append(update)
    exact = await _recorded_appointments(tx, "message", drafts.keys())
    receipts = await _receipt_sources(
        tx,
        conversation_id,
        [
            source_id
            for source_id, proposals in drafts.items()
            if any(d.evidence not in exact for d in proposals)
        ],
    )
    _pin_receipt_sources(drafts, receipts, exact)
    applied: set[UUID] = set()
    rescheduled: set[UUID] = set()
    replaced_questions: set[UUID] = set()
    for source_id, (sender, at, direction, peer, ingest_seq) in sources.items():
        # An explicit change can free a date used by another appointment in the same message.
        if direction == "inbound":
            for change in changes.get(source_id, ()):
                entry = handles[change.handle]
                changed, old_question = await _change_commitment(
                    tx,
                    conversation_id,
                    entry,
                    change,
                    at,
                    ingest_seq,
                )
                if changed:
                    applied.add(entry[0])
                    if change.action == "reschedule":
                        rescheduled.add(entry[0])
                if old_question is not None:
                    replaced_questions.add(old_question)
        proposals = drafts.get(source_id, ())
        # Reserve all exact matches before any fuzzy proposal can claim the same row.
        claimed = {exact[draft.evidence] for draft in proposals if draft.evidence in exact}
        original_sources = tuple(
            replace(source, rescheduled=True) if source.promise_id in rescheduled else source
            for source in receipts.get((source_id, sender or peer), ())
        )
        for draft in proposals:
            promise_id, _ = await _register_evidence(
                tx,
                draft,
                tokenizer,
                claimed,
                exact.get(draft.evidence),
                original_sources,
            )
            if promise_id is not None:
                exact[draft.evidence] = promise_id
    if replaced_questions:
        await _cancel_replaced_questions(tx, replaced_questions)
    return frozenset(applied)


async def _change_commitment(
    tx: ChatTransaction,
    conversation_id: UUID,
    entry: tuple[UUID, int],
    update: CommitmentChangeDraft,
    source_at: datetime,
    source_ingest_seq: int,
) -> tuple[bool, UUID | None]:
    promise_id, expected_run = entry
    # A frozen run can follow earlier explicit changes and lossless sibling requeues.
    # Ordinary retries do not establish continuity.
    row = await (
        await tx.conn.execute(
            """
            SELECT p.promise_id, p.due_world_time, p.kind, p.status, p.run_seq, p.asking_run_seq,
                   p.chances_used, p.asking_outbox_id, p.topic_key
            FROM public.promises p
            WHERE p.character_id = %(character)s AND p.conversation_id = %(room)s
              AND p.promise_id = %(promise)s AND p.run_seq >= %(expected_run)s
              AND NOT EXISTS (
                SELECT 1 FROM public.promise_update_evidences e
                WHERE e.character_id = p.character_id AND e.promise_id = p.promise_id
                  AND e.source_ingest_seq >= %(source_seq)s
              )
              AND p.run_seq - %(expected_run)s = (
                SELECT count(*) FROM (
                    SELECT e.previous_run_seq
                    FROM public.promise_update_evidences e
                    WHERE e.character_id = p.character_id AND e.promise_id = p.promise_id
                      AND e.action = 'reschedule' AND e.previous_run_seq >= %(expected_run)s
                      AND e.result_run_seq <= p.run_seq
                    UNION
                    SELECT r.previous_run_seq
                    FROM public.promise_requeue_rounds r
                    WHERE r.character_id = p.character_id AND r.promise_id = p.promise_id
                      AND r.previous_run_seq >= %(expected_run)s AND r.previous_run_seq < p.run_seq
                ) AS earlier_rounds
              )
            FOR UPDATE OF p
            """,
            {
                "character": tx.character_id,
                "room": conversation_id,
                "promise": promise_id,
                "expected_run": expected_run,
                "source_seq": source_ingest_seq,
            },
        )
    ).fetchone()
    if row is None:
        return False, None
    state = PromiseState(*row[:7])
    due = None
    if update.action == "reschedule":
        if update.when_text is None:
            return False, None
        due = resolve(update.when_text, source_at, tx.config.runtime.promise_dates)
        if due is None:
            return False, None
    transition = transition_promise(
        state, "satisfy" if update.action == "satisfied" else update.action, due_world_time=due
    )
    if transition is None:
        return False, None
    dedupe_key = f"{_appointment_key(conversation_id, row[8], due)}:{promise_id}" if due else None
    await _apply_transition(
        tx,
        conversation_id,
        transition,
        when_text=update.when_text if due else None,
        dedupe_key=dedupe_key,
    )
    await tx.conn.execute(
        """
        INSERT INTO public.promise_update_evidences (
            character_id, promise_id, source_message_id, source_ingest_seq,
            action, previous_run_seq, result_run_seq
        ) VALUES (%s,%s,%s,%s,%s,%s,%s)
        """,
        (
            tx.character_id,
            promise_id,
            update.source_message_id,
            source_ingest_seq,
            update.action,
            state.run_seq,
            transition.state.run_seq,
        ),
    )
    return True, row[7] if transition.cancel_unstarted_outbox else None


async def _cancel_replaced_questions(tx: ChatTransaction, question_ids: Collection[UUID]) -> None:
    from human.store.chat_outbox import cancel_batch

    # Apply all source-backed changes before releasing the unaffected questions in those batches.
    batches = await (
        await tx.conn.execute(
            """
            SELECT DISTINCT batch_id FROM public.outbox
            WHERE character_id = %s AND outbox_id = ANY(%s::uuid[]) AND status = 'planned'
            ORDER BY batch_id
            """,
            (tx.character_id, list(question_ids)),
        )
    ).fetchall()
    for (batch_id,) in batches:
        await cancel_batch(tx, batch_id, "commitment_change", rethink_unstarted=False)
