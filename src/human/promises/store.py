"""Promise state transitions in the caller's private-chat transaction."""

from __future__ import annotations

from datetime import datetime, timedelta
from hashlib import sha256
from json import dumps
from typing import TYPE_CHECKING, Literal
from unicodedata import east_asian_width, normalize
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ValidationError

from human.core.clock import TZ
from human.core.events import EventType
from human.core.ids import new_id
from human.mind.chat import DuePromise
from human.promises.dates import PromiseDateRules, resolve

if TYPE_CHECKING:
    from human.store.chat import ChatTransaction

type PendingOutcome = Literal["pause", "version", "failed"]
type CancellationReason = Literal[
    "version", "pause", "restart_unstarted", "earlier_entry", "restart_partial"
]
type OutboxOutcome = CancellationReason | Literal["confirmed", "uncertain", "failed"]

_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


class _ReservationPayload(BaseModel):
    topic: str
    when_text: str
    validation_basis: AwareDatetime
    date_rules: PromiseDateRules


async def get_pending(tx: ChatTransaction, conversation_id: UUID, ref: str) -> DuePromise | None:
    promise_id, run_seq = ref.split(":")
    row = await (
        await tx.conn.execute(
            """
            SELECT promise_id, run_seq, topic, when_text FROM public.promises
            WHERE character_id = %s AND conversation_id = %s AND promise_id = %s
                AND run_seq = %s AND status = 'pending'
            """,
            (tx.character_id, conversation_id, UUID(promise_id), int(run_seq)),
        )
    ).fetchone()
    if row is None:
        return None
    return DuePromise(
        handle="P1", promise_id=row[0], run_seq=row[1], topic=row[2], when_text=row[3]
    )


async def list_due(tx: ChatTransaction, conversation_id: UUID) -> list[DuePromise]:
    rows = await (
        await tx.conn.execute(
            """
            SELECT promise_id, run_seq, topic, when_text FROM public.promises
            WHERE character_id = %s AND conversation_id = %s AND status = 'pending'
                AND due_world_time <= %s
            ORDER BY due_world_time, promise_id
            """,
            (tx.character_id, conversation_id, tx.now),
        )
    ).fetchall()
    return [
        DuePromise(
            handle=f"P{index}",
            promise_id=promise_id,
            run_seq=run_seq,
            topic=topic,
            when_text=when_text,
        )
        for index, (promise_id, run_seq, topic, when_text) in enumerate(rows, start=1)
    ]


async def claim(
    tx: ChatTransaction, conversation_id: UUID, entry: DuePromise, outbox_id: UUID
) -> bool:
    updated = await tx.conn.execute(
        """
        UPDATE public.promises SET status = 'asking', asking_outbox_id = %s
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
    if outcome == "confirmed":
        updated = await tx.conn.execute(
            """
            UPDATE public.promises SET status = 'fulfilled', fulfilled_by_outbox_id = %s
            WHERE character_id = %s AND promise_id = %s AND asking_outbox_id = %s
                AND status IN ('asking', 'awaiting')
            """,
            (outbox_id, tx.character_id, promise_id, outbox_id),
        )
        return updated.rowcount == 1
    if outcome == "uncertain":
        updated = await tx.conn.execute(
            """
            UPDATE public.promises SET status = 'awaiting'
            WHERE character_id = %s AND promise_id = %s AND asking_outbox_id = %s
                AND status = 'asking'
            """,
            (tx.character_id, promise_id, outbox_id),
        )
        return updated.rowcount == 1
    return await _reschedule(tx, promise_id, outcome, outbox_id=outbox_id)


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
            SELECT conversation_id, run_seq, chances_used, interrupts FROM public.promises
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

    room_id, round_number, chances, interrupts = previous
    settings = tx.config.runtime
    exhausted = False
    if reason in ("pause", "restart_unstarted"):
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
            asking_outbox_id = NULL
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
        # Keep the original due time so ordinary replies can still ask before this retry.
        await tx.schedule(room_id, "promise_due", f"{promise_id}:{next_round}", tx.now + delay)
    return True


async def commit_reservations(
    tx: ChatTransaction, outbox_id: UUID, conversation_id: UUID, delivered_at: datetime
) -> bool:
    rows = await (
        await tx.conn.execute(
            """
            SELECT reservation_id, payload FROM public.reservations
            WHERE character_id = %s AND outbox_id = %s AND kind = 'promise' AND status = 'reserved'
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
            WHERE character_id = %s AND conversation_id = %s
            """,
            (tx.character_id, conversation_id),
        )
    ).fetchone()
    assert peer is not None
    created = False
    for reservation_id, raw in rows:
        try:
            payload = _ReservationPayload.model_validate(raw)
        except ValidationError:
            due = None
        else:
            due = resolve(payload.when_text, delivered_at, payload.date_rules) or resolve(
                payload.when_text, payload.validation_basis, payload.date_rules
            )
            if due is not None:
                if await _register(tx, conversation_id, peer[0], reservation_id, payload, due):
                    created = True
                continue
        await tx.conn.execute(
            """UPDATE public.reservations SET status = 'released' WHERE reservation_id = %s""",
            (reservation_id,),
        )
        await tx.event(
            EventType.PROMISE_DATE_UNRESOLVED,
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
) -> bool:
    halfwidth = "".join(
        normalize("NFKC", char) if east_asian_width(char) == "F" else char for char in payload.topic
    )
    topic_key = "".join(halfwidth.split()).translate(_ASCII_LOWER)
    identity = dumps(
        [str(conversation_id), topic_key, due.astimezone(TZ).date().isoformat()], ensure_ascii=False
    )
    # Keep arbitrary-length model topics out of the unique index key.
    dedupe_key = sha256(identity.encode()).hexdigest()
    row = await (
        await tx.conn.execute(
            """
            INSERT INTO public.promises (
                promise_id, character_id, conversation_id, person_id, topic, topic_key,
                when_text, due_world_time, status, dedupe_key
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'pending', %s)
            ON CONFLICT (dedupe_key) DO NOTHING RETURNING promise_id
            """,
            (
                new_id(),
                tx.character_id,
                conversation_id,
                person_id,
                payload.topic,
                topic_key,
                payload.when_text,
                due,
                dedupe_key,
            ),
        )
    ).fetchone()
    created = row is not None
    if row is None:
        row = await (
            await tx.conn.execute(
                "SELECT promise_id FROM public.promises WHERE dedupe_key = %s", (dedupe_key,)
            )
        ).fetchone()
        assert row is not None
        await tx.event(
            EventType.PROMISE_DEDUPLICATED,
            promise_id=str(row[0]),
            reservation_id=str(reservation_id),
        )
    else:
        await tx.schedule(conversation_id, "promise_due", f"{row[0]}:1", due)
    await tx.conn.execute(
        "INSERT INTO public.promise_sources (promise_id, reservation_id) VALUES (%s, %s)",
        (row[0], reservation_id),
    )
    await tx.conn.execute(
        "UPDATE public.reservations SET status = 'committed' WHERE reservation_id = %s",
        (reservation_id,),
    )
    return created
