"""Planning, sending, and confirming private-chat outbox messages."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID

from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb
from pydantic import ValidationError

from human.channels.base import Conversation, Receipt
from human.core.events import EventType
from human.core.ids import new_id
from human.core.rng import Rng
from human.expression.chat import first_send_time, next_send_time, split_messages, typing_time
from human.mind.chat import ChatOutput, PromiseSnapshot, chat_output_for
from human.persona import check_key_facts
from human.promises.store import (
    CancellationReason,
    advance_pending,
    claim,
    commit_reservations,
    get_pending,
    settle_outbox,
)
from human.store.chat import (
    ChatTransaction,
    Mail,
    Room,
    Thought,
    discard_thought,
    fail_thought,
    load_thought,
)
from human.store.world import self_facts_at
from human.store.world_commitments import (
    anchors_to_reserve,
    confirm_anchors,
    confirm_plans,
    plans_can_send,
)
from human.world.anchors import message_anchor_spans

_RECONCILE_LOOKUP_LIMIT = 12
_RECONCILE_BACKOFF_SECONDS = 60 * 60


@dataclass(frozen=True, slots=True)
class OutboxEntry:
    id: UUID
    batch_id: UUID
    conversation_id: UUID
    content: str
    send_started_at: datetime | None
    status: str
    based_on_version: int
    started_version: int | None
    fulfills_promise_id: UUID | None


@dataclass(frozen=True, slots=True)
class Delivery:
    entry: OutboxEntry
    conversation: Conversation
    started_at: datetime


@dataclass(frozen=True, slots=True)
class SentConfirmation:
    registered_promise: bool = False


@dataclass(frozen=True, slots=True)
class BoundQuestion:
    promise_id: UUID
    outbox_id: UUID


class _PromiseClaimLost(Exception):
    """Roll back all claims made for a single output."""


async def _discard_result(tx: ChatTransaction, thought: Thought, room: Room) -> bool:
    assert thought.result is not None
    paused = (
        thought.skip_reason == "paused" or thought.result.get("was_paused") or tx.mode != "normal"
    )
    version_changed = room.version != thought.version
    if thought.trigger != "promise":
        return bool(paused or version_changed)
    pending = await get_pending(tx, room.id, thought.trigger_ref)
    if pending is None or thought.skip_reason == "stale":
        return True
    if paused or version_changed:
        await advance_pending(tx, room.id, thought.trigger_ref, "pause" if paused else "version")
        return True
    return False


async def _claim_questions(
    tx: ChatTransaction, thought: Thought, snapshot: PromiseSnapshot | None, output: ChatOutput
) -> dict[str, BoundQuestion] | None:
    if not output.due_promises:
        return {}
    assert snapshot is not None
    entries = {entry.handle: entry for entry in snapshot.due_promises}
    questions: dict[str, BoundQuestion] = {}
    try:
        async with tx.conn.transaction():
            for decision in output.due_promises:
                if not decision.asked:
                    continue
                assert decision.message_key is not None
                entry = entries[decision.handle]
                outbox_id = new_id()
                if not await claim(tx, thought.conversation_id, entry, outbox_id):
                    raise _PromiseClaimLost
                questions[decision.message_key] = BoundQuestion(entry.promise_id, outbox_id)
    except _PromiseClaimLost:
        return None
    return questions


async def process_thought_done(tx: ChatTransaction, item: Mail, rng: Rng) -> bool:
    thought = await load_thought(tx, UUID(item.ref))
    room = await tx.room(thought.conversation_id)
    assert thought.result is not None and thought.input_snapshot is not None
    if await _discard_result(tx, thought, room):
        await discard_thought(tx, thought, room)
        await tx.finish_mail(item, superseded=True)
        return False

    failure = thought.result.get("failure")
    snapshot = None
    output = None
    later_at = None
    try:
        if failure is None:
            if "validation_basis" in thought.input_snapshot:
                snapshot = PromiseSnapshot.model_validate(
                    {key: thought.input_snapshot.get(key) for key in PromiseSnapshot.model_fields}
                )
            output_type = chat_output_for(snapshot) if snapshot is not None else ChatOutput
            output = output_type.model_validate(thought.result["output"])
            if output.future_plans and snapshot is None:
                failure = "InvalidChatOutput"
            if output.reply == "now" and await _has_fact_conflicts(
                tx, [message.text for message in output.messages], thought_id=thought.id
            ):
                failure = "KeyFactConflict"
            if thought.trigger != "promise" and output.later_minutes is not None:
                later_at = (tx.now + timedelta(minutes=output.later_minutes)).astimezone(UTC)
    except (OverflowError, ValidationError):
        failure = "InvalidChatOutput"
    if failure is not None:
        if thought.trigger == "promise":
            await advance_pending(tx, room.id, thought.trigger_ref, "failed")
        await fail_thought(tx, thought, str(failure))
        await tx.finish_mail(item, superseded=True)
        return False

    assert output is not None
    questions = await _claim_questions(tx, thought, snapshot, output)
    if questions is None:
        await discard_thought(tx, thought, room)
        await tx.finish_mail(item, superseded=True)
        return False
    decision_id = await _record_decision(tx, thought, output)
    if thought.trigger == "promise" and not questions:
        await advance_pending(tx, room.id, thought.trigger_ref, "failed")
    elif output.reply == "now":
        await _plan_batch(
            tx, thought, decision_id, room.channel.channel, output, rng, snapshot, questions
        )
    elif later_at is not None:
        await tx.schedule(room.id, "later", str(thought.id), later_at)
    await tx.finish_mail(item)
    return bool(questions)


async def _has_fact_conflicts(
    tx: ChatTransaction,
    messages: Sequence[str],
    *,
    thought_id: UUID | None = None,
    outbox_id: UUID | None = None,
) -> bool:
    facts = await self_facts_at(tx.conn, tx.character_id, tx.now)
    keys = sorted(
        {
            violation.fact_key
            for message in messages
            for violation in check_key_facts(message, facts)
        }
    )
    if not keys:
        return False
    await tx.event(
        EventType.KEY_FACT_CONFLICT,
        fact_keys=keys,
        thought_id=str(thought_id) if thought_id is not None else None,
        outbox_id=str(outbox_id) if outbox_id is not None else None,
    )
    return True


async def _record_decision(tx: ChatTransaction, thought: Thought, output: ChatOutput) -> UUID:
    assert thought.result is not None and thought.input_snapshot is not None
    decision_id = new_id()
    call_ids = thought.result["call_ids"]
    assert isinstance(call_ids, list)
    await tx.conn.execute(
        """
        INSERT INTO public.decision_records (
            decision_id, character_id, trace_id, world_time, trigger_kind, trigger_ref,
            conversation_id, input_snapshot, decision, persona_version, prompt_version,
            params_version, model, llm_call_ids
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            decision_id,
            tx.character_id,
            thought.trace_id,
            tx.now,
            thought.trigger,
            thought.trigger_ref,
            thought.conversation_id,
            Jsonb(thought.input_snapshot),
            Jsonb(output.model_dump(mode="json")),
            thought.result.get("persona_version", "m2a-provisional"),
            "m3b-chat",
            "m2a-runtime",
            thought.result["model"],
            [UUID(value) for value in call_ids],
        ),
    )
    await tx.conn.execute(
        "UPDATE public.thoughts SET decision_id = %s WHERE thought_id = %s",
        (decision_id, thought.id),
    )
    await tx.event(
        EventType.CHAT_DECIDED,
        decision_id=str(decision_id),
        thought_id=str(thought.id),
        conversation_id=str(thought.conversation_id),
        reply=output.reply,
    )
    return decision_id


async def _plan_batch(
    tx: ChatTransaction,
    thought: Thought,
    decision_id: UUID,
    channel: str,
    output: ChatOutput,
    rng: Rng,
    snapshot: PromiseSnapshot | None,
    questions: dict[str, BoundQuestion],
) -> None:
    settings = tx.config.runtime
    batch_id = new_id()
    await tx.conn.execute(
        """
        INSERT INTO public.batches (
            batch_id, character_id, conversation_id, thought_id, based_on_version, status
        ) VALUES (%s, %s, %s, %s, %s, 'planned')
        """,
        (batch_id, tx.character_id, thought.conversation_id, thought.id, thought.version),
    )
    think = settings.thinking_seconds
    thinking_delay = timedelta(
        seconds=rng.stream("think-delay").uniform(think.minimum, think.maximum)
    )
    jitter = rng.stream("typing-jitter")
    assert thought.finished_at is not None
    planned_at = thought.finished_at
    ids_by_key: dict[str, UUID] = {}
    reservations: list[tuple[UUID, str, dict[str, object]]] = []
    draft_spans = {draft.key: message_anchor_spans(draft.text) for draft in output.messages}
    annotated: dict[str, set[tuple[object, object]]] = {}
    for detail in output.new_details:
        if detail.state_kind is not None:
            annotated.setdefault(detail.message_key, set()).add(
                (detail.state_kind, detail.state_value)
            )
    for index, part in enumerate(split_messages(output), start=1):
        question = questions.get(part.source_message_key)
        outbox_id = question.outbox_id if question is not None else new_id()
        typing = typing_time(
            part.text, jitter_seconds=jitter.uniform(0, settings.typing_jitter_seconds)
        )
        planned_at = (
            first_send_time(thought.read_at, thought.finished_at, thinking_delay, typing)
            if index == 1
            else next_send_time(planned_at, typing)
        )
        ids_by_key[part.source_message_key] = outbox_id
        await tx.conn.execute(
            """
            INSERT INTO public.outbox (
                outbox_id, character_id, batch_id, seq_in_batch, source_message_key,
                conversation_id, channel, content, typing_seconds, planned_world_time,
                status, decision_id, fulfills_promise_id
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'planned', %s, %s)
            """,
            (
                outbox_id,
                tx.character_id,
                batch_id,
                index,
                part.source_message_key,
                thought.conversation_id,
                channel,
                part.text,
                typing.total_seconds(),
                planned_at,
                decision_id,
                question.promise_id if question is not None else None,
            ),
        )
        reservations.extend(
            (outbox_id, "self_anchor", {"state_kind": anchor.kind, "state_value": anchor.value})
            for anchor in anchors_to_reserve(
                part.text,
                annotated.get(part.source_message_key, ()),
                draft_spans=draft_spans[part.source_message_key],
                piece_start=part.start,
            )
        )
    reservations.extend(
        (ids_by_key[detail.message_key], "detail", {"text": detail.text})
        for detail in output.new_details
    )
    if output.promises or output.future_plans:
        assert snapshot is not None
        date_rules = snapshot.date_rules.model_dump(mode="json")
        reservations.extend(
            (
                ids_by_key[promise.message_key],
                "promise",
                {
                    "topic": promise.topic,
                    "when_text": promise.when_text,
                    "validation_basis": snapshot.validation_basis.isoformat(),
                    "date_rules": date_rules,
                },
            )
            for promise in output.promises
        )
        reservations.extend(
            (
                ids_by_key[plan.message_key],
                "plan",
                {
                    **plan.model_dump(mode="json"),
                    "date_rules": date_rules,
                    "validation_basis": snapshot.validation_basis.isoformat(),
                },
            )
            for plan in output.future_plans
        )
    for outbox_id, kind, payload in reservations:
        await tx.conn.execute(
            """
            INSERT INTO public.reservations
                (reservation_id, character_id, batch_id, outbox_id, kind, payload, status)
            VALUES (%s, %s, %s, %s, %s, %s, 'reserved')
            """,
            (
                new_id(),
                tx.character_id,
                batch_id,
                outbox_id,
                kind,
                Jsonb(payload),
            ),
        )


async def cancel_batch(
    tx: ChatTransaction,
    batch_id: UUID,
    reason: CancellationReason,
    *,
    rethink_unstarted: bool = True,
) -> None:
    batch = await (
        await tx.conn.execute(
            """
            SELECT b.conversation_id, b.thought_id, b.started_version, t.trigger_kind
            FROM public.batches b JOIN public.thoughts t USING (thought_id)
            WHERE b.character_id = %s AND b.batch_id = %s
            """,
            (tx.character_id, batch_id),
        )
    ).fetchone()
    assert batch is not None
    room_id, thought_id, started_version, trigger = batch
    cancelled = await (
        await tx.conn.execute(
            """
            UPDATE public.outbox SET status = 'cancelled'
            WHERE batch_id = %s AND status = 'planned'
            RETURNING outbox_id, fulfills_promise_id
            """,
            (batch_id,),
        )
    ).fetchall()
    for entry_id, promise_id in cancelled:
        await settle_outbox(tx, promise_id, entry_id, reason)
    await tx.conn.execute(
        """
        UPDATE public.reservations AS r SET status = 'released'
        FROM public.outbox AS o
        WHERE r.batch_id = %s AND r.outbox_id = o.outbox_id
            AND r.status = 'reserved' AND o.status IN ('cancelled', 'failed')
        """,
        (batch_id,),
    )
    await tx.conn.execute(
        "UPDATE public.batches SET status = 'cancelled' WHERE batch_id = %s", (batch_id,)
    )
    if (
        trigger != "promise"
        and rethink_unstarted
        and started_version is None
        and reason in ("pause", "restart_unstarted")
    ):
        await tx.schedule(room_id, "rethink", str(thought_id))


async def cancel_open_batches(tx: ChatTransaction, *, reason: Literal["pause", "restart"]) -> None:
    rows = await (
        await tx.conn.execute(
            """
            SELECT batch_id, started_version
            FROM public.batches WHERE character_id = %s AND status IN ('planned', 'sending')
            ORDER BY batch_seq
            """,
            (tx.character_id,),
        )
    ).fetchall()
    for batch_id, started_version in rows:
        cancellation: CancellationReason = (
            reason
            if reason == "pause"
            else ("restart_unstarted" if started_version is None else "restart_partial")
        )
        await cancel_batch(tx, batch_id, cancellation)


async def load_outbox(tx: ChatTransaction, outbox_id: UUID) -> OutboxEntry:
    row = await (
        await tx.conn.execute(
            """
            SELECT o.batch_id, o.conversation_id, o.content, o.send_started_world_time,
                   o.status, b.based_on_version, b.started_version, o.fulfills_promise_id
            FROM public.outbox o JOIN public.batches b ON b.batch_id = o.batch_id
            WHERE o.character_id = %s AND o.outbox_id = %s
            """,
            (tx.character_id, outbox_id),
        )
    ).fetchone()
    assert row is not None
    return OutboxEntry(outbox_id, *row)


async def begin_send(tx: ChatTransaction, outbox_id: UUID) -> Delivery | None:
    entry = await load_outbox(tx, outbox_id)
    if entry.status != "planned":
        return None
    room = await tx.room(entry.conversation_id)
    first = entry.started_version is None
    if tx.mode != "normal" or (first and room.version != entry.based_on_version):
        await cancel_batch(
            tx,
            entry.batch_id,
            "pause" if tx.mode != "normal" else "version",
            rethink_unstarted=room.version == entry.based_on_version,
        )
        await tx.advance_progress()
        return None
    failure = None
    if await _has_fact_conflicts(tx, [entry.content], outbox_id=entry.id):
        failure = "KeyFactConflict"
    elif not await plans_can_send(tx, entry.id):
        failure = "PlanDateUnresolved"
    if failure is not None:
        await cancel_batch(tx, entry.batch_id, "earlier_entry")
        row = await (
            await tx.conn.execute(
                "SELECT thought_id FROM public.batches WHERE batch_id = %s", (entry.batch_id,)
            )
        ).fetchone()
        assert row is not None
        await fail_thought(tx, await load_thought(tx, row[0]), failure)
        await tx.advance_progress()
        return None
    if first:
        await tx.conn.execute(
            "UPDATE public.batches SET status = 'sending', started_version = %s WHERE batch_id = %s",
            (room.version, entry.batch_id),
        )
    await tx.conn.execute(
        "UPDATE public.outbox SET status = 'sending', send_started_world_time = %s WHERE outbox_id = %s",
        (tx.now, entry.id),
    )
    await tx.advance_progress()
    return Delivery(entry, room.channel, tx.now)


async def fail_send(tx: ChatTransaction, entry: OutboxEntry, *, uncertain: bool) -> None:
    changed = await tx.conn.execute(
        """
        UPDATE public.outbox SET status = %s WHERE outbox_id = %s
          AND (status = 'sending' OR (NOT %s AND status = 'unverified'))
        """,
        ("unverified" if uncertain else "failed", entry.id, uncertain),
    )
    if changed.rowcount != 1:
        return
    await settle_outbox(
        tx, entry.fulfills_promise_id, entry.id, "uncertain" if uncertain else "failed"
    )
    await cancel_batch(tx, entry.batch_id, "earlier_entry")
    if uncertain:
        due = tx.now + timedelta(seconds=tx.config.runtime.reconcile_seconds)
        await tx.schedule(entry.conversation_id, "reconcile", str(entry.id), due)
    else:
        await tx.event(EventType.SEND_FAILED, outbox_id=str(entry.id))
    await tx.advance_progress()


async def confirm_sent(
    tx: ChatTransaction, outbox_id: UUID, receipt: Receipt
) -> SentConfirmation | None:
    """Claim one receipt and atomically record what was said and which details become facts."""
    entry = await load_outbox(tx, outbox_id)
    if entry.status == "sent":
        return SentConfirmation()
    if entry.status not in ("sending", "unverified"):
        return None
    try:
        async with tx.conn.transaction():
            changed = await tx.conn.execute(
                """
                UPDATE public.outbox SET status = 'sent', channel_receipt = %s, sent_world_time = %s
                WHERE outbox_id = %s AND status IN ('sending', 'unverified')
                """,
                (receipt.channel_receipt, receipt.delivered_world_time, entry.id),
            )
            if changed.rowcount != 1:
                return None
    except UniqueViolation as error:
        if error.diag.constraint_name != "outbox_channel_channel_receipt_key":
            raise
        return None

    await tx.conn.execute(
        """
        INSERT INTO public.messages (
            message_id, character_id, conversation_id, direction, outbox_id, content,
            sent_world_time, received_world_time
        ) VALUES (%s, %s, %s, 'outbound', %s, %s, %s, %s)
        ON CONFLICT (outbox_id) DO NOTHING
        """,
        (
            new_id(),
            tx.character_id,
            entry.conversation_id,
            entry.id,
            entry.content,
            receipt.delivered_world_time,
            tx.now,
        ),
    )
    await _commit_details(tx, entry.id)
    await confirm_anchors(tx, entry.id, receipt.delivered_world_time)
    await confirm_plans(tx, entry.id, receipt.delivered_world_time)
    registered = await commit_reservations(
        tx, entry.id, entry.conversation_id, receipt.delivered_world_time
    )
    await settle_outbox(tx, entry.fulfills_promise_id, entry.id, "confirmed")
    await _update_batch_after_receipt(tx, entry.batch_id, receipt.delivered_world_time)
    await tx.advance_progress(receipt.delivered_world_time)
    return SentConfirmation(registered)


async def _commit_details(tx: ChatTransaction, outbox_id: UUID) -> None:
    rows = await (
        await tx.conn.execute(
            """
            UPDATE public.reservations SET status = 'committed'
            WHERE outbox_id = %s AND kind = 'detail' AND status = 'reserved'
            RETURNING reservation_id, payload ->> 'text'
            """,
            (outbox_id,),
        )
    ).fetchall()
    for reservation_id, text in rows:
        await tx.conn.execute(
            """
            INSERT INTO public.self_facts
                (fact_id, character_id, text, source_reservation_id, committed_world_time)
            VALUES (%s, %s, %s, %s, %s) ON CONFLICT (source_reservation_id) DO NOTHING
            """,
            (new_id(), tx.character_id, text, reservation_id, tx.now),
        )


async def _update_batch_after_receipt(
    tx: ChatTransaction, batch_id: UUID, sent_at: datetime
) -> None:
    row = await (
        await tx.conn.execute(
            """
            SELECT outbox_id, typing_seconds FROM public.outbox
            WHERE batch_id = %s AND status = 'planned' ORDER BY seq_in_batch LIMIT 1
            """,
            (batch_id,),
        )
    ).fetchone()
    if row is not None:
        due = next_send_time(sent_at, timedelta(seconds=row[1]))
        await tx.conn.execute(
            "UPDATE public.outbox SET planned_world_time = %s WHERE outbox_id = %s",
            (due, row[0]),
        )
    else:
        await tx.conn.execute(
            """
            UPDATE public.batches SET status = 'sent'
            WHERE batch_id = %s AND NOT EXISTS (
                SELECT 1 FROM public.outbox WHERE batch_id = %s AND status <> 'sent'
            )
            """,
            (batch_id, batch_id),
        )


async def recover_outbox(tx: ChatTransaction) -> tuple[UUID, ...]:
    await cancel_open_batches(tx, reason="restart")
    rows = await (
        await tx.conn.execute(
            """
            UPDATE public.outbox AS o SET status = 'unverified'
            WHERE o.character_id = %s AND o.status IN ('sending', 'unverified')
              AND NOT EXISTS (
                  SELECT 1 FROM public.mailbox AS m
                  WHERE m.conversation_id = o.conversation_id AND m.kind = 'reconcile'
                    AND m.ref = o.outbox_id::text AND m.status <> 'pending'
              )
            RETURNING o.outbox_id, o.conversation_id
            """,
            (tx.character_id,),
        )
    ).fetchall()
    for outbox_id, room_id in rows:
        await tx.schedule(room_id, "reconcile", str(outbox_id))
    return tuple(row[0] for row in sorted(rows))


async def prepare_reconcile(tx: ChatTransaction, outbox_id: UUID) -> Delivery | None:
    entry = await load_outbox(tx, outbox_id)
    if entry.status != "unverified":
        return None
    assert entry.send_started_at is not None
    room = await tx.room(entry.conversation_id)
    return Delivery(entry, room.channel, entry.send_started_at)


async def matching_receipt(
    tx: ChatTransaction, delivery: Delivery, receipts: Sequence[Receipt], *, exact: bool
) -> Receipt | None:
    if not receipts:
        return None
    entry = delivery.entry
    rows = await (
        await tx.conn.execute(
            """
            SELECT channel_receipt FROM public.outbox
            WHERE channel = %s AND channel_receipt = ANY(%s)
            """,
            (delivery.conversation.channel, [receipt.channel_receipt for receipt in receipts]),
        )
    ).fetchall()
    claimed = {row[0] for row in rows}
    available = {r.channel_receipt: r for r in receipts if r.channel_receipt not in claimed}
    if len(available) != 1:
        return None
    (receipt,) = available.values()
    if exact:
        return receipt

    reverse = await (
        await tx.conn.execute(
            """
            SELECT outbox_id FROM public.outbox
            WHERE conversation_id = %s AND content = %s AND status = 'unverified'
                AND send_started_world_time <= %s
            LIMIT 2
            """,
            (entry.conversation_id, entry.content, receipt.delivered_world_time),
        )
    ).fetchall()
    return receipt if reverse == [(entry.id,)] else None


async def mark_reconcile_unmatched(tx: ChatTransaction, outbox_id: UUID) -> None:
    entry = await load_outbox(tx, outbox_id)
    if entry.status == "unverified":
        await settle_outbox(tx, entry.fulfills_promise_id, entry.id, "uncertain")


async def finish_reconcile(tx: ChatTransaction, outbox_id: UUID, *, lookup_at: datetime) -> None:
    # An early startup lookup must leave the scheduled retry available on a miss.
    pending = await (
        await tx.conn.execute(
            """
            SELECT m.mailbox_id, m.due_world_time, m.reconcile_attempts, o.status
            FROM public.mailbox m JOIN public.outbox o
                ON o.character_id = m.character_id AND o.outbox_id = %s
            WHERE m.character_id = %s AND m.kind = 'reconcile'
                AND m.ref = %s AND m.status = 'pending'
                AND (o.status <> 'unverified' OR m.due_world_time <= %s)
            """,
            (outbox_id, tx.character_id, str(outbox_id), lookup_at),
        )
    ).fetchone()
    if pending is not None:
        item_id, due, attempts, status = pending
        attempts += int(due <= lookup_at)
        retry = status == "unverified" and attempts < _RECONCILE_LOOKUP_LIMIT
        if retry:
            base = tx.config.runtime.reconcile_seconds
            delay = min(base * 2**attempts, max(base, _RECONCILE_BACKOFF_SECONDS))
            due = tx.now + timedelta(seconds=delay)
        await tx.conn.execute(
            """
            UPDATE public.mailbox SET status = %s, due_world_time = %s, reconcile_attempts = %s
            WHERE mailbox_id = %s
            """,
            ("pending" if retry else "done", due, attempts, item_id),
        )
    await tx.advance_progress()
