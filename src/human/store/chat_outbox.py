"""Planning, sending, and confirming private-chat outbox messages."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal, cast
from uuid import UUID

from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb
from pydantic import ValidationError

from human.channels.base import Conversation, Receipt
from human.core.events import EventType
from human.core.ids import new_id
from human.core.rng import Rng
from human.expression.chat import (
    MessagePart,
    first_send_time,
    next_send_time,
    split_messages,
    typing_time,
)
from human.memory.evolution import bind_outbox_term_uses
from human.memory.models import AudiencePolicy, CommitmentChangeDraft, CommitmentDraft
from human.memory.privacy import UNKNOWN_AUDIENCE, intersect_audiences, is_visible_to
from human.mind.chat import ChatOutput, PromiseSnapshot, chat_output_for, supports_m4
from human.persona import check_key_facts
from human.promises.store import (
    CancellationReason,
    advance_pending,
    apply_digest_commitments,
    care_is_ineligible,
    claim,
    commit_reservations,
    get_pending,
    resolve_due_decision,
    settle_outbox,
)
from human.social.models import RelationshipStage
from human.social.mood import clamp_reply_messages, reply_message_budget
from human.store import memory, memory_guards, social
from human.store.chat import (
    ChatTransaction,
    Mail,
    Room,
    Thought,
    audience_from_row,
    audience_values,
    confirm_selected_sticker,
    current_members,
    discard_thought,
    fail_thought,
    load_thought,
    members_at,
    peer_is_blocked,
    queue_exclusivity_retry,
    room_audience,
    selected_sticker,
)
from human.store.world import active_schedule_block, self_facts_at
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
    audience: AudiencePolicy = UNKNOWN_AUDIENCE
    sticker_asset_id: UUID | None = None
    is_romantic: bool = False
    expresses_dissatisfaction: bool = False
    proactive_impulse_id: UUID | None = None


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
    run_seq: int


class _PromiseClaimLost(Exception):
    """Roll back all claims made for a single output."""


async def _romantic_conflict(tx: ChatTransaction, room: Room) -> bool:
    partner = await social.romantic_partner(tx.conn, tx.character_id)
    return partner is not None and partner != room.peer_person_id


async def _retry_exclusivity(
    tx: ChatTransaction,
    room: Room,
    thought: Thought,
    *,
    gate: Literal["thought_done", "begin_send", "channel"],
    outbox_id: UUID | None = None,
    retry: bool = True,
) -> bool:
    await tx.event(
        EventType.ROMANTIC_EXCLUSIVITY_BLOCKED,
        gate=gate,
        conversation_id=str(room.id),
        thought_id=str(thought.id),
        outbox_id=str(outbox_id) if outbox_id is not None else None,
        exclusivity_retries=thought.exclusivity_retries,
    )
    return retry and await queue_exclusivity_retry(tx, thought, room)


async def _discard_result(tx: ChatTransaction, thought: Thought, room: Room) -> bool:
    assert thought.result is not None
    paused = (
        thought.skip_reason == "paused" or thought.result.get("was_paused") or tx.mode != "normal"
    )
    version_changed = room.version != thought.version
    promise_ref = thought.promise_ref
    if promise_ref is None:
        return bool(paused or version_changed)
    pending = await get_pending(tx, room.id, promise_ref)
    return bool(pending is None or thought.skip_reason == "stale" or paused or version_changed)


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
                entry = entries[decision.handle]
                allowed = await resolve_due_decision(
                    tx,
                    thought.conversation_id,
                    entry,
                    asked=decision.asked,
                    already_satisfied=decision.already_satisfied,
                )
                if not decision.asked:
                    continue
                if not allowed:
                    raise _PromiseClaimLost
                assert decision.message_key is not None
                outbox_id = new_id()
                if not await claim(tx, thought.conversation_id, entry, outbox_id):
                    raise _PromiseClaimLost
                questions[decision.message_key] = BoundQuestion(
                    entry.promise_id, outbox_id, entry.run_seq
                )
    except _PromiseClaimLost:
        return None
    return questions


async def process_thought_done(tx: ChatTransaction, item: Mail, rng: Rng) -> bool:
    thought = await load_thought(tx, UUID(item.ref))
    promise_ref = thought.promise_ref
    room = await tx.room(thought.conversation_id)
    assert thought.result is not None and thought.input_snapshot is not None
    if await peer_is_blocked(tx, room):
        await discard_thought(tx, thought, room, retry_ordinary=False)
        await tx.finish_mail(item, superseded=True)
        return False
    members = await current_members(tx, room.id)
    audience = _snapshot_audience(thought, room, members)
    if await _discard_result(tx, thought, room) or not is_visible_to(audience, room.kind, members):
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
                    {
                        key: thought.input_snapshot[key]
                        for key in PromiseSnapshot.model_fields
                        if key in thought.input_snapshot
                    }
                )
            output_type = chat_output_for(snapshot) if snapshot is not None else ChatOutput
            output = output_type.model_validate(thought.result["output"])
            if output.future_plans and snapshot is None:
                failure = "InvalidChatOutput"
            if output.reply == "now":
                sticker_ids = _snapshot_ids(thought.input_snapshot, "sticker_asset_ids")
                for draft in output.messages:
                    if draft.sticker_asset_id is None:
                        continue
                    asset = await selected_sticker(tx, draft.sticker_asset_id)
                    if (
                        asset is None
                        or asset.asset_id not in sticker_ids
                        or not is_visible_to(asset.audience, room.kind, members)
                        or intersect_audiences((asset.audience, audience)) != audience
                    ):
                        failure = "StickerAudienceChanged"
                        break
                if failure is None:
                    failure = await memory_guards.validate_reply(tx, thought, output)
            if promise_ref is None and output.later_minutes is not None:
                later_at = (tx.now + timedelta(minutes=output.later_minutes)).astimezone(UTC)
    except (OverflowError, ValidationError):
        failure = "InvalidChatOutput"
    if failure is not None:
        await fail_thought(tx, thought, str(failure))
        await tx.finish_mail(item, superseded=True)
        return False

    assert output is not None
    if snapshot is not None and snapshot.prompt_version == "m5-chat" and room.kind == "private":
        source_ids = frozenset(
            _snapshot_ids(thought.input_snapshot, "message_ids")
            + _snapshot_ids(thought.input_snapshot, "trigger_inbound_message_ids")
        )
        for signal in output.relationship_signals:
            await social.apply_message_signal(
                tx,
                room.id,
                signal.source_id,
                signal.kind,
                source_ids,
                romantic_intent=output.romantic_intent,
                reason=signal.reason,
                busy_until=signal.busy_until,
                busy_mode=signal.busy_mode,
            )
        if await peer_is_blocked(tx, room):
            await discard_thought(tx, thought, room, retry_ordinary=False)
            await tx.finish_mail(item, superseded=True)
            return False
    if output.romantic_tone and await _romantic_conflict(tx, room):
        await tx.conn.execute(
            "UPDATE public.thoughts SET status = 'discarded' WHERE thought_id = %s",
            (thought.id,),
        )
        if not await _retry_exclusivity(tx, room, thought, gate="thought_done"):
            if promise_ref is not None:
                await advance_pending(tx, room.id, promise_ref, "failed")
            await social.mark_impulse(tx, thought.proactive_impulse_id, "abandoned")
        await tx.finish_mail(item, superseded=True)
        return False
    executable = output
    if snapshot is not None and supports_m4(snapshot.prompt_version):
        assert thought.input_snapshot is not None
        updated = await apply_digest_commitments(
            tx,
            room.id,
            [
                CommitmentDraft(
                    source_message_id=care.source_message_id,
                    topic=care.topic,
                    when_text=care.when_text,
                    kind="care",
                )
                for care in output.cares
                if care.source_message_id is not None
            ],
            [
                CommitmentChangeDraft.model_validate(update.model_dump())
                for update in output.commitment_updates
            ],
            _snapshot_ids(thought.input_snapshot, "trigger_inbound_message_ids"),
            {entry.handle: (entry.promise_id, entry.run_seq) for entry in snapshot.active_promises},
        )
        executable = _without_superseded_questions(output, snapshot, updated)
    questions = await _claim_questions(tx, thought, snapshot, executable)
    if questions is None:
        await discard_thought(tx, thought, room)
        await tx.finish_mail(item, superseded=True)
        return False
    decision_id = await _record_decision(tx, thought, output)
    if promise_ref is not None and not questions:
        await advance_pending(tx, room.id, promise_ref, "failed")
    elif executable.reply == "now":
        await _plan_batch(
            tx,
            thought,
            decision_id,
            room,
            executable,
            rng,
            snapshot,
            questions,
            audience,
        )
    elif later_at is not None:
        await tx.schedule(room.id, "later", str(thought.id), later_at)
    else:
        await social.mark_impulse(tx, thought.proactive_impulse_id, "abandoned")
    await tx.finish_mail(item)
    return bool(questions)


def _without_superseded_questions(
    output: ChatOutput, snapshot: PromiseSnapshot, updated: frozenset[UUID]
) -> ChatOutput:
    handles = {entry.handle for entry in snapshot.due_promises if entry.promise_id in updated}
    if not handles:
        return output
    omitted = {
        decision.message_key
        for decision in output.due_promises
        if decision.handle in handles and decision.message_key is not None
    }
    messages = [draft for draft in output.messages if draft.key not in omitted]
    return output.model_copy(
        update={
            "reply": "seen_no_reply" if output.reply == "now" and not messages else output.reply,
            "messages": messages,
            "due_promises": [item for item in output.due_promises if item.handle not in handles],
            "new_details": [item for item in output.new_details if item.message_key not in omitted],
            "promises": [item for item in output.promises if item.message_key not in omitted],
            "cares": [item for item in output.cares if item.message_key not in omitted],
            "future_plans": [
                item for item in output.future_plans if item.message_key not in omitted
            ],
            "fact_claims": [item for item in output.fact_claims if item.message_key not in omitted],
            "dissatisfaction_message_key": (
                output.dissatisfaction_message_key
                if output.dissatisfaction_message_key not in omitted
                else None
            ),
        },
    )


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


def _snapshot_ids(snapshot: dict[str, object], key: str) -> list[UUID]:
    values = snapshot.get(key)
    if not isinstance(values, list):
        return []
    return [UUID(value) for value in values]


def _snapshot_audience(thought: Thought, room: Room, members: frozenset[UUID]) -> AudiencePolicy:
    snapshot = thought.input_snapshot or {}
    if "required_visibility_scope" not in snapshot:
        return room_audience("private", members) if room.kind == "private" else UNKNOWN_AUDIENCE
    return audience_from_row(
        cast(str, snapshot["required_visibility_scope"]),
        cast(str, snapshot["required_source_scene"]),
        _snapshot_ids(snapshot, "required_audience_ids"),
    )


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
            thought.input_snapshot.get("prompt_version", "m3b-chat"),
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
    room: Room,
    output: ChatOutput,
    rng: Rng,
    snapshot: PromiseSnapshot | None,
    questions: dict[str, BoundQuestion],
    audience: AudiencePolicy,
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
    parts: dict[UUID, str] = {}
    selected_ids = _snapshot_ids(thought.input_snapshot or {}, "memory_term_ids")
    selected_terms = (
        [term for term in await memory.read_terms(tx) if term.term_id in selected_ids]
        if selected_ids
        else []
    )
    reservations: list[tuple[UUID, str, dict[str, object]]] = []
    draft_spans = {draft.key: message_anchor_spans(draft.text) for draft in output.messages}
    annotated: dict[str, set[tuple[object, object]]] = {}
    for detail in output.new_details:
        if detail.state_kind is not None:
            annotated.setdefault(detail.message_key, set()).add(
                (detail.state_kind, detail.state_value)
            )
    draft_stickers = {draft.key: draft.sticker_asset_id for draft in output.messages}
    outbound_parts: Sequence[MessagePart] = split_messages(output)
    if snapshot is not None and snapshot.prompt_version == "m5-chat":
        card = await social.current_relationship(tx, room.peer_person_id)
        stage = card.stage if card is not None else RelationshipStage.STRANGER
        budget = reply_message_budget(await social.current_mood(tx), stage, settings.social)
        bound_keys = frozenset(
            key
            for key in (
                output.dissatisfaction_message_key,
                *(item.message_key for item in output.new_details),
                *(item.message_key for item in output.promises),
                *(item.message_key for item in output.due_promises),
                *(item.message_key for item in output.future_plans),
                *(item.message_key for item in output.cares),
                *(item.message_key for item in output.fact_claims),
            )
            if key is not None
        )
        outbound_parts = clamp_reply_messages(outbound_parts, budget, protected_keys=bound_keys)
    for index, part in enumerate(outbound_parts, start=1):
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
        sticker_id = draft_stickers.pop(part.source_message_key, None)
        ids_by_key[part.source_message_key] = outbox_id
        parts[outbox_id] = part.text
        await tx.conn.execute(
            """
            INSERT INTO public.outbox (
                outbox_id, character_id, batch_id, seq_in_batch, source_message_key,
                conversation_id, channel, content, typing_seconds, planned_world_time,
                status, decision_id, fulfills_promise_id, fulfills_promise_run_seq,
                required_visibility_scope, required_source_scene, required_audience_ids,
                sticker_asset_id, is_romantic, expresses_dissatisfaction, proactive_impulse_id
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'planned', %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s
            )
            """,
            (
                outbox_id,
                tx.character_id,
                batch_id,
                index,
                part.source_message_key,
                thought.conversation_id,
                room.channel.channel,
                part.text,
                typing.total_seconds(),
                planned_at,
                decision_id,
                question.promise_id if question is not None else None,
                question.run_seq if question is not None else None,
                *audience_values(audience),
                sticker_id,
                output.romantic_tone,
                part.source_message_key == output.dissatisfaction_message_key,
                thought.proactive_impulse_id,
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
        (
            ids_by_key[detail.message_key],
            "blank_fact" if detail.fact_slot else "detail",
            {"fact_slot": detail.fact_slot, "fact_value": detail.fact_value}
            if detail.fact_slot
            else {"text": detail.text},
        )
        for detail in output.new_details
    )
    reservations.extend(await memory_guards.reserve_disclosure_parts(tx, thought, parts))
    for outbox_id, body in parts.items():
        for usage in bind_outbox_term_uses(outbox_id, body, selected_terms):
            await tx.conn.execute(
                """
                INSERT INTO public.outbox_used_terms (character_id, outbox_id, term_id)
                VALUES (%s,%s,%s) ON CONFLICT DO NOTHING
                """,
                (tx.character_id, outbox_id, usage.term_id),
            )
    outbound_cares = [care for care in output.cares if care.message_key is not None]
    if output.promises or output.future_plans or outbound_cares:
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
                ids_by_key[care.message_key],
                "care",
                {
                    "topic": care.topic,
                    "when_text": care.when_text,
                    "validation_basis": snapshot.validation_basis.isoformat(),
                    "date_rules": date_rules,
                },
            )
            for care in outbound_cares
            if care.message_key is not None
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
    keep_promise_round: bool = False,
) -> None:
    batch = await (
        await tx.conn.execute(
            """
            SELECT b.conversation_id, b.thought_id, b.started_version,
                   (t.trigger_kind = 'promise' OR t.promise_retry_ref IS NOT NULL),
                   t.proactive_impulse_id
            FROM public.batches b JOIN public.thoughts t USING (thought_id)
            WHERE b.character_id = %s AND b.batch_id = %s
            """,
            (tx.character_id, batch_id),
        )
    ).fetchone()
    assert batch is not None
    room_id, thought_id, started_version, owns_promise, impulse_id = batch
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
        await settle_outbox(
            tx, promise_id, entry_id, "exclusivity_rethink" if keep_promise_round else reason
        )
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
        not owns_promise
        and rethink_unstarted
        and started_version is None
        and reason in ("pause", "restart_unstarted")
    ):
        await tx.schedule(room_id, "rethink", str(thought_id))
    elif reason != "romantic_exclusivity":
        await social.mark_impulse(tx, impulse_id, "expired")


async def cancel_planned_entry(
    tx: ChatTransaction, outbox_id: UUID, reason: CancellationReason
) -> None:
    row = await (
        await tx.conn.execute(
            """
            UPDATE public.outbox SET status = 'cancelled'
            WHERE character_id = %s AND outbox_id = %s AND status = 'planned'
            RETURNING batch_id, fulfills_promise_id, proactive_impulse_id
            """,
            (tx.character_id, outbox_id),
        )
    ).fetchone()
    if row is None:
        return
    batch_id, promise_id, impulse_id = row
    await settle_outbox(tx, promise_id, outbox_id, reason)
    await tx.conn.execute(
        "UPDATE public.reservations SET status = 'released' "
        "WHERE character_id = %s AND outbox_id = %s AND status = 'reserved'",
        (tx.character_id, outbox_id),
    )
    changed = await tx.conn.execute(
        """
        UPDATE public.batches SET status = 'cancelled'
        WHERE character_id = %s AND batch_id = %s AND NOT EXISTS (
            SELECT 1 FROM public.outbox
            WHERE batch_id = %s AND status IN ('planned', 'sending')
        )
        """,
        (tx.character_id, batch_id, batch_id),
    )
    if changed.rowcount:
        await social.mark_impulse(tx, impulse_id, "expired")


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
                   o.status, b.based_on_version, b.started_version, o.fulfills_promise_id,
                   o.required_visibility_scope, o.required_source_scene, o.required_audience_ids,
                   o.sticker_asset_id, o.is_romantic, o.expresses_dissatisfaction, o.proactive_impulse_id
            FROM public.outbox o JOIN public.batches b ON b.batch_id = o.batch_id
            WHERE o.character_id = %s AND o.outbox_id = %s
            """,
            (tx.character_id, outbox_id),
        )
    ).fetchone()
    assert row is not None
    (
        batch_id,
        conversation_id,
        content,
        started,
        status,
        version,
        started_version,
        promise_id,
        scope,
        scene,
        ids,
        sticker_asset_id,
        is_romantic,
        expresses_dissatisfaction,
        proactive_impulse_id,
    ) = row
    return OutboxEntry(
        outbox_id,
        batch_id,
        conversation_id,
        content,
        started,
        status,
        version,
        started_version,
        promise_id,
        audience_from_row(scope, scene, ids),
        sticker_asset_id,
        is_romantic,
        expresses_dissatisfaction,
        proactive_impulse_id,
    )


async def _batch_thought(tx: ChatTransaction, batch_id: UUID) -> Thought:
    row = await (
        await tx.conn.execute(
            "SELECT thought_id FROM public.batches WHERE character_id = %s AND batch_id = %s",
            (tx.character_id, batch_id),
        )
    ).fetchone()
    assert row is not None
    return await load_thought(tx, row[0])


async def _cancel_romantic_batch(
    tx: ChatTransaction, entry: OutboxEntry, room: Room, *, gate: Literal["channel", "begin_send"]
) -> None:
    thought = await _batch_thought(tx, entry.batch_id)
    sent_or_unresolved = await (
        await tx.conn.execute(
            """
            SELECT 1 FROM public.outbox
            WHERE character_id = %s AND batch_id = %s AND status IN ('sent', 'sending', 'unverified')
            LIMIT 1
            """,
            (tx.character_id, entry.batch_id),
        )
    ).fetchone()
    retry = await _retry_exclusivity(
        tx, room, thought, gate=gate, outbox_id=entry.id, retry=sent_or_unresolved is None
    )
    promise_ref = thought.promise_ref
    keep_promise_round = retry and promise_ref is not None
    if gate == "channel":
        await settle_outbox(
            tx,
            entry.fulfills_promise_id,
            entry.id,
            "exclusivity_rethink" if keep_promise_round else "romantic_exclusivity",
        )
    await cancel_batch(
        tx, entry.batch_id, "romantic_exclusivity", keep_promise_round=keep_promise_round
    )
    if not retry:
        if promise_ref is not None:
            await advance_pending(tx, room.id, promise_ref, "failed")
        await social.mark_impulse(tx, entry.proactive_impulse_id, "abandoned")
    await tx.advance_progress()


async def reject_romantic_delivery(tx: ChatTransaction, entry: OutboxEntry) -> None:
    changed = await tx.conn.execute(
        """
        UPDATE public.outbox SET status = 'cancelled'
        WHERE character_id = %s AND outbox_id = %s AND status = 'sending'
        """,
        (tx.character_id, entry.id),
    )
    if changed.rowcount == 1:
        room = await tx.room(entry.conversation_id)
        await _cancel_romantic_batch(tx, entry, room, gate="channel")


async def _proactive_first_send_allowed(tx: ChatTransaction, entry: OutboxEntry) -> bool:
    assert entry.proactive_impulse_id is not None
    block = await active_schedule_block(tx.conn, tx.character_id, tx.now)
    if (
        block is None
        or block.provisional
        or not await social.proactive_send_allowed(
            tx, entry.proactive_impulse_id, block.block.phone_availability
        )
    ):
        return False
    due = await (
        await tx.conn.execute(
            """
            SELECT 1 FROM public.mailbox WHERE character_id = %(char)s
                AND conversation_id = %(room)s AND kind = 'promise_due' AND status = 'pending'
                AND due_world_time <= %(now)s
            UNION ALL
            SELECT 1 FROM public.thoughts WHERE character_id = %(char)s
                AND conversation_id = %(room)s
                AND (trigger_kind = 'promise' OR promise_retry_ref IS NOT NULL)
                AND status IN ('queued', 'running', 'waiting_world')
            UNION ALL
            SELECT 1 FROM public.outbox o JOIN public.promises p
                ON p.character_id = o.character_id AND p.asking_outbox_id = o.outbox_id
            WHERE o.character_id = %(char)s AND o.conversation_id = %(room)s
                AND o.status = 'planned' AND o.batch_id <> %(batch)s
            LIMIT 1
            """,
            {
                "char": tx.character_id,
                "room": entry.conversation_id,
                "batch": entry.batch_id,
                "now": tx.now,
            },
        )
    ).fetchone()
    return due is None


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
    if await peer_is_blocked(tx, room):
        await cancel_batch(tx, entry.batch_id, "relationship_blocked")
        await tx.advance_progress()
        return None
    if entry.is_romantic and await _romantic_conflict(tx, room):
        await _cancel_romantic_batch(tx, entry, room, gate="begin_send")
        return None
    if await care_is_ineligible(tx, entry.fulfills_promise_id):
        await cancel_planned_entry(tx, entry.id, "care_ineligible")
        await tx.advance_progress()
        return None
    if (
        first
        and entry.proactive_impulse_id is not None
        and not await _proactive_first_send_allowed(tx, entry)
    ):
        await cancel_batch(tx, entry.batch_id, "proactive_expired")
        await tx.advance_progress()
        return None
    members = await current_members(tx, room.id)
    sticker = await selected_sticker(tx, entry.sticker_asset_id) if entry.sticker_asset_id else None
    if not is_visible_to(entry.audience, room.kind, members) or (
        entry.sticker_asset_id is not None
        and (sticker is None or not is_visible_to(sticker.audience, room.kind, members))
    ):
        await tx.event(EventType.PRIVACY_SEND_BLOCKED, outbox_id=str(entry.id))
        await cancel_batch(tx, entry.batch_id, "earlier_entry", rethink_unstarted=False)
        await tx.advance_progress()
        return None
    thought = await _batch_thought(tx, entry.batch_id)
    failure = None
    if supports_m4((thought.input_snapshot or {}).get("prompt_version")):
        assert thought.result is not None
        try:
            output = ChatOutput.model_validate(
                thought.result["output"], context="delivered_or_planned_decision"
            )
        except ValidationError:
            failure = "InvalidChatOutput"
        else:
            failure = await memory_guards.validate_reply(tx, thought, output, outbox_id=entry.id)
    elif await _has_fact_conflicts(tx, [entry.content], outbox_id=entry.id):
        failure = "KeyFactConflict"
    if failure is None and not await plans_can_send(tx, entry.id):
        failure = "PlanDateUnresolved"
    if failure is not None:
        await cancel_batch(tx, entry.batch_id, "earlier_entry")
        await fail_thought(tx, thought, failure)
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


async def fail_send(
    tx: ChatTransaction, entry: OutboxEntry, *, uncertain: bool, audience_rejected: bool = False
) -> None:
    changed = await tx.conn.execute(
        """
        UPDATE public.outbox SET status = %s WHERE outbox_id = %s
          AND (status = 'sending' OR (NOT %s AND status = 'unverified'))
        """,
        (
            "unverified" if uncertain else "cancelled" if audience_rejected else "failed",
            entry.id,
            uncertain,
        ),
    )
    if changed.rowcount != 1:
        return
    outcome: Literal["uncertain", "failed", "relationship_blocked"]
    if uncertain:
        outcome = "uncertain"
    else:
        room = await tx.room(entry.conversation_id)
        outcome = "relationship_blocked" if await peer_is_blocked(tx, room) else "failed"
    await settle_outbox(tx, entry.fulfills_promise_id, entry.id, outcome)
    await cancel_batch(tx, entry.batch_id, "earlier_entry")
    if uncertain:
        due = tx.now + timedelta(seconds=tx.config.runtime.reconcile_seconds)
        await tx.schedule(entry.conversation_id, "reconcile", str(entry.id), due)
    else:
        event = EventType.PRIVACY_SEND_BLOCKED if audience_rejected else EventType.SEND_FAILED
        await tx.event(event, outbox_id=str(entry.id))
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

    room = await tx.room(entry.conversation_id)
    at_delivery = await members_at(tx.conn, tx.character_id, room.id, receipt.delivered_world_time)
    spoken_audience = (
        intersect_audiences((entry.audience, room_audience(room.kind, at_delivery)))
        or UNKNOWN_AUDIENCE
    )
    await tx.conn.execute(
        """
        INSERT INTO public.messages (
            message_id, character_id, conversation_id, direction, outbox_id, content,
            sent_world_time, received_world_time, visibility_scope, source_scene,
            audience_person_ids, trusted_channel_seq
        ) VALUES (%s, %s, %s, 'outbound', %s, %s, %s, %s, %s, %s, %s, %s)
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
            *audience_values(spoken_audience),
            receipt.trusted_channel_seq,
        ),
    )
    await confirm_selected_sticker(tx, entry.id)
    await memory_guards.confirm_guards(
        tx, room.id, entry.id, receipt.delivered_world_time, receipt.trusted_channel_seq
    )
    await tx.conn.execute(
        """
        WITH used AS (
            UPDATE public.outbox_used_terms SET applied = true
            WHERE character_id = %s AND outbox_id = %s AND NOT applied RETURNING term_id
        )
        UPDATE public.learned_terms t SET use_count = use_count + 1,
            last_used_world_time = GREATEST(last_used_world_time, %s)
        FROM used WHERE t.character_id = %s AND t.term_id = used.term_id
        """,
        (tx.character_id, entry.id, receipt.delivered_world_time, tx.character_id),
    )
    await _commit_details(tx, entry.id)
    await confirm_anchors(tx, entry.id, receipt.delivered_world_time)
    await confirm_plans(tx, entry.id, receipt.delivered_world_time)
    registered = await commit_reservations(
        tx, entry.id, entry.conversation_id, receipt.delivered_world_time
    )
    await settle_outbox(tx, entry.fulfills_promise_id, entry.id, "confirmed")
    await social.record_outbound(
        tx,
        room.peer_person_id,
        receipt.delivered_world_time,
        warns_dissatisfaction=entry.expresses_dissatisfaction,
        impulse_id=entry.proactive_impulse_id,
    )
    await _update_batch_after_receipt(tx, entry.batch_id, receipt.delivered_world_time)
    await tx.advance_progress(receipt.delivered_world_time)
    from human.store.memory_jobs import refresh_digest_alarm

    if not await peer_is_blocked(tx, room):
        await refresh_digest_alarm(tx, entry.conversation_id)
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


async def finish_reconcile(
    tx: ChatTransaction,
    outbox_id: UUID,
    *,
    lookup_at: datetime,
    confirmed_missing: bool = False,
) -> None:
    # An early startup lookup must leave the scheduled retry available on a miss.
    pending = await (
        await tx.conn.execute(
            """
            SELECT m.mailbox_id, m.due_world_time, m.reconcile_attempts, o.status,
                   o.proactive_impulse_id IS NOT NULL AND o.seq_in_batch = 1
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
        item_id, due, attempts, status, proactive_first = pending
        attempts += int(due <= lookup_at)
        retry = status == "unverified" and attempts < _RECONCILE_LOOKUP_LIMIT
        if retry:
            base = tx.config.runtime.reconcile_seconds
            delay = min(base * 2**attempts, max(base, _RECONCILE_BACKOFF_SECONDS))
            due = tx.now + timedelta(seconds=delay)
        elif status == "unverified" and proactive_first and confirmed_missing:
            await fail_send(tx, await load_outbox(tx, outbox_id), uncertain=False)
        await tx.conn.execute(
            """
            UPDATE public.mailbox SET status = %s, due_world_time = %s, reconcile_attempts = %s
            WHERE mailbox_id = %s
            """,
            ("pending" if retry else "done", due, attempts, item_id),
        )
    await tx.advance_progress()
