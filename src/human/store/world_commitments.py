"""Apply world commitments only after a message has a confirmed delivery."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID

from psycopg import AsyncConnection, sql
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb
from pydantic import AwareDatetime

from human.core.clock import TZ
from human.core.events import EventType
from human.memory.models import AudiencePolicy, TargetScene
from human.memory.privacy import is_visible_to
from human.mind.chat import MAX_MESSAGE_LENGTH, FuturePlanDraft
from human.promises.dates import DAY_PERIODS, PromiseDateRules
from human.world.anchors import OwnStateAnchor, message_anchor_spans, message_anchors
from human.world.schedule import PlannedIntention

if TYPE_CHECKING:
    from human.store.chat import ChatTransaction


# The original sequence includes cancelled pieces so their offsets remain stable.
_ANCHOR_DRAFT_JOIN = sql.SQL("""
    LEFT JOIN public.decision_records d
      ON d.decision_id = o.decision_id AND d.character_id = o.character_id
    CROSS JOIN LATERAL (
        SELECT CASE WHEN d.decision->'messages' IS NULL THEN (
            SELECT o.content WHERE NOT EXISTS (
                SELECT 1 FROM public.outbox sibling
                WHERE sibling.batch_id = o.batch_id
                  AND sibling.source_message_key = o.source_message_key
                  AND sibling.outbox_id <> o.outbox_id
            )
        ) ELSE (
            SELECT item->>'text'
            FROM jsonb_array_elements(CASE WHEN jsonb_typeof(d.decision->'messages') = 'array'
                                          THEN d.decision->'messages' ELSE '[]'::jsonb END) AS draft(item)
            WHERE item->>'key' = o.source_message_key AND jsonb_typeof(item->'text') = 'string'
            LIMIT 1
        ) END AS content
    ) original
    LEFT JOIN LATERAL (
        SELECT COALESCE(sum(char_length(sibling.content)) FILTER (
            WHERE sibling.seq_in_batch < o.seq_in_batch
        ), 0) AS start_offset
        FROM public.outbox sibling
        WHERE sibling.batch_id = o.batch_id AND sibling.source_message_key = o.source_message_key
        HAVING string_agg(sibling.content, '' ORDER BY sibling.seq_in_batch) = original.content
    ) piece ON TRUE
""")


class _ReservedPlan(FuturePlanDraft):
    date_rules: PromiseDateRules
    validation_basis: AwareDatetime | None = None

    def original_basis(self, thought_basis: str | None) -> datetime | None:
        return self.validation_basis or (
            datetime.fromisoformat(thought_basis) if thought_basis else None
        )

    def send_target(
        self, content: str, basis: datetime, *, allow_dual_date: bool = True
    ) -> datetime | None:
        binding = self.bind_message(content, basis=basis, date_rules=self.date_rules)
        if binding is None or (not allow_dual_date and binding.calendar_day is not None):
            return None
        return binding.resolve(basis, self.date_rules)


async def plans_can_send(tx: ChatTransaction, outbox_id: UUID) -> bool:
    rows = await (
        await tx.conn.execute(
            """
            SELECT r.reservation_id, r.payload, o.content, d.input_snapshot->>'validation_basis'
            FROM public.reservations r
            JOIN public.outbox o USING (outbox_id, character_id)
            LEFT JOIN public.decision_records d
              ON d.decision_id = o.decision_id AND d.character_id = o.character_id
            WHERE r.character_id = %s AND r.outbox_id = %s
              AND r.kind = 'plan' AND r.status = 'reserved'
            """,
            (tx.character_id, outbox_id),
        )
    ).fetchall()
    valid = True
    for reservation_id, raw, content, thought_basis in rows:
        plan = _ReservedPlan.model_validate(raw)
        original_basis = plan.original_basis(thought_basis)
        send_target = plan.send_target(content, tx.now, allow_dual_date=original_basis is not None)
        original_target = (
            plan.send_target(content, original_basis) if original_basis is not None else send_target
        )
        if (
            send_target is None
            or original_target is None
            or send_target.date() != original_target.date()
        ):
            await tx.event(
                EventType.PLAN_DATE_UNRESOLVED,
                outbox_id=str(outbox_id),
                reservation_id=str(reservation_id),
                phase="before_send",
            )
            valid = False
    return valid


async def confirm_plans(tx: ChatTransaction, outbox_id: UUID, delivered_at: datetime) -> None:
    from human.store.world import replan_confirmed_intentions

    rows = await (
        await tx.conn.execute(
            """
            SELECT r.reservation_id, r.payload,
                   d.input_snapshot->>'validation_basis', o.send_started_world_time, o.content,
                   m.visibility_scope, m.source_scene, m.audience_person_ids
            FROM public.reservations r
            JOIN public.outbox o USING (outbox_id, character_id)
            JOIN public.messages m USING (outbox_id, character_id)
            JOIN public.decision_records d
              ON d.decision_id = o.decision_id AND d.character_id = o.character_id
            WHERE r.character_id = %s AND r.outbox_id = %s AND r.kind = 'plan'
              AND r.status = 'reserved'
            """,
            (tx.character_id, outbox_id),
        )
    ).fetchall()
    needs_replan = False
    for reservation_id, raw, thought_basis, send_started_at, content, scope, scene, ids in rows:
        plan = _ReservedPlan.model_validate(raw)
        original_basis = plan.original_basis(thought_basis) or send_started_at
        stated_basis = original_basis or delivered_at
        location_hint = plan.location_hint
        binding = plan.bind_message(
            content, basis=stated_basis, date_rules=plan.date_rules, recover_legacy_period=True
        )
        if binding is None and location_hint is not None:
            binding = plan.bind_message(
                content,
                check_location=False,
                basis=stated_basis,
                date_rules=plan.date_rules,
                recover_legacy_period=True,
            )
            location_hint = None
        if binding is None:
            await tx.conn.execute(
                """
                UPDATE public.reservations SET status = 'released'
                WHERE character_id = %s AND reservation_id = %s
                """,
                (tx.character_id, reservation_id),
            )
            continue
        recovered_deadline = binding.recovered_deadline
        target_at = recovered_deadline or binding.resolve(delivered_at, plan.date_rules)
        deferred = target_at is None or (
            recovered_deadline is not None and recovered_deadline <= delivered_at
        )
        if target_at is None and original_basis is not None:
            target_at = binding.resolve(original_basis, plan.date_rules)
            # A relative phrase can move to a later day at delivery. Keep an explicit bound
            # day and evaluate its original deadline against the actual delivery time.
            if binding.calendar_day is not None and target_at is not None:
                deferred = target_at <= delivered_at
        target_date = binding.calendar_day or (target_at or delivered_at.astimezone(TZ)).date()
        if deferred:
            await tx.event(
                EventType.PLAN_DATE_UNRESOLVED,
                outbox_id=str(outbox_id),
                reservation_id=str(reservation_id),
                phase="receipt",
                target_date=target_date.isoformat(),
                used_delivery_date=target_at is None and binding.calendar_day is None,
            )
        preferred_at = (
            target_at.time()
            if target_at is not None
            and "".join(binding.effective_when.split()).endswith(DAY_PERIODS)
            else None
        )
        intention = PlannedIntention(
            key=f"plan:{reservation_id}",
            target_date=target_date,
            confirmed_at=delivered_at,
            plan_text=plan.plan_text,
            location_hint=location_hint,
            preferred_at=preferred_at,
            status="deferred" if deferred else "confirmed",
        )
        result = await tx.conn.execute(
            """
            INSERT INTO public.planned_intentions (
                character_id, source_reservation_id, intention_key,
                target_date, confirmed_at, status, data, visibility_scope,
                source_scene, audience_person_ids
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (source_reservation_id) DO NOTHING
            """,
            (
                tx.character_id,
                reservation_id,
                intention.key,
                intention.target_date,
                intention.confirmed_at,
                intention.status,
                Jsonb(intention.model_dump(mode="json")),
                scope,
                scene,
                ids,
            ),
        )
        await tx.conn.execute(
            "UPDATE public.reservations SET status = 'committed' WHERE reservation_id = %s",
            (reservation_id,),
        )
        needs_replan |= result.rowcount == 1 and not deferred
    if needs_replan:
        await replan_confirmed_intentions(
            tx.conn,
            tx.character_id,
            tx.config.character_pack,
            tx.now,
            social_config=tx.config.runtime.social,
        )


async def render_block_anchors(
    conn: AsyncConnection[TupleRow],
    character_id: UUID,
    block_id: UUID,
    *,
    at: datetime | None = None,
    scene: TargetScene | None = None,
    members: frozenset[UUID] | None = None,
    restricted: list[tuple[str, AudiencePolicy]] | None = None,
) -> str | None:
    from human.store.chat import audience_from_row

    rows = await (
        await conn.execute(
            sql.SQL("""
            SELECT a.sent_world_time, o.content, original.content, piece.start_offset,
                   array_agg(ARRAY[a.state_kind, a.state_value]
                             ORDER BY a.state_kind, a.state_value),
                   COALESCE(m.visibility_scope, o.required_visibility_scope),
                   COALESCE(m.source_scene, o.required_source_scene),
                   CASE WHEN m.message_id IS NULL THEN o.required_audience_ids
                        ELSE m.audience_person_ids END
            FROM public.world_anchors a JOIN public.outbox o USING (character_id, outbox_id)
            LEFT JOIN public.messages m USING (character_id, outbox_id)
            {draft_join}
            WHERE a.character_id = %s AND a.block_id = %s
              AND a.sent_world_time <= COALESCE(%s, 'infinity'::timestamptz)
              AND piece.start_offset IS NOT NULL
            GROUP BY a.sent_world_time, a.outbox_id, o.content, original.content, piece.start_offset,
                     o.required_visibility_scope, o.required_source_scene, o.required_audience_ids,
                     m.message_id, m.visibility_scope, m.source_scene, m.audience_person_ids
            ORDER BY a.sent_world_time, a.outbox_id
            """).format(draft_join=_ANCHOR_DRAFT_JOIN),
            (character_id, block_id, at),
        )
    ).fetchall()
    phrases: dict[str, None] = {}
    for sent_at, content, draft_text, piece_start, stored, scope, source, ids in rows:
        policy = audience_from_row(scope, source, ids)
        if scene is not None and not is_visible_to(policy, scene, members):
            continue
        # Older rows may predate the privacy and time-scope checks.
        anchors = sorted(
            anchors_to_reserve(
                content,
                ((kind, value) for kind, value in stored),
                draft_spans=message_anchor_spans(draft_text),
                piece_start=piece_start,
            ),
            key=lambda anchor: (anchor.kind, anchor.value, anchor.verb),
        )
        for anchor in anchors:
            verb = anchor.verb if anchor.kind == "location" else "在"
            phrases[f"{sent_at.astimezone(TZ):%H:%M} {verb}{anchor.value}"] = None
            if restricted is not None and not policy.is_general:
                restricted.append((anchor.value, policy))
    return "，".join(phrases) or None


async def _store_anchors(
    conn: AsyncConnection[TupleRow],
    character_id: UUID,
    outbox_id: UUID,
    sent_at: datetime,
    anchors: tuple[OwnStateAnchor, ...],
) -> UUID | None:
    if not anchors:
        return None
    row = await (
        await conn.execute(
            """
            SELECT block_id FROM public.schedule_blocks
            WHERE character_id = %s AND NOT provisional AND superseded_at IS NULL
              AND start_at <= %s AND %s < end_at
            """,
            (character_id, sent_at, sent_at),
        )
    ).fetchone()
    if row is None:
        return None
    block_id: UUID = row[0]
    for anchor in anchors:
        await conn.execute(
            """
            INSERT INTO public.world_anchors (
                character_id, block_id, outbox_id, state_kind, state_value, state_verb,
                sent_world_time
            ) VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT DO NOTHING
            """,
            (
                character_id,
                block_id,
                outbox_id,
                anchor.kind,
                anchor.value,
                anchor.verb,
                sent_at,
            ),
        )
    return block_id


async def sync_block_summary(
    conn: AsyncConnection[TupleRow],
    character_id: UUID,
    block_id: UUID,
    now: datetime,
    *,
    proposed: str | None = None,
) -> None:
    """Write the same audience-scoped summary to the timeline and memory."""
    from human.store.chat import audience_from_row
    from human.store.memory_jobs import record_episode_source
    from human.world.schedule import ScheduleBlock

    row = await (
        await conn.execute(
            """
            SELECT data, actual_summary, visibility_scope, source_scene, audience_person_ids
            FROM public.schedule_blocks WHERE character_id = %s AND block_id = %s
                AND end_at <= %s FOR UPDATE
            """,
            (character_id, block_id, now),
        )
    ).fetchone()
    if row is None:
        return
    block = ScheduleBlock.model_validate(row[0])
    policy = audience_from_row(*row[2:])
    scene: TargetScene = "group" if policy.source_scene == "group" else "private"
    summary = await render_block_anchors(
        conn, character_id, block_id, scene=scene, members=frozenset(policy.audience_person_ids)
    )
    if summary is None:
        fallback = f"在{block.location}{block.title}。"
        has_anchors = await (
            await conn.execute(
                "SELECT 1 FROM public.world_anchors WHERE character_id = %s AND block_id = %s LIMIT 1",
                (character_id, block_id),
            )
        ).fetchone()
        summary = fallback if has_anchors else proposed or row[1] or fallback
    await conn.execute(
        """
        UPDATE public.schedule_blocks SET actual_summary = %s
        WHERE character_id = %s AND block_id = %s AND actual_summary IS DISTINCT FROM %s
        """,
        (summary, character_id, block_id, summary),
    )
    await record_episode_source(
        conn,
        character_id,
        effect_key=f"block:{block_id}",
        text=summary,
        occurred_at=block.end_at,
        audience=policy,
        now=now,
        replace_text=True,
    )


async def confirm_anchors(tx: ChatTransaction, outbox_id: UUID, sent_at: datetime) -> None:
    source = await (
        await tx.conn.execute(
            sql.SQL("""
            SELECT o.content, original.content, piece.start_offset,
                   ARRAY(SELECT ARRAY[r.payload->>'state_kind', r.payload->>'state_value']
                         FROM public.reservations r
                         WHERE r.outbox_id = o.outbox_id AND r.character_id = o.character_id
                           AND r.kind = 'self_anchor' AND r.status = 'reserved')
            FROM public.outbox o {draft_join}
            WHERE o.character_id = %s AND o.outbox_id = %s
            """).format(draft_join=_ANCHOR_DRAFT_JOIN),
            (tx.character_id, outbox_id),
        )
    ).fetchone()
    if source is None:
        return
    content, draft_text, piece_start, reserved = source
    anchors = (
        anchors_to_reserve(
            content,
            ((kind, value) for kind, value in reserved),
            draft_spans=message_anchor_spans(draft_text),
            piece_start=piece_start,
        )
        if piece_start is not None
        else ()
    )
    if reserved:
        await tx.conn.execute(
            """
            UPDATE public.reservations
            SET status = CASE WHEN %s @> jsonb_build_array(jsonb_build_object(
                'state_kind', payload->>'state_kind', 'state_value', payload->>'state_value'
            )) THEN 'committed' ELSE 'released' END
            WHERE character_id = %s AND outbox_id = %s
                AND kind = 'self_anchor' AND status = 'reserved'
            """,
            (
                Jsonb(
                    [{"state_kind": anchor.kind, "state_value": anchor.value} for anchor in anchors]
                ),
                tx.character_id,
                outbox_id,
            ),
        )
    block_id = await _store_anchors(tx.conn, tx.character_id, outbox_id, sent_at, anchors)
    if block_id is not None:
        await sync_block_summary(tx.conn, tx.character_id, block_id, tx.now)


async def backfill_anchors(
    conn: AsyncConnection[TupleRow],
    character_id: UUID,
    world_time: datetime,
    *,
    since: datetime | None = None,
) -> None:
    """Restore historical anchors from confirmed messages and corroborating facts."""
    rows = await (
        await conn.execute(
            sql.SQL("""
            SELECT o.outbox_id, m.content, original.content, piece.start_offset, m.sent_world_time,
                   ARRAY(SELECT f.text
                         FROM public.self_facts f JOIN public.reservations r
                             ON r.reservation_id = f.source_reservation_id
                         WHERE r.outbox_id = o.outbox_id AND f.character_id = m.character_id),
                   ARRAY(SELECT ARRAY[r.payload ->> 'state_kind', r.payload ->> 'state_value']
                         FROM public.reservations r
                         WHERE r.outbox_id = o.outbox_id AND r.character_id = m.character_id
                           AND r.kind = 'self_anchor' AND r.status = 'committed')
            FROM public.messages m JOIN public.outbox o ON m.outbox_id = o.outbox_id
            {draft_join}
            WHERE m.character_id = %s AND m.direction = 'outbound' AND o.status = 'sent'
              AND m.sent_world_time >= COALESCE(%s, '-infinity'::timestamptz)
              AND m.sent_world_time <= %s
              AND m.content = o.content AND piece.start_offset IS NOT NULL
            ORDER BY m.sent_world_time, m.message_id
            """).format(draft_join=_ANCHOR_DRAFT_JOIN),
            (character_id, since, world_time),
        )
    ).fetchall()
    blocks: set[UUID] = set()
    for outbox_id, content, draft_text, piece_start, at, facts, reserved in rows:
        annotated = {
            (anchor.kind, anchor.value) for fact in facts for anchor in message_anchors(fact)
        }
        annotated.update((kind, value) for kind, value in reserved)
        anchors = anchors_to_reserve(
            content,
            annotated,
            draft_spans=message_anchor_spans(draft_text),
            piece_start=piece_start,
        )
        block_id = await _store_anchors(conn, character_id, outbox_id, at, anchors)
        if block_id is not None:
            blocks.add(block_id)
    for block_id in blocks:
        await sync_block_summary(conn, character_id, block_id, world_time)


def anchors_to_reserve(
    content: str,
    annotated: Iterable[tuple[object, object]],
    *,
    draft_spans: tuple[tuple[OwnStateAnchor, int, int], ...] | None = None,
    piece_start: int = 0,
) -> tuple[OwnStateAnchor, ...]:
    if len(content) > MAX_MESSAGE_LENGTH:
        return ()
    selected = set(annotated)
    spans = message_anchor_spans(content) if draft_spans is None else draft_spans
    piece_end = piece_start + len(content)
    return tuple(
        dict.fromkeys(
            anchor
            for anchor, start, end in spans
            if piece_start <= start
            and end <= piece_end
            and (anchor.kind == "location" or (anchor.kind, anchor.value) in selected)
        )
    )
