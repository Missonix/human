"""Durable relationship scoring, delivery accounting and independent social alarms."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, fields, replace
from datetime import datetime, time, timedelta
from typing import TYPE_CHECKING, Literal
from uuid import UUID, uuid5

from psycopg import AsyncConnection, sql
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from human.body import BodyState
from human.config import SocialConfig
from human.core.clock import TZ
from human.core.ids import new_id
from human.memory.models import AudiencePolicy, SourceScene, VisibilityScope
from human.memory.privacy import SELF_AUDIENCE, is_visible_to
from human.memory.promises_logic import RelationshipTier
from human.social import CHAT_ALLOWED_SIGNAL_KINDS
from human.social.models import (
    FRIEND_OR_CLOSER,
    MAX_ACTIVE_IMPRINTS,
    NEGATIVE_STAGES,
    MoodState,
    RelationshipCard,
    RelationshipImprint,
    RelationshipStage,
    RomanticIntent,
    SignalKind,
    initial_relationship_for_npc,
    initial_relationship_for_tier,
    stage_to_m4_tier,
)
from human.social.mood import apply_relationship_mood, apply_world_event_mood, project_mood
from human.social.offense import (
    OFFENSE_SIGNAL_KINDS,
    OffenseCategory,
    OffenseSource,
    OffenseVerdict,
    offense_signal_kind,
)
from human.social.proactive import ProactiveCandidate, ProactiveSource, proactive_source_eligible
from human.social.scoring import (
    BusyNoticeMode,
    NeglectSettlement,
    RelationshipChange,
    RelationshipResult,
    apply_relationship_signal,
    decay_affection,
    recover_trust_ceiling,
    settle_inbound,
    settle_neglect_interval,
)
from human.social.scoring import (
    explain_relationship as render_relationship,
)

if TYPE_CHECKING:
    from human.store.chat import ChatTransaction
    from human.world.director import WorldEvent
    from human.world.schedule import PhoneAvailability

type Connection = AsyncConnection[TupleRow]
type ImpulseStatus = Literal["queued", "sent", "expired", "abandoned"]
type AlarmKind = Literal["daily_social_tick", "proactive_scan", "execute_unfriend"]

_IMPRINT_LIFETIME = timedelta(days=7)
_PROACTIVE_SCAN_INTERVAL = timedelta(hours=1)
_SYSTEM_SIGNALS = frozenset(
    {SignalKind.NEGLECT, SignalKind.AFFECTION_DECAY, SignalKind.TRUST_RECOVERY}
)
_HARM_SIGNALS = frozenset(
    {
        *OFFENSE_SIGNAL_KINDS,
        SignalKind.BOUNDARY_PUSH,
        SignalKind.BETRAYAL,
        SignalKind.PROMISE_BROKEN,
    }
)
_MAINTENANCE_SIGNALS = frozenset(
    {
        SignalKind.REMEMBERED_HER,
        SignalKind.COMPANIONSHIP,
        SignalKind.EMPATHY_SUPPORT,
        SignalKind.SHARED_EXPERIENCE,
        SignalKind.HUMOR_CLICK,
        SignalKind.PROMISE_FULFILLED,
    }
)
_CARD_FIELDS = tuple(field.name for field in fields(RelationshipCard))
_CARD_COLUMNS = sql.SQL(", ").join(map(sql.Identifier, _CARD_FIELDS))
_CARD_VALUES = sql.SQL(", ").join(sql.Placeholder() for _ in _CARD_FIELDS)
_CARD_UPDATES = sql.SQL(", ").join(
    sql.SQL("{} = %s").format(sql.Identifier(name)) for name in _CARD_FIELDS if name != "person_id"
)


@dataclass(frozen=True, slots=True)
class StoreSocialContext:
    conn: Connection
    character_id: UUID
    social: SocialConfig
    now: datetime


type SocialTransaction = StoreSocialContext | ChatTransaction


@dataclass(frozen=True, slots=True)
class ProactiveImpulse:
    id: UUID
    conversation_id: UUID
    person_id: UUID
    kind: ProactiveSource
    cue: str
    audience: AudiencePolicy
    status: ImpulseStatus


@dataclass(frozen=True, slots=True)
class SocialAlarm:
    key: str
    kind: AlarmKind
    person_id: UUID | None
    due: datetime


def _social(tx: SocialTransaction) -> SocialConfig:
    return tx.social if isinstance(tx, StoreSocialContext) else tx.config.runtime.social


def _audience(row: TupleRow) -> AudiencePolicy:
    return AudiencePolicy(VisibilityScope(row[0]), SourceScene(row[1]), tuple(row[2] or ()))


def _audience_values(audience: AudiencePolicy) -> tuple[str, str, list[UUID] | None]:
    return (
        audience.visibility_scope,
        audience.source_scene,
        list(audience.audience_person_ids) or None,
    )


async def _lock_character(conn: Connection, character_id: UUID) -> None:
    await conn.execute(
        "SELECT mode FROM public.character_state WHERE character_id = %s FOR UPDATE",
        (character_id,),
    )


async def current_relationship(
    tx: SocialTransaction, person_id: UUID | None
) -> RelationshipCard | None:
    if person_id is None:
        return None
    row = await (
        await tx.conn.execute(
            sql.SQL(
                "SELECT {} FROM public.relationships WHERE character_id = %s AND person_id = %s"
            ).format(_CARD_COLUMNS),
            (tx.character_id, person_id),
        )
    ).fetchone()
    return None if row is None else RelationshipCard(**dict(zip(_CARD_FIELDS, row, strict=True)))


async def _project_tier(conn: Connection, character_id: UUID, card: RelationshipCard) -> None:
    await conn.execute(
        "UPDATE public.people SET relationship_tier = %s WHERE character_id = %s AND person_id = %s",
        (stage_to_m4_tier(card.stage), character_id, card.person_id),
    )


async def ensure_relationship(
    conn: Connection,
    character_id: UUID,
    person_id: UUID,
    now: datetime,
    *,
    npc_key: str | None = None,
    existing_tier: RelationshipTier | None = None,
    config: SocialConfig | None = None,
) -> RelationshipCard:
    """Initialize once and keep the legacy tier in the same transaction."""
    policy = config if config is not None else SocialConfig()
    tx = StoreSocialContext(conn, character_id, policy, now)
    await _lock_character(conn, character_id)
    current = await current_relationship(tx, person_id)
    if current is not None:
        return current
    if npc_key is None and existing_tier is None:
        row = await (
            await conn.execute(
                """
                SELECT npc_key, relationship_tier FROM public.people
                WHERE character_id = %s AND person_id = %s
                """,
                (character_id, person_id),
            )
        ).fetchone()
        assert row is not None
        npc_key, existing_tier = row
    baseline = policy.neglect.initial_contact_hours
    card = (
        initial_relationship_for_npc(person_id, npc_key, baseline_contact_hours=baseline)
        if npc_key is not None
        else initial_relationship_for_tier(
            person_id, existing_tier or "stranger", baseline_contact_hours=baseline
        )
    )
    card = replace(card, last_neglect_checked_at=now)
    inserted = await conn.execute(
        sql.SQL(
            "INSERT INTO public.relationships (character_id, {}) VALUES (%s, {}) "
            "ON CONFLICT (character_id, person_id) DO NOTHING"
        ).format(_CARD_COLUMNS, _CARD_VALUES),
        (character_id, *(getattr(card, name) for name in _CARD_FIELDS)),
    )
    if inserted.rowcount == 1:
        await _project_tier(conn, character_id, card)
        return card
    current = await current_relationship(tx, person_id)
    assert current is not None
    return current


async def romantic_partner(conn: Connection, character_id: UUID) -> UUID | None:
    row = await (
        await conn.execute(
            """
            SELECT person_id FROM public.relationships
            WHERE character_id = %s AND stage IN ('romantic_ambiguous', 'dating')
            """,
            (character_id,),
        )
    ).fetchone()
    return None if row is None else UUID(str(row[0]))


async def _persist_card(
    tx: SocialTransaction, before: RelationshipCard, after: RelationshipCard
) -> None:
    if before == after:
        return
    await tx.conn.execute(
        sql.SQL(
            "UPDATE public.relationships SET {} WHERE character_id = %s AND person_id = %s"
        ).format(_CARD_UPDATES),
        (
            *(getattr(after, name) for name in _CARD_FIELDS if name != "person_id"),
            tx.character_id,
            after.person_id,
        ),
    )
    if before.stage == after.stage:
        return
    await _project_tier(tx.conn, tx.character_id, after)
    if after.stage in NEGATIVE_STAGES:
        await _close_relationship_work(tx, after)
    if after.stage == RelationshipStage.BLOCKED and after.pending_unfriend_at is not None:
        await _schedule_alarm(tx, "execute_unfriend", after.pending_unfriend_at, after.person_id)


async def _close_relationship_work(tx: SocialTransaction, card: RelationshipCard) -> None:
    """Revoke planned work and leave active delivery claims available to reconciliation."""
    blocked = card.stage == RelationshipStage.BLOCKED
    promises = await (
        await tx.conn.execute(
            """
            UPDATE public.promises p
            SET status = CASE WHEN kind = 'care' THEN 'skipped' ELSE 'cancelled' END,
                asking_outbox_id = NULL, asking_run_seq = NULL
            WHERE p.character_id = %s AND p.person_id = %s AND (p.kind = 'care' OR %s)
                AND (p.status = 'pending' OR (p.status = 'asking' AND EXISTS (
                    SELECT FROM public.outbox o
                    WHERE o.outbox_id = p.asking_outbox_id AND o.status = 'planned'
                )))
            RETURNING promise_id
            """,
            (tx.character_id, card.person_id, blocked),
        )
    ).fetchall()
    promise_ids = [person_promise_id for (person_promise_id,) in promises]
    await tx.conn.execute(
        """
        UPDATE public.mailbox
        SET status = 'superseded'
        WHERE character_id = %s AND kind = 'promise_due' AND status = 'pending'
            AND split_part(ref, ':', 1) = ANY(%s)
        """,
        (tx.character_id, [str(promise_id) for promise_id in promise_ids]),
    )
    cancelled = await (
        await tx.conn.execute(
            """
            UPDATE public.outbox o SET status = 'cancelled'
            FROM public.conversations c
            WHERE o.character_id = %s AND o.status = 'planned'
                AND c.character_id = o.character_id AND c.conversation_id = o.conversation_id
                AND ((%s AND c.kind = 'private' AND c.peer_person_id = %s)
                    OR o.fulfills_promise_id = ANY(%s))
            RETURNING o.outbox_id, o.batch_id
            """,
            (tx.character_id, blocked, card.person_id, promise_ids),
        )
    ).fetchall()
    if cancelled:
        await tx.conn.execute(
            """
            UPDATE public.reservations SET status = 'released'
            WHERE character_id = %s AND outbox_id = ANY(%s) AND status = 'reserved'
            """,
            (tx.character_id, [outbox_id for outbox_id, _ in cancelled]),
        )
        await tx.conn.execute(
            """
            UPDATE public.batches b SET status = 'cancelled'
            WHERE b.character_id = %s AND b.batch_id = ANY(%s)
                AND NOT EXISTS (
                    SELECT FROM public.outbox o WHERE o.batch_id = b.batch_id AND o.status = 'planned'
                )
            """,
            (tx.character_id, list({batch_id for _, batch_id in cancelled})),
        )
    if blocked:
        await _seal_private_rooms(tx, card.person_id)


async def _seal_private_rooms(tx: SocialTransaction, person_id: UUID) -> None:
    rooms = await (
        await tx.conn.execute(
            """
            SELECT conversation_id FROM public.conversations
            WHERE character_id = %s AND kind = 'private' AND peer_person_id = %s
            """,
            (tx.character_id, person_id),
        )
    ).fetchall()
    if not rooms:
        return
    room_ids = [room_id for (room_id,) in rooms]
    await tx.conn.execute(
        """
        UPDATE public.mailbox SET status = 'superseded'
        WHERE character_id = %s AND conversation_id = ANY(%s)
            AND status = 'pending' AND kind <> 'reconcile'
        """,
        (tx.character_id, room_ids),
    )
    await tx.conn.execute(
        """
        UPDATE public.thoughts
        SET status = 'discarded', waiting_job_id = NULL, finished_world_time = %s
        WHERE character_id = %s AND conversation_id = ANY(%s)
            AND status IN ('queued', 'waiting_world')
        """,
        (tx.now, tx.character_id, room_ids),
    )
    jobs = await (
        await tx.conn.execute(
            """
            UPDATE public.social_jobs
            SET status = 'applied', finished_world_time = %s, applied_world_time = %s
            WHERE character_id = %s AND conversation_id = ANY(%s) AND status IN ('queued', 'running')
            RETURNING message_id
            """,
            (tx.now, tx.now, tx.character_id, room_ids),
        )
    ).fetchall()
    if jobs:
        await tx.conn.execute(
            """
            INSERT INTO public.message_offense_verdicts (
                character_id, message_id, person_id, category, source, reason, decided_world_time
            )
            SELECT %s, message_id, %s, 'none', 'rule', 'relationship_blocked', %s
            FROM unnest(%s::uuid[]) AS message_id
            ON CONFLICT DO NOTHING
            """,
            (tx.character_id, person_id, tx.now, [message_id for (message_id,) in jobs]),
        )
    impulses = await (
        await tx.conn.execute(
            """
            SELECT impulse_id FROM public.proactive_impulses
            WHERE character_id = %s AND conversation_id = ANY(%s) AND status = 'queued'
            """,
            (tx.character_id, room_ids),
        )
    ).fetchall()
    for (impulse_id,) in impulses:
        await mark_impulse(tx, impulse_id, "expired")


async def _latest_mood(tx: SocialTransaction, at: datetime | None = None) -> MoodState:
    row = await (
        await tx.conn.execute(
            """
            SELECT valence, calmness, energy, updated_at, reason,
                   visibility_scope, source_scene, audience_person_ids
            FROM public.character_mood_states
            WHERE character_id = %s AND (%s::timestamptz IS NULL OR updated_at <= %s)
            ORDER BY updated_at DESC, mood_seq DESC LIMIT 1
            """,
            (tx.character_id, at, at),
        )
    ).fetchone()
    if row is None:
        return MoodState()
    valence, calmness, energy, updated_at, reason = row[:5]
    return MoodState(valence, calmness, energy, updated_at, _audience(row[5:]), reason)


async def _mood_body(tx: SocialTransaction, at: datetime) -> BodyState:
    row = await (
        await tx.conn.execute(
            """
            SELECT data FROM public.body_states
            WHERE character_id = %s AND effective_at <= %s
            ORDER BY effective_at DESC LIMIT 1
            """,
            (tx.character_id, at),
        )
    ).fetchone()
    if row is None:
        return BodyState(last_meal_at=at)
    if isinstance(tx, StoreSocialContext):
        return BodyState.model_validate(row[0])
    from human.store.world import body_at

    return await body_at(tx.conn, tx.character_id, tx.config.character_pack, at)


async def current_mood(tx: SocialTransaction) -> MoodState:
    return project_mood(
        await _latest_mood(tx, tx.now), await _mood_body(tx, tx.now), tx.now, _social(tx)
    )


async def seed_mood(conn: Connection, character_id: UUID, now: datetime) -> None:
    await _lock_character(conn, character_id)
    await conn.execute(
        """
        INSERT INTO public.character_mood_states (
            character_id, updated_at, valence, calmness, energy, visibility_scope, source_scene
        )
        SELECT %s, %s, 0, 0, 0, 'self', 'self'
        WHERE NOT EXISTS (SELECT FROM public.character_mood_states WHERE character_id = %s)
        """,
        (character_id, now, character_id),
    )


async def _persist_mood(tx: SocialTransaction, mood: MoodState) -> None:
    await tx.conn.execute(
        """
        INSERT INTO public.character_mood_states (
            character_id, updated_at, valence, calmness, energy, visibility_scope,
            source_scene, audience_person_ids, reason
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            tx.character_id,
            mood.updated_at,
            mood.valence,
            mood.calmness,
            mood.energy,
            *_audience_values(mood.audience),
            mood.reason,
        ),
    )


async def apply_event_mood(
    tx: SocialTransaction, event: WorldEvent, audience: AudiencePolicy
) -> None:
    await _lock_character(tx.conn, tx.character_id)
    current = await _latest_mood(tx)
    at = max(event.at, current.updated_at or event.at)
    timed_event = event if event.at == at else event.model_copy(update={"at": at})
    mood = apply_world_event_mood(
        current, timed_event, await _mood_body(tx, at), _social(tx), audience=audience
    )
    await _persist_mood(tx, mood)


async def _apply_signal_mood(
    tx: SocialTransaction, change: RelationshipChange, audience: AudiencePolicy, reason: str
) -> None:
    current = await _latest_mood(tx)
    at = max(change.applied_world_time, current.updated_at or change.applied_world_time)
    mood = apply_relationship_mood(
        current,
        change.kind,
        await _mood_body(tx, at),
        at,
        _social(tx),
        audience=audience,
        reason=reason,
        weight=change.weight,
    )
    await _persist_mood(tx, mood)


async def read_imprints(
    tx: SocialTransaction, person_id: UUID | None
) -> tuple[RelationshipImprint, ...]:
    if person_id is None:
        return ()
    rows = await (
        await tx.conn.execute(
            """
            SELECT text, created_at, expires_at, visibility_scope, source_scene, audience_person_ids
            FROM public.relationship_imprints
            WHERE character_id = %s AND person_id = %s AND created_at <= %s AND expires_at > %s
            ORDER BY created_at DESC, imprint_id DESC LIMIT %s
            """,
            (tx.character_id, person_id, tx.now, tx.now, MAX_ACTIVE_IMPRINTS),
        )
    ).fetchall()
    return tuple(RelationshipImprint(row[0], _audience(row[3:]), row[1], row[2]) for row in rows)


async def _write_imprint(
    tx: SocialTransaction, change: RelationshipChange, audience: AudiencePolicy, text: str
) -> None:
    if change.stage_before == change.stage_after and (
        abs(change.delta_affection) < 4 and change.kind not in OFFENSE_SIGNAL_KINDS
    ):
        return
    at = change.applied_world_time
    await tx.conn.execute(
        """
        INSERT INTO public.relationship_imprints (
            imprint_id, character_id, person_id, text, created_at, expires_at,
            visibility_scope, source_scene, audience_person_ids
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            new_id(),
            tx.character_id,
            change.person_id,
            text,
            at,
            at + _IMPRINT_LIFETIME,
            *_audience_values(audience),
        ),
    )
    active_at = max(tx.now, at)
    await tx.conn.execute(
        """
        DELETE FROM public.relationship_imprints
        WHERE imprint_id IN (
            SELECT imprint_id FROM public.relationship_imprints
            WHERE character_id = %s AND person_id = %s AND created_at <= %s AND expires_at > %s
            ORDER BY created_at DESC, imprint_id DESC OFFSET %s
        )
        """,
        (tx.character_id, change.person_id, active_at, active_at, MAX_ACTIVE_IMPRINTS),
    )


async def _ledger(
    tx: SocialTransaction, person_id: UUID, *, since: datetime | None = None
) -> tuple[tuple[RelationshipChange, str, UUID, datetime], ...]:
    rows = await (
        await tx.conn.execute(
            """
            SELECT signal_kind, applied_world_time, delta_familiarity, delta_affection, delta_trust,
                   delta_trust_ceiling, stage_before, stage_after, reason, weight,
                   source_kind, source_id, observed_world_time
            FROM public.memory_relationship_signals
            WHERE character_id = %s AND person_id = %s AND applied_world_time IS NOT NULL
                AND (%s::timestamptz IS NULL OR applied_world_time >= %s)
            ORDER BY applied_world_time, application_seq
            """,
            (tx.character_id, person_id, since, since),
        )
    ).fetchall()
    return tuple(
        (
            RelationshipChange(
                person_id,
                SignalKind(kind),
                at,
                fam,
                aff,
                trust,
                ceiling,
                RelationshipStage(before),
                RelationshipStage(after),
                reason,
                weight,
            ),
            source_kind,
            source_id,
            observed_at,
        )
        for (
            kind,
            at,
            fam,
            aff,
            trust,
            ceiling,
            before,
            after,
            reason,
            weight,
            source_kind,
            source_id,
            observed_at,
        ) in rows
    )


async def _history(
    tx: SocialTransaction, person_id: UUID, *, since: datetime | None = None
) -> tuple[RelationshipChange, ...]:
    return tuple(change for change, *_ in await _ledger(tx, person_id, since=since))


async def explain_relationship(tx: SocialTransaction, person_id: UUID) -> tuple[str, ...]:
    ledger = await _ledger(tx, person_id)
    rendered = render_relationship(change for change, *_ in ledger)
    return tuple(
        f"{line} [{kind} {source_id} · 发生于 {observed_at.astimezone(TZ).isoformat()} · 权重 {change.weight:g}]"
        for line, (change, kind, source_id, observed_at) in zip(rendered, ledger, strict=True)
    )


async def _admit_signal(
    tx: SocialTransaction,
    person_id: UUID,
    kind: SignalKind,
    source_kind: str,
    source_id: UUID,
    observed_at: datetime,
    payload: dict[str, object] | None = None,
) -> bool:
    row = await (
        await tx.conn.execute(
            """
            INSERT INTO public.memory_relationship_signals (
                character_id, person_id, signal_kind, source_kind, source_id,
                observed_world_time, payload
            ) VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT DO NOTHING RETURNING 1
            """,
            (
                tx.character_id,
                person_id,
                kind,
                source_kind,
                source_id,
                observed_at,
                Jsonb(payload or {}),
            ),
        )
    ).fetchone()
    return row is not None


async def _write_change(
    tx: SocialTransaction, change: RelationshipChange, source_kind: str, source_id: UUID
) -> None:
    await tx.conn.execute(
        """
        UPDATE public.memory_relationship_signals
        SET applied_world_time = %s, delta_familiarity = %s, delta_affection = %s, delta_trust = %s,
            delta_trust_ceiling = %s, stage_before = %s, stage_after = %s, reason = %s, weight = %s
        WHERE character_id = %s AND person_id = %s AND signal_kind = %s
            AND source_kind = %s AND source_id = %s
        """,
        (
            change.applied_world_time,
            change.delta_familiarity,
            change.delta_affection,
            change.delta_trust,
            change.delta_trust_ceiling,
            change.stage_before,
            change.stage_after,
            change.reason,
            change.weight,
            tx.character_id,
            change.person_id,
            change.kind,
            source_kind,
            source_id,
        ),
    )


async def _persist_result(
    tx: SocialTransaction,
    before: RelationshipCard,
    result: RelationshipResult,
    source_kind: str,
    source_id: UUID,
    audience: AudiencePolicy,
    reason: str | None = None,
) -> None:
    await _persist_card(tx, before, result.card)
    if result.change is None:
        return
    change = result.change
    await _write_change(tx, change, source_kind, source_id)
    if change.kind in {SignalKind.AFFECTION_DECAY, SignalKind.TRUST_RECOVERY}:
        return
    text = (reason or change.reason).strip() or change.kind.value
    await _apply_signal_mood(tx, change, audience, text)
    await _write_imprint(tx, change, audience, text)


async def _praise_totals(
    tx: SocialTransaction,
    person_id: UUID,
    at: datetime,
) -> tuple[int, float]:
    row = await (
        await tx.conn.execute(
            """
            SELECT count(*) FILTER (WHERE applied_world_time > %s AND applied_world_time <= %s),
                   COALESCE(sum(GREATEST(delta_affection, 0)), 0)
            FROM public.memory_relationship_signals
            WHERE character_id = %s AND person_id = %s AND signal_kind = 'praise_flattery'
                AND applied_world_time IS NOT NULL
            """,
            (at - timedelta(days=_social(tx).flattery.window_days), at, tx.character_id, person_id),
        )
    ).fetchone()
    assert row is not None
    return int(row[0]), float(row[1])


async def _ensure_card(tx: SocialTransaction, person_id: UUID) -> RelationshipCard:
    return await ensure_relationship(
        tx.conn, tx.character_id, person_id, tx.now, config=_social(tx)
    )


async def _apply_signal(
    tx: SocialTransaction,
    person_id: UUID,
    kind: SignalKind,
    source_kind: str,
    source_id: UUID,
    applied_at: datetime,
    *,
    event_time: datetime,
    audience: AudiencePolicy,
    romantic_intent: RomanticIntent = "none",
    reason: str | None = None,
    busy_until: datetime | None = None,
    busy_mode: BusyNoticeMode = "merge",
) -> bool:
    card = await _ensure_card(tx, person_id)
    if card.stage == RelationshipStage.BLOCKED:
        return False
    if (
        kind == SignalKind.BUSY_NOTICE
        and busy_mode != "clear"
        and (busy_until is None or busy_until <= applied_at)
    ):
        return False
    if not await _admit_signal(
        tx,
        person_id,
        kind,
        source_kind,
        source_id,
        event_time,
        {"romantic_intent": romantic_intent, "source_reason": reason},
    ):
        return False
    if kind == SignalKind.BUSY_NOTICE:
        card = await _settle_elapsed(tx, card, applied_at)
    config = _social(tx)
    recent, lifetime = (
        await _praise_totals(tx, person_id, applied_at)
        if kind == SignalKind.PRAISE_FLATTERY
        else (0, 0.0)
    )
    history = (
        await _history(
            tx, person_id, since=applied_at - timedelta(days=config.offense.cold_window_days)
        )
        if kind in _HARM_SIGNALS
        else await _history(tx, person_id)
        if card.stage == RelationshipStage.COLD and kind in _MAINTENANCE_SIGNALS
        else ()
    )
    result = apply_relationship_signal(
        card,
        kind,
        applied_at,
        config,
        event_time=event_time,
        history=history,
        recent_praise_count=recent,
        lifetime_praise_affection=lifetime,
        romantic_intent=romantic_intent,
        romantic_slot_person_id=await romantic_partner(tx.conn, tx.character_id),
        busy_until=busy_until,
        busy_mode=busy_mode,
        reason=reason,
    )
    await _persist_result(tx, card, result, source_kind, source_id, audience, reason)
    return result.change is not None


async def apply_npc_interaction(
    tx: SocialTransaction,
    npc_person_id: UUID,
    signal_kind: SignalKind,
    source_kind: str,
    source_id: UUID,
    now: datetime,
    *,
    event_time: datetime | None = None,
    romantic_intent: RomanticIntent = "none",
    reason: str | None = None,
    audience: AudiencePolicy = SELF_AUDIENCE,
) -> bool:
    """Use the same ledger and exclusive relationship slot as private chat."""
    if signal_kind in OFFENSE_SIGNAL_KINDS | _SYSTEM_SIGNALS:
        return False
    await _lock_character(tx.conn, tx.character_id)
    row = await (
        await tx.conn.execute(
            """
            SELECT 1 FROM public.people WHERE character_id = %s AND person_id = %s
                AND entity_kind = 'npc'
            """,
            (tx.character_id, npc_person_id),
        )
    ).fetchone()
    if row is None:
        return False
    return await _apply_signal(
        tx,
        npc_person_id,
        signal_kind,
        source_kind,
        source_id,
        now,
        event_time=now if event_time is None else event_time,
        audience=audience,
        romantic_intent=romantic_intent,
        reason=reason,
    )


async def _inbound_source(
    tx: SocialTransaction, conversation_id: UUID, message_id: UUID, *, require_visible: bool = True
) -> tuple[UUID, AudiencePolicy, datetime] | None:
    row = await (
        await tx.conn.execute(
            """
            SELECT m.sender_person_id, m.visibility_scope, m.source_scene, m.audience_person_ids,
                   m.sent_world_time
            FROM public.messages m JOIN public.conversations c USING (character_id, conversation_id)
            WHERE m.character_id = %s AND m.conversation_id = %s AND m.message_id = %s
                AND m.direction = 'inbound' AND c.kind = 'private'
                AND m.sender_person_id = c.peer_person_id
            """,
            (tx.character_id, conversation_id, message_id),
        )
    ).fetchone()
    if row is None:
        return None
    person_id = row[0]
    audience = _audience(row[1:4])
    if require_visible and not is_visible_to(audience, "private", frozenset({person_id})):
        return None
    return person_id, audience, row[4]


async def apply_message_signal(
    tx: SocialTransaction,
    conversation_id: UUID,
    source_id: UUID,
    signal_kind: SignalKind,
    allowed_source_ids: Collection[UUID],
    *,
    romantic_intent: RomanticIntent = "none",
    reason: str | None = None,
    busy_until: datetime | None = None,
    busy_mode: BusyNoticeMode = "merge",
) -> bool:
    """Apply only visible inbound evidence, with its persisted sender and audience."""
    if signal_kind not in CHAT_ALLOWED_SIGNAL_KINDS or source_id not in allowed_source_ids:
        return False
    await _lock_character(tx.conn, tx.character_id)
    source = await _inbound_source(tx, conversation_id, source_id)
    if source is None:
        return False
    person_id, audience, event_time = source
    return await _apply_signal(
        tx,
        person_id,
        signal_kind,
        "inbound_message",
        source_id,
        tx.now,
        event_time=event_time,
        audience=audience,
        romantic_intent=romantic_intent,
        reason=reason,
        busy_until=busy_until,
        busy_mode=busy_mode,
    )


async def apply_offense_verdict(
    tx: SocialTransaction, job_id: UUID, verdict: OffenseVerdict
) -> None:
    await _lock_character(tx.conn, tx.character_id)
    job = await (
        await tx.conn.execute(
            """
            SELECT conversation_id, message_id FROM public.social_jobs
            WHERE character_id = %s AND job_id = %s AND status = 'running'
            """,
            (tx.character_id, job_id),
        )
    ).fetchone()
    if job is None:
        return
    conversation_id, message_id = job
    source = await _inbound_source(tx, conversation_id, message_id, require_visible=False)
    if source is not None:
        person_id, audience, event_time = source
        if not is_visible_to(audience, "private", frozenset({person_id})):
            verdict = OffenseVerdict(
                OffenseCategory.NONE, OffenseSource.RULE, "rule_no_visible_text"
            )
        inserted = await (
            await tx.conn.execute(
                """
                INSERT INTO public.message_offense_verdicts (
                    character_id, message_id, person_id, category, source, reason, decided_world_time
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT DO NOTHING RETURNING 1
                """,
                (
                    tx.character_id,
                    message_id,
                    person_id,
                    verdict.category,
                    verdict.source,
                    verdict.reason,
                    tx.now,
                ),
            )
        ).fetchone()
        kind = offense_signal_kind(verdict)
        if inserted is not None and kind is not None:
            await _apply_signal(
                tx,
                person_id,
                kind,
                "inbound_message",
                message_id,
                tx.now,
                event_time=event_time,
                audience=audience,
                reason=verdict.reason,
            )
    await tx.conn.execute(
        """
        UPDATE public.social_jobs SET status = 'applied', finished_world_time = %s,
            applied_world_time = %s WHERE character_id = %s AND job_id = %s
        """,
        (tx.now, tx.now, tx.character_id, job_id),
    )


def _private_audience(person_id: UUID) -> AudiencePolicy:
    return AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (person_id,))


async def _settle_neglect(
    tx: SocialTransaction, card: RelationshipCard, settled: NeglectSettlement, start: datetime
) -> RelationshipCard:
    if settled.change is None:
        await _persist_card(tx, card, settled.card)
        return settled.card
    change = settled.change
    day = change.applied_world_time.astimezone(TZ).date()
    source_id = uuid5(tx.character_id, f"neglect:{card.person_id}:{day}:{start.isoformat()}")
    if not await _admit_signal(
        tx,
        card.person_id,
        SignalKind.NEGLECT,
        "neglect_window",
        source_id,
        change.applied_world_time,
    ):
        return card
    await _persist_result(
        tx, card, settled, "neglect_window", source_id, _private_audience(card.person_id)
    )
    return settled.card


def _neglect_start(card: RelationshipCard, at: datetime) -> datetime:
    return (
        card.last_neglect_checked_at or card.last_inbound_at or card.last_outbound_at or at
    ).astimezone(TZ)


async def _settle_elapsed(
    tx: SocialTransaction, card: RelationshipCard, at: datetime
) -> RelationshipCard:
    start = _neglect_start(card, at)
    settled = settle_neglect_interval(card, start, at, _social(tx))
    return await _settle_neglect(tx, card, settled, start)


async def record_inbound(
    tx: SocialTransaction,
    conversation_id: UUID,
    message_id: UUID,
    person_id: UUID,
    received_at: datetime,
) -> bool:
    """Settle prior silence and enqueue one check for a newly persisted private message."""
    card = await _ensure_card(tx, person_id)
    if card.stage == RelationshipStage.BLOCKED:
        return False
    await tx.conn.execute(
        """
        INSERT INTO public.social_jobs (
            job_id, character_id, kind, conversation_id, message_id, status,
            due_world_time, created_world_time
        ) VALUES (%s, %s, 'offense_check', %s, %s, 'queued', %s, %s)
        ON CONFLICT DO NOTHING
        """,
        (new_id(), tx.character_id, conversation_id, message_id, tx.now, tx.now),
    )
    settled = settle_inbound(card, received_at, _social(tx))
    updated = await _settle_neglect(tx, card, settled, _neglect_start(card, received_at))
    return updated.stage != RelationshipStage.BLOCKED


async def _apply_daily_result(
    tx: SocialTransaction, card: RelationshipCard, result: RelationshipResult, at: datetime
) -> RelationshipCard:
    change = result.change
    if change is None:
        return card
    day = at.astimezone(TZ).date()
    source_id = uuid5(tx.character_id, f"{change.kind}:{card.person_id}:{day}")
    if not await _admit_signal(tx, card.person_id, change.kind, "social_day", source_id, at):
        return card
    await _persist_result(
        tx, card, result, "social_day", source_id, _private_audience(card.person_id)
    )
    return result.card


async def daily_social_tick(tx: SocialTransaction, at: datetime) -> None:
    """Settle the completed local day, including its maintenance-only trust recovery."""
    await _lock_character(tx.conn, tx.character_id)
    rows = await (
        await tx.conn.execute(
            """
            SELECT person_id FROM public.relationships
            WHERE character_id = %s AND stage <> 'blocked' ORDER BY person_id
            """,
            (tx.character_id,),
        )
    ).fetchall()
    config = _social(tx)
    local = at.astimezone(TZ)
    day_start = datetime.combine(local.date() - timedelta(days=1), time.min, TZ)
    for (person_id,) in rows:
        card = await current_relationship(tx, person_id)
        assert card is not None
        # Catch-up alarms record their original due times. A newer interaction has
        # already settled the preceding silence and may have changed the stage.
        if card.last_neglect_checked_at is not None and card.last_neglect_checked_at > at:
            continue
        card = await _settle_elapsed(tx, card, at)
        card = await _apply_daily_result(tx, card, decay_affection(card, at, config), at)
        if card.betrayal_at is None:
            continue
        day_signals = tuple(
            change
            for change in await _history(tx, person_id, since=day_start)
            if change.applied_world_time < at
        )
        recovery = recover_trust_ceiling(
            card,
            at,
            config,
            had_positive_maintenance=any(
                change.kind in _MAINTENANCE_SIGNALS
                and max(change.delta_familiarity, change.delta_affection, change.delta_trust) > 0
                for change in day_signals
            ),
            had_new_harm=any(change.kind in _HARM_SIGNALS for change in day_signals),
        )
        await _apply_daily_result(tx, card, recovery, at)


async def read_impulse(tx: SocialTransaction, impulse_id: UUID | None) -> ProactiveImpulse | None:
    if impulse_id is None:
        return None
    row = await (
        await tx.conn.execute(
            """
            SELECT conversation_id, person_id, kind, cue, status, visibility_scope,
                   source_scene, audience_person_ids
            FROM public.proactive_impulses WHERE character_id = %s AND impulse_id = %s
            """,
            (tx.character_id, impulse_id),
        )
    ).fetchone()
    if row is None:
        return None
    conversation_id, person_id, kind, cue, status = row[:5]
    return ProactiveImpulse(
        impulse_id,
        conversation_id,
        person_id,
        ProactiveSource(kind),
        cue,
        _audience(row[5:]),
        status,
    )


async def queue_impulse(
    tx: SocialTransaction,
    conversation_id: UUID,
    person_id: UUID,
    candidate: ProactiveCandidate,
) -> UUID | None:
    await _lock_character(tx.conn, tx.character_id)
    card = await current_relationship(tx, person_id)
    if card is None or not proactive_source_eligible(candidate, card):
        return None
    impulse_id = new_id()
    row = await (
        await tx.conn.execute(
            """
            INSERT INTO public.proactive_impulses (
                impulse_id, character_id, conversation_id, person_id, kind, source_id,
                dedupe_key, cue, visibility_scope, source_scene, audience_person_ids,
                status, created_world_time
            )
            SELECT %s, character_id, conversation_id, peer_person_id, %s, %s, %s, %s,
                   %s, %s, %s, 'queued', %s
            FROM public.conversations
            WHERE character_id = %s AND conversation_id = %s AND peer_person_id = %s AND kind = 'private'
            ON CONFLICT DO NOTHING RETURNING impulse_id
            """,
            (
                impulse_id,
                candidate.source,
                candidate.source_id,
                f"{person_id}:{candidate.source}:{candidate.source_id}",
                candidate.cue,
                *_audience_values(candidate.audience),
                tx.now,
                tx.character_id,
                conversation_id,
                person_id,
            ),
        )
    ).fetchone()
    return impulse_id if row is not None else None


async def proactive_counts(tx: SocialTransaction, person_id: UUID) -> tuple[int, int]:
    """Count confirmed local-day sends and claims awaiting their first confirmation."""
    local = tx.now.astimezone(TZ)
    start = datetime.combine(local.date(), time.min, TZ)
    end = start + timedelta(days=1)
    row = await (
        await tx.conn.execute(
            """
            SELECT count(*) FILTER (WHERE i.person_id = %s), count(*)
            FROM public.proactive_impulses i
            WHERE i.character_id = %s AND (
                (i.status = 'sent' AND i.sent_world_time >= %s AND i.sent_world_time < %s)
                OR (i.status = 'queued' AND EXISTS (
                    SELECT FROM public.outbox o
                    WHERE o.character_id = i.character_id AND o.proactive_impulse_id = i.impulse_id
                        AND o.status IN ('sending', 'unverified')
                        AND o.send_started_world_time >= %s AND o.send_started_world_time < %s
                ))
            )
            """,
            (person_id, tx.character_id, start, end, start, end),
        )
    ).fetchone()
    assert row is not None
    return int(row[0]), int(row[1])


async def proactive_send_allowed(
    tx: SocialTransaction, impulse_id: UUID, phone_availability: PhoneAvailability | None
) -> bool:
    await _lock_character(tx.conn, tx.character_id)
    impulse = await read_impulse(tx, impulse_id)
    if (
        impulse is None
        or impulse.status != "queued"
        or phone_availability not in ("normal", "free")
    ):
        return False
    card = await current_relationship(tx, impulse.person_id)
    if card is None:
        return False
    candidate = ProactiveCandidate(
        impulse.person_id, impulse.kind, str(impulse.id), impulse.cue, impulse.audience
    )
    if not proactive_source_eligible(candidate, card):
        return False
    per_person, global_count = await proactive_counts(tx, impulse.person_id)
    limits = _social(tx).proactive
    if per_person >= limits.per_person_daily_limit or global_count >= limits.global_daily_limit:
        return False
    claimed = await (
        await tx.conn.execute(
            """
            SELECT 1 FROM public.outbox WHERE character_id = %s AND proactive_impulse_id = %s
                AND status IN ('sending', 'unverified') LIMIT 1
            """,
            (tx.character_id, impulse_id),
        )
    ).fetchone()
    return claimed is None


async def mark_impulse(
    tx: SocialTransaction,
    impulse_id: UUID | None,
    status: Literal["expired", "abandoned"],
) -> None:
    if impulse_id is None:
        return
    await _lock_character(tx.conn, tx.character_id)
    await tx.conn.execute(
        """
        UPDATE public.proactive_impulses i SET status = %s, finished_world_time = %s
        WHERE character_id = %s AND impulse_id = %s AND status = 'queued'
            AND NOT EXISTS (
                SELECT FROM public.outbox o
                WHERE o.character_id = i.character_id AND o.proactive_impulse_id = i.impulse_id
                    AND o.status IN ('sending', 'unverified')
            )
        """,
        (status, tx.now, tx.character_id, impulse_id),
    )


async def record_outbound(
    tx: SocialTransaction,
    person_id: UUID | None,
    sent_at: datetime,
    *,
    warns_dissatisfaction: bool = False,
    impulse_id: UUID | None = None,
) -> None:
    if person_id is None:
        return
    card = await _ensure_card(tx, person_id)
    first_proactive = False
    if impulse_id is not None:
        cursor = await tx.conn.execute(
            """
            UPDATE public.proactive_impulses
            SET status = 'sent', sent_world_time = %s, finished_world_time = %s
            WHERE character_id = %s AND impulse_id = %s AND person_id = %s AND status = 'queued'
            """,
            (sent_at, tx.now, tx.character_id, impulse_id, person_id),
        )
        first_proactive = cursor.rowcount == 1
    day = sent_at.astimezone(TZ).date()
    count, previous_day = card.proactive_today_count, card.proactive_day
    if first_proactive and (previous_day is None or day >= previous_day):
        count = count + 1 if previous_day == day else 1
        previous_day = day
    warning = card.dissatisfaction_warned_at
    if warns_dissatisfaction:
        reconciled = await (
            await tx.conn.execute(
                """
                SELECT 1 FROM public.memory_relationship_signals
                WHERE character_id = %s AND person_id = %s AND applied_world_time > %s
                    AND stage_after = ANY(%s) AND stage_before <> ALL(%s)
                LIMIT 1
                """,
                (
                    tx.character_id,
                    person_id,
                    sent_at,
                    list(FRIEND_OR_CLOSER),
                    list(FRIEND_OR_CLOSER),
                ),
            )
        ).fetchone()
        if reconciled is None:
            warning = max(warning or sent_at, sent_at)
    await _persist_card(
        tx,
        card,
        replace(
            card,
            last_outbound_at=max(card.last_outbound_at or sent_at, sent_at),
            dissatisfaction_warned_at=warning,
            proactive_today_count=count,
            proactive_day=previous_day,
            consecutive_unanswered=card.consecutive_unanswered
            + (
                first_proactive
                and (card.last_inbound_at is None or card.last_inbound_at <= sent_at)
            ),
        ),
    )


async def _schedule_alarm(
    tx: SocialTransaction, kind: AlarmKind, due: datetime, person_id: UUID | None = None
) -> None:
    key = f"{kind}:{person_id or ''}:{due.astimezone(TZ).isoformat()}"
    await tx.conn.execute(
        """
        INSERT INTO public.social_alarms (
            character_id, alarm_key, kind, person_id, due_world_time
        ) VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING
        """,
        (tx.character_id, key, kind, person_id, due),
    )


async def recover_social(tx: SocialTransaction) -> None:
    """Replay claimed checks and rebuild missing alarms from durable relationship state."""
    await _lock_character(tx.conn, tx.character_id)
    await tx.conn.execute(
        """
        UPDATE public.social_jobs SET status = 'queued'
        WHERE character_id = %s AND status = 'running'
        """,
        (tx.character_id,),
    )
    rows = await (
        await tx.conn.execute(
            """
            SELECT person_id, pending_unfriend_at FROM public.relationships
            WHERE character_id = %s AND pending_unfriend_at IS NOT NULL
            """,
            (tx.character_id,),
        )
    ).fetchall()
    for person_id, due in rows:
        await _schedule_alarm(tx, "execute_unfriend", due, person_id)
    local = tx.now.astimezone(TZ)
    daily_due = datetime.combine(local.date(), time.min, TZ)
    recurring: tuple[tuple[AlarmKind, datetime], ...] = (
        ("daily_social_tick", daily_due),
        ("proactive_scan", tx.now),
    )
    for kind, due in recurring:
        pending = await (
            await tx.conn.execute(
                """
                SELECT 1 FROM public.social_alarms
                WHERE character_id = %s AND kind = %s AND status = 'pending'
                LIMIT 1
                """,
                (tx.character_id, kind),
            )
        ).fetchone()
        if pending is None:
            await _schedule_alarm(tx, kind, due)


async def take_social_alarm(
    tx: SocialTransaction,
    *,
    include_proactive: bool = True,
) -> SocialAlarm | None:
    row = await (
        await tx.conn.execute(
            """
            SELECT alarm_key, kind, person_id, due_world_time
            FROM public.social_alarms
            WHERE character_id = %s AND status = 'pending' AND due_world_time <= %s
                AND (%s OR kind <> 'proactive_scan')
            ORDER BY due_world_time, alarm_key LIMIT 1
            """,
            (tx.character_id, tx.now, include_proactive),
        )
    ).fetchone()
    return None if row is None else SocialAlarm(*row)


async def finish_social_alarm(tx: SocialTransaction, alarm: SocialAlarm) -> None:
    updated = await tx.conn.execute(
        """
        UPDATE public.social_alarms SET status = 'done', completed_world_time = %s
        WHERE character_id = %s AND alarm_key = %s AND status = 'pending'
        """,
        (tx.now, tx.character_id, alarm.key),
    )
    if updated.rowcount == 0:
        return
    if alarm.kind == "daily_social_tick":
        await _schedule_alarm(tx, alarm.kind, alarm.due.astimezone(TZ) + timedelta(days=1))
    elif alarm.kind == "proactive_scan":
        await _schedule_alarm(tx, alarm.kind, tx.now + _PROACTIVE_SCAN_INTERVAL)


async def next_social_due(
    tx: SocialTransaction, *, include_jobs: bool = True, include_proactive: bool = True
) -> datetime | None:
    row = await (
        await tx.conn.execute(
            """
            SELECT min(due_world_time) FROM (
                SELECT a.due_world_time FROM public.social_alarms a
                WHERE a.character_id = %s AND a.status = 'pending'
                    AND (%s OR a.kind <> 'proactive_scan')
                UNION ALL
                SELECT j.due_world_time FROM public.social_jobs j
                WHERE %s AND j.character_id = %s AND j.status = 'queued'
                    AND NOT EXISTS (
                        SELECT FROM public.social_jobs r
                        WHERE r.character_id = j.character_id AND r.conversation_id = j.conversation_id
                            AND r.status = 'running'
                    )
            ) times
            """,
            (tx.character_id, include_proactive, include_jobs, tx.character_id),
        )
    ).fetchone()
    return None if row is None or row[0] is None else row[0]


async def cancel_pending_unfriend(tx: SocialTransaction, person_id: UUID) -> bool:
    await _lock_character(tx.conn, tx.character_id)
    updated = await tx.conn.execute(
        """
        UPDATE public.relationships SET pending_unfriend_at = NULL, unfriend_cancelled_at = %s
        WHERE character_id = %s AND person_id = %s AND pending_unfriend_at > %s
        """,
        (tx.now, tx.character_id, person_id, tx.now),
    )
    if updated.rowcount == 0:
        return False
    await tx.conn.execute(
        """
        UPDATE public.social_alarms SET status = 'cancelled', completed_world_time = %s
        WHERE character_id = %s AND person_id = %s AND kind = 'execute_unfriend' AND status = 'pending'
        """,
        (tx.now, tx.character_id, person_id),
    )
    return True


async def execute_unfriend(tx: SocialTransaction, person_id: UUID | None) -> bool:
    if person_id is None:
        return False
    await _lock_character(tx.conn, tx.character_id)
    updated = await tx.conn.execute(
        """
        UPDATE public.relationships SET unfriended_at = %s, pending_unfriend_at = NULL
        WHERE character_id = %s AND person_id = %s AND pending_unfriend_at <= %s
        """,
        (tx.now, tx.character_id, person_id, tx.now),
    )
    if updated.rowcount == 0:
        return False
    await tx.conn.execute(
        """
        INSERT INTO public.cli_sim_deliveries (
            character_id, self_account, channel_conversation_key, kind, delivered_world_time
        )
        SELECT character_id, self_account, channel_conversation_key, 'unfriend', %s
        FROM public.conversations
        WHERE character_id = %s AND peer_person_id = %s AND kind = 'private' AND channel = 'cli_sim'
        """,
        (tx.now, tx.character_id, person_id),
    )
    return True
