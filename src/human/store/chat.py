"""Transactions for private chat ingress, read state, and thought intents."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from random import Random
from typing import Literal
from uuid import UUID

from psycopg import AsyncConnection
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from human import startup
from human.body import phone_interval_factor
from human.channels.base import Conversation
from human.config import Config
from human.core.clock import Clock
from human.core.errors import DatabaseNotInitialized
from human.core.events import EventType
from human.core.ids import new_id, new_trace_id
from human.mind.chat import ChatLine, PromiseSnapshot
from human.persona import CharacterPack
from human.promises.store import advance_pending, get_pending, list_due
from human.runtime.schedule import character_phone_available_at
from human.store import world
from human.store.db import connect
from human.store.events import append_event

type Mode = Literal["normal", "paused"]
type Trigger = Literal["read", "later", "rethink", "promise"]
type MailKind = Literal[
    "read", "later", "rethink", "read_receipt", "reconcile", "thought_done", "promise_due"
]
type SkipReason = Literal["stale", "paused"]
_AWAITING_WORLD = "awaiting_world"


@dataclass(frozen=True, slots=True)
class Inbound:
    peer_name: str
    content: str
    channel_conversation_key: str | None = None
    account_key: str | None = None
    channel_seq: int | None = None
    sent_world_time: datetime | None = None
    channel: str = "cli_sim"
    self_account: str | None = None


@dataclass(frozen=True, slots=True)
class Room:
    id: UUID
    channel: Conversation
    display_name: str
    version: int
    read_watermark: int
    read_receipt: int


@dataclass(frozen=True, slots=True)
class Mail:
    id: UUID
    conversation_id: UUID
    kind: MailKind
    ref: str


@dataclass(frozen=True, slots=True)
class Work:
    kind: str
    id: UUID
    due: datetime


@dataclass(frozen=True, slots=True)
class Thought:
    id: UUID
    conversation_id: UUID
    trigger: Trigger
    trigger_ref: str
    version: int
    watermark: int
    read_at: datetime
    finished_at: datetime | None
    retries: int
    trace_id: str
    status: str
    result: dict[str, object] | None
    input_snapshot: dict[str, object] | None
    skip_reason: SkipReason | None


@dataclass(frozen=True, slots=True)
class ThoughtInput:
    thought: Thought
    peer_name: str
    history: tuple[ChatLine, ...]
    message_ids: tuple[UUID, ...]


async def read_character(config: Config, *, resume_thoughts: bool = False) -> tuple[UUID, datetime]:
    async with startup.check(config) as conn:
        character_id, _, progress, _ = await startup.character_state(conn, config.character)
        if resume_thoughts:
            progress, _ = await read_recovery_times(conn, character_id)
    return character_id, progress


async def read_recovery_times(
    conn: AsyncConnection[TupleRow], character_id: UUID
) -> tuple[datetime, datetime]:
    # A committed change or worker result can be ahead of the continuous watermark.
    row = await (
        await conn.execute(
            """
            SELECT GREATEST(s.life_progress_at, s.world_progress_at, s.world_committed_at,
                (SELECT max(finished_world_time) FROM public.thoughts WHERE character_id = s.character_id),
                (SELECT max(finished_world_time) FROM public.world_jobs WHERE character_id = s.character_id),
                (SELECT max(applied_world_time) FROM public.world_jobs WHERE character_id = s.character_id)),
                s.world_progress_at
            FROM public.character_state s WHERE s.character_id = %s
            """,
            (character_id,),
        )
    ).fetchone()
    if row is None or row[1] is None:
        raise DatabaseNotInitialized("请先运行 humanctl world init 初始化世界。")
    floor: datetime = row[0]
    progress: datetime = row[1]
    return floor, progress


@dataclass(slots=True)
class ChatTransaction:
    conn: AsyncConnection[TupleRow]
    character_id: UUID
    config: Config
    now: datetime
    mode: str

    async def advance_progress(self, at: datetime | None = None) -> None:
        await self.conn.execute(
            """
            UPDATE public.character_state
            SET life_progress_at = GREATEST(life_progress_at, %s)
            WHERE character_id = %s
            """,
            (max(self.now, at) if at is not None else self.now, self.character_id),
        )

    async def event(self, event_type: EventType, **payload: object) -> None:
        await append_event(
            self.conn,
            character_id=self.character_id,
            event_type=event_type,
            world_time=self.now,
            actor="life",
            payload=payload,
        )

    async def room(self, room_id: UUID) -> Room:
        row = await (
            await self.conn.execute(
                """
                SELECT c.channel, c.self_account, c.channel_conversation_key, p.display_name,
                       c.version, c.read_watermark_seq, c.read_receipt_sent_seq
                FROM public.conversations c
                JOIN public.people p ON p.person_id = c.peer_person_id
                WHERE c.character_id = %s AND c.conversation_id = %s
                FOR UPDATE OF c
                """,
                (self.character_id, room_id),
            )
        ).fetchone()
        assert row is not None
        return Room(room_id, Conversation(self.character_id, *row[:3]), *row[3:])

    async def schedule(
        self, room_id: UUID, kind: MailKind, ref: str, due: datetime | None = None
    ) -> None:
        await self.conn.execute(
            """
            INSERT INTO public.mailbox
                (mailbox_id, character_id, conversation_id, kind, ref, due_world_time, status)
            VALUES (%s, %s, %s, %s, %s, %s, 'pending')
            ON CONFLICT DO NOTHING
            """,
            (new_id(), self.character_id, room_id, kind, ref, due or self.now),
        )

    async def mail(self, item_id: UUID) -> Mail:
        row = await (
            await self.conn.execute(
                """
                SELECT conversation_id, kind, ref FROM public.mailbox
                WHERE character_id = %s AND mailbox_id = %s
                """,
                (self.character_id, item_id),
            )
        ).fetchone()
        assert row is not None
        return Mail(item_id, *row)

    async def finish_mail(self, item: Mail, *, superseded: bool = False) -> None:
        await self.conn.execute(
            "UPDATE public.mailbox SET status = %s WHERE mailbox_id = %s",
            ("superseded" if superseded else "done", item.id),
        )
        await self.advance_progress()

    async def defer_mail(self, item: Mail, until: datetime) -> None:
        await self.conn.execute(
            "UPDATE public.mailbox SET due_world_time = %s WHERE mailbox_id = %s",
            (until, item.id),
        )
        await self.advance_progress()

    async def change_mode(self, mode: Mode, rng: Random) -> None:
        from human.store.chat_outbox import cancel_open_batches

        old_mode = self.mode
        await self.conn.execute(
            "UPDATE public.character_state SET mode = %s WHERE character_id = %s",
            (mode, self.character_id),
        )
        if old_mode != mode:
            if mode == "paused":
                await cancel_open_batches(self, reason="pause")
                await self._pause_thoughts()
            else:
                await self._reschedule_reads(rng)
        await self.event(EventType.MODE_CHANGED, previous=old_mode, mode=mode)
        await self.advance_progress()

    async def _pause_thoughts(self) -> None:
        await self.conn.execute(
            """
            UPDATE public.thoughts
            SET result = COALESCE(result, '{}'::jsonb) || '{"was_paused": true}'::jsonb
            WHERE character_id = %s AND status IN ('queued', 'waiting_world', 'running', 'done')
              AND decision_id IS NULL
            """,
            (self.character_id,),
        )
        # These rounds have no chat worker or outbox that could settle them after pause.
        waiters = await (
            await self.conn.execute(
                """
                UPDATE public.thoughts
                SET status = 'discarded', skip_reason = 'paused', waiting_job_id = NULL,
                    finished_world_time = %s
                WHERE character_id = %s AND status = 'waiting_world' AND trigger_kind = 'promise'
                  AND decision_id IS NULL
                RETURNING conversation_id, trigger_ref
                """,
                (self.now, self.character_id),
            )
        ).fetchall()
        for conversation_id, ref in waiters:
            await advance_pending(self, conversation_id, ref, "pause")

    async def _reschedule_reads(self, rng: Random) -> None:
        rows = await (
            await self.conn.execute(
                """
                SELECT m.mailbox_id, c.version, max(i.received_world_time)
                FROM public.mailbox m
                JOIN public.conversations c ON c.conversation_id = m.conversation_id
                JOIN public.messages i ON i.conversation_id = m.conversation_id
                    AND i.direction = 'inbound'
                WHERE m.character_id = %s AND m.status = 'pending' AND m.kind = 'read'
                GROUP BY m.mailbox_id, m.mailbox_seq, c.version ORDER BY m.mailbox_seq
                """,
                (self.character_id,),
            )
        ).fetchall()
        for mail_id, version, received_at in rows:
            due = await _next_read_time(self, received_at, rng)
            await self.conn.execute(
                "UPDATE public.mailbox SET due_world_time = %s, ref = %s WHERE mailbox_id = %s",
                (
                    self.now if due is None else due,
                    _AWAITING_WORLD if due is None else str(version),
                    mail_id,
                ),
            )


@dataclass(frozen=True, slots=True)
class ChatStore:
    config: Config
    character_id: UUID

    @asynccontextmanager
    async def transaction(
        self, clock: Clock, reason: str, *, use_persisted_time: bool = False
    ) -> AsyncIterator[ChatTransaction]:
        with clock.no_park(reason):
            async with connect(self.config) as conn, conn.transaction():
                row = await (
                    await conn.execute(
                        """
                        SELECT mode, life_progress_at
                        FROM public.character_state WHERE character_id = %s FOR UPDATE
                        """,
                        (self.character_id,),
                    )
                ).fetchone()
                assert row is not None
                mode, progress = row
                now = progress if use_persisted_time else clock.now()
                yield ChatTransaction(conn, self.character_id, self.config, now, mode)


def _phone_available_at(
    block: world.ActiveBlock | None, at: datetime, pack: CharacterPack
) -> datetime:
    if block is None:
        return character_phone_available_at(at, pack)
    if not block.provisional and block.block.phone_availability == "unavailable":
        return block.block.end_at
    return at


async def _next_read_time(
    tx: ChatTransaction, received_at: datetime, rng: Random
) -> datetime | None:
    settings = tx.config.runtime
    pack = tx.config.character_pack
    block = await world.active_schedule_block(tx.conn, tx.character_id, tx.now)
    quiet_until = received_at + timedelta(seconds=settings.read_quiet_seconds)
    if block is None or block.provisional:
        # A wake job can still be covering an earlier day. Recompute once this day is ready.
        return None
    available_at = _phone_available_at(block, tx.now, pack)
    if available_at > tx.now:
        return max(available_at, quiet_until)
    interval = (
        settings.class_glance_seconds
        if block.block.phone_availability == "brief"
        else settings.free_glance_seconds
    )
    body = await world.body_at(tx.conn, tx.character_id, pack, tx.now)
    glance = tx.now + timedelta(
        seconds=rng.uniform(interval.minimum, interval.maximum) * phone_interval_factor(body)
    )
    due = max(glance, quiet_until)
    upcoming = await world.active_schedule_block(tx.conn, tx.character_id, due)
    return _phone_available_at(upcoming, due, pack)


async def _inbound_room(tx: ChatTransaction, item: Inbound) -> Room:
    key = item.channel_conversation_key or item.peer_name
    self_account = tx.config.character if item.self_account is None else item.self_account
    current = await (
        await tx.conn.execute(
            """
            SELECT conversation_id FROM public.conversations
            WHERE character_id = %s AND channel = %s AND self_account = %s
              AND channel_conversation_key = %s
            """,
            (tx.character_id, item.channel, self_account, key),
        )
    ).fetchone()
    if current is not None:
        return await tx.room(current[0])

    account_key = item.account_key or item.peer_name
    account = await (
        await tx.conn.execute(
            """
            SELECT person_id FROM public.accounts
            WHERE character_id = %s AND channel = %s AND account_key = %s
            """,
            (tx.character_id, item.channel, account_key),
        )
    ).fetchone()
    if account is None:
        person_id = new_id()
        await tx.conn.execute(
            "INSERT INTO public.people (person_id, character_id, display_name) VALUES (%s, %s, %s)",
            (person_id, tx.character_id, item.peer_name),
        )
        await tx.conn.execute(
            """
            INSERT INTO public.accounts (account_id, character_id, person_id, channel, account_key)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (new_id(), tx.character_id, person_id, item.channel, account_key),
        )
    else:
        person_id = account[0]

    room_id = new_id()
    await tx.conn.execute(
        """
        INSERT INTO public.conversations (
            conversation_id, character_id, channel, self_account, channel_conversation_key,
            kind, peer_person_id
        ) VALUES (%s, %s, %s, %s, %s, 'private', %s)
        """,
        (room_id, tx.character_id, item.channel, self_account, key, person_id),
    )
    return await tx.room(room_id)


async def save_inbound(tx: ChatTransaction, item: Inbound, rng: Random) -> bool:
    room = await _inbound_room(tx, item)
    channel_seq = item.channel_seq
    if channel_seq is None:
        row = await (
            await tx.conn.execute(
                """
                SELECT coalesce(max(channel_seq), 0) + 1
                FROM public.messages WHERE conversation_id = %s
                """,
                (room.id,),
            )
        ).fetchone()
        assert row is not None
        channel_seq = row[0]
    inserted = await tx.conn.execute(
        """
        INSERT INTO public.messages (
            message_id, character_id, conversation_id, direction, channel_seq, content,
            sent_world_time, received_world_time
        ) VALUES (%s, %s, %s, 'inbound', %s, %s, %s, %s)
        ON CONFLICT (conversation_id, channel_seq) DO NOTHING
        """,
        (
            new_id(),
            tx.character_id,
            room.id,
            channel_seq,
            item.content,
            item.sent_world_time or tx.now,
            tx.now,
        ),
    )
    if not inserted.rowcount:
        return False
    await tx.conn.execute(
        "UPDATE public.conversations SET version = version + 1 WHERE conversation_id = %s",
        (room.id,),
    )
    await tx.conn.execute(
        """
        UPDATE public.mailbox SET status = 'superseded'
        WHERE conversation_id = %s AND kind = 'read' AND status = 'pending'
        """,
        (room.id,),
    )
    due = await _next_read_time(tx, tx.now, rng)
    await tx.schedule(
        room.id,
        "read",
        _AWAITING_WORLD if due is None else str(room.version + 1),
        due,
    )
    await tx.advance_progress()
    return True


async def next_work(
    tx: ChatTransaction, *, world_ready: bool, thought_slot_available: bool
) -> Work | None:
    if tx.mode != "normal":
        return None
    row = await (
        await tx.conn.execute(
            """
            WITH oldest_batches AS (
                SELECT DISTINCT ON (conversation_id) batch_id
                FROM public.batches
                WHERE character_id = %(char)s AND status IN ('planned', 'sending')
                ORDER BY conversation_id, batch_seq
            ), ready_work AS (
                SELECT 'mail' kind, mailbox_id id, due_world_time due, 0 priority, mailbox_seq seq
                FROM public.mailbox WHERE character_id = %(char)s AND status = 'pending'
                    AND (%(world_ready)s OR kind <> 'read')
                UNION ALL
                SELECT 'outbox', next.outbox_id, next.planned_world_time, 1, 0
                FROM oldest_batches batch
                CROSS JOIN LATERAL (
                    SELECT outbox_id, planned_world_time, status
                    FROM public.outbox WHERE batch_id = batch.batch_id
                        AND status IN ('planned', 'sending')
                    ORDER BY seq_in_batch LIMIT 1
                ) next WHERE next.status = 'planned'
                UNION ALL
                SELECT 'thought', t.thought_id, %(now)s, 2, t.thought_seq
                FROM public.thoughts t WHERE t.character_id = %(char)s AND t.status = 'queued'
                AND %(world_ready)s AND %(thought_slot_available)s
                AND NOT EXISTS (
                    SELECT 1 FROM public.thoughts active
                    WHERE active.conversation_id = t.conversation_id AND active.status = 'running'
                )
            )
            SELECT kind, id, due FROM ready_work ORDER BY due, priority, seq, id LIMIT 1
            """,
            {
                "char": tx.character_id,
                "now": tx.now,
                "world_ready": world_ready,
                "thought_slot_available": thought_slot_available,
            },
        )
    ).fetchone()
    return Work(*row) if row is not None else None


async def _queue_thought(
    tx: ChatTransaction,
    room: UUID,
    trigger: Trigger,
    ref: str,
    version: int,
    watermark: int,
    read_at: datetime,
    retries: int = 0,
) -> None:
    await tx.conn.execute(
        """
        INSERT INTO public.thoughts (
            thought_id, character_id, conversation_id, trigger_kind, trigger_ref,
            based_on_version, read_watermark_seq, read_world_time, retry_count, trace_id, status
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'queued')
        ON CONFLICT (conversation_id, trigger_kind, trigger_ref) DO NOTHING
        """,
        (
            new_id(),
            tx.character_id,
            room,
            trigger,
            ref,
            version,
            watermark,
            read_at,
            retries,
            new_trace_id(),
        ),
    )


async def read_inbound(tx: ChatTransaction, item: Mail, *, rng: Random) -> bool:
    block = await world.active_schedule_block(tx.conn, tx.character_id, tx.now)
    if block is None or block.provisional:
        return False
    available_at = _phone_available_at(block, tx.now, tx.config.character_pack)
    if available_at > tx.now:
        await tx.defer_mail(item, available_at)
        return False
    room = await tx.room(item.conversation_id)
    row = await (
        await tx.conn.execute(
            """
            SELECT max(channel_seq), max(received_world_time) FROM public.messages
            WHERE conversation_id = %s AND direction = 'inbound'
            """,
            (room.id,),
        )
    ).fetchone()
    assert row is not None
    watermark, received_at = row
    if watermark is None or watermark <= room.read_watermark:
        await tx.finish_mail(item, superseded=True)
        return False
    if item.ref == _AWAITING_WORLD:
        due = await _next_read_time(tx, received_at, rng)
        assert due is not None
        if due > tx.now:
            await tx.conn.execute(
                "UPDATE public.mailbox SET ref = %s WHERE mailbox_id = %s",
                (str(room.version), item.id),
            )
            await tx.defer_mail(item, due)
            return False
    await tx.conn.execute(
        "UPDATE public.conversations SET read_watermark_seq = %s WHERE conversation_id = %s",
        (watermark, room.id),
    )
    await _queue_thought(tx, room.id, "read", str(watermark), room.version, watermark, tx.now)
    await tx.schedule(room.id, "read_receipt", str(watermark))
    await tx.finish_mail(item)
    return True


async def process_promise_due(tx: ChatTransaction, item: Mail) -> bool:
    pending = await get_pending(tx, item.conversation_id, item.ref)
    if pending is not None:
        room = await tx.room(item.conversation_id)
        await _queue_thought(
            tx, room.id, "promise", item.ref, room.version, room.read_watermark, tx.now
        )
    await tx.finish_mail(item)
    return pending is not None


async def deliver_read_receipt(tx: ChatTransaction, item: Mail, *, ok: bool) -> None:
    room = await tx.room(item.conversation_id)
    if ok:
        await tx.conn.execute(
            """
            UPDATE public.conversations SET read_receipt_sent_seq = GREATEST(read_receipt_sent_seq, %s)
            WHERE conversation_id = %s
            """,
            (int(item.ref), room.id),
        )
        await tx.finish_mail(item)
    else:
        await tx.defer_mail(
            item, tx.now + timedelta(seconds=tx.config.runtime.read_receipt_retry_seconds)
        )


async def load_thought(tx: ChatTransaction, thought_id: UUID) -> Thought:
    row = await (
        await tx.conn.execute(
            """
            SELECT conversation_id, trigger_kind, trigger_ref, based_on_version, read_watermark_seq,
                   read_world_time, finished_world_time, retry_count, trace_id, status, result,
                   input_snapshot, skip_reason
            FROM public.thoughts WHERE character_id = %s AND thought_id = %s
            """,
            (tx.character_id, thought_id),
        )
    ).fetchone()
    assert row is not None
    return Thought(thought_id, *row)


async def queue_retry(tx: ChatTransaction, item: Mail) -> None:
    assert item.kind in ("later", "rethink")
    previous = await load_thought(tx, UUID(item.ref))
    room = await tx.room(item.conversation_id)
    if room.version != previous.version:
        await tx.finish_mail(item, superseded=True)
        return
    await _queue_thought(
        tx,
        room.id,
        item.kind,
        str(previous.id),
        previous.version,
        previous.watermark,
        previous.read_at,
        previous.retries + int(previous.status == "failed"),
    )
    await tx.finish_mail(item)


async def start_thought(tx: ChatTransaction, thought_id: UUID) -> ThoughtInput:
    thought = await load_thought(tx, thought_id)
    room = await tx.room(thought.conversation_id)
    rows = await (
        await tx.conn.execute(
            """
            SELECT message_id, sent_world_time, content, channel_seq
            FROM public.messages
            WHERE conversation_id = %s AND (direction = 'outbound' OR channel_seq <= %s)
            ORDER BY sent_world_time DESC, message_id DESC LIMIT 30
            """,
            (room.id, thought.watermark),
        )
    ).fetchall()
    history = tuple(ChatLine(at, content, seq) for _, at, content, seq in reversed(rows))
    message_ids = tuple(row[0] for row in reversed(rows))
    await tx.conn.execute(
        "UPDATE public.thoughts SET status = 'running' WHERE thought_id = %s", (thought.id,)
    )
    await tx.advance_progress()
    return ThoughtInput(thought, room.display_name, history, message_ids)


async def discard_thought(tx: ChatTransaction, thought: Thought, room: Room) -> None:
    await tx.conn.execute(
        "UPDATE public.thoughts SET status = 'discarded' WHERE thought_id = %s", (thought.id,)
    )
    if thought.trigger != "promise" and room.version == thought.version:
        await tx.schedule(room.id, "rethink", str(thought.id))


async def prepare_thought(
    tx: ChatTransaction, inputs: ThoughtInput, activity: str
) -> tuple[PromiseSnapshot, dict[str, object]] | None:
    thought = inputs.thought
    skip: SkipReason | None = None
    if thought.trigger == "promise":
        pending = await get_pending(tx, thought.conversation_id, thought.trigger_ref)
        due = [pending] if pending is not None else []
        if pending is None:
            skip = "stale"
    else:
        due = await list_due(tx, thought.conversation_id)
    if skip is None and (tx.mode != "normal" or (thought.result or {}).get("was_paused")):
        skip = "paused"
    promises = PromiseSnapshot(
        due_promises=due, validation_basis=tx.now, date_rules=tx.config.runtime.promise_dates
    )
    snapshot: dict[str, object] = {
        "conversation_id": str(thought.conversation_id),
        "peer_name": inputs.peer_name,
        "world_time": tx.now.isoformat(),
        "activity": activity,
        "message_ids": [str(value) for value in inputs.message_ids],
        "based_on_version": thought.version,
        "read_watermark_seq": thought.watermark,
        **promises.model_dump(mode="json"),
    }
    if skip is not None:
        await complete_thought(tx, thought, {}, snapshot, skip_reason=skip)
        return None
    await tx.conn.execute(
        "UPDATE public.thoughts SET input_snapshot = %s WHERE thought_id = %s AND status = 'running'",
        (Jsonb(snapshot), thought.id),
    )
    return promises, snapshot


async def complete_thought(
    tx: ChatTransaction,
    intent: Thought,
    result: dict[str, object],
    snapshot: dict[str, object],
    *,
    skip_reason: SkipReason | None = None,
) -> None:
    updated = await tx.conn.execute(
        """
        UPDATE public.thoughts SET status = %s,
            result = %s || jsonb_build_object(
                'was_paused', %s OR COALESCE(result @> '{"was_paused": true}', false)
            ),
            input_snapshot = %s, finished_world_time = %s, skip_reason = %s
        WHERE thought_id = %s AND status = 'running'
        """,
        (
            "discarded" if skip_reason else "done",
            Jsonb(result),
            tx.mode != "normal",
            Jsonb(snapshot),
            tx.now,
            skip_reason,
            intent.id,
        ),
    )
    if updated.rowcount == 1:
        await tx.schedule(intent.conversation_id, "thought_done", str(intent.id))


async def fail_thought(tx: ChatTransaction, intent: Thought, reason: str) -> None:
    await tx.conn.execute(
        """
        UPDATE public.thoughts SET status = 'failed' WHERE thought_id = %s AND status = 'done'
        """,
        (intent.id,),
    )
    if intent.trigger == "promise":
        return
    if intent.retries < 2:
        due = tx.now + timedelta(seconds=tx.config.runtime.rethink_seconds)
        await tx.schedule(intent.conversation_id, "rethink", str(intent.id), due)
    else:
        await tx.event(EventType.THOUGHT_GAVE_UP, thought_id=str(intent.id), reason=reason)


async def reset_thoughts(tx: ChatTransaction) -> None:
    # Dispatch preflight still needs any pause marker after recovery.
    await tx.conn.execute(
        """
        UPDATE public.thoughts SET status = 'queued'
        WHERE character_id = %s AND status = 'running'
        """,
        (tx.character_id,),
    )
