"""Transactions for chat ingress, membership, read state, and thought intents."""

from collections.abc import AsyncIterator, Sequence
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
from human.core.errors import ConfigError, DatabaseNotInitialized
from human.core.events import EventType
from human.core.ids import new_id, new_trace_id
from human.memory.models import (
    AudiencePolicy,
    MemoryMediaAsset,
    MessageAttachment,
    MessageReference,
    SourceScene,
    TargetScene,
    VisibilityScope,
)
from human.memory.privacy import (
    PUBLIC_AUDIENCE,
    UNKNOWN_AUDIENCE,
    intersect_audiences,
    is_visible_to,
    reference_audience,
    sticker_pool_eligible,
)
from human.mind.chat import ChatLine, PromiseSnapshot
from human.persona import CharacterPack
from human.promises.store import advance_pending, get_pending, list_active, list_due
from human.runtime.schedule import character_phone_available_at
from human.social.models import RelationshipStage
from human.social.mood import describe_mood_for_peer, mood_glance_multiplier, reply_message_budget
from human.social.prompt import render_social_context
from human.store import social, world
from human.store.db import connect
from human.store.events import append_event
from human.world.feeds import PublicMediaObservation

type Mode = Literal["normal", "paused"]
type Trigger = Literal["read", "later", "rethink", "promise", "proactive"]
type MailKind = Literal[
    "read", "later", "rethink", "read_receipt", "reconcile", "thought_done", "promise_due"
]
type SkipReason = Literal["stale", "paused"]
_AWAITING_WORLD = "awaiting_world"


def audience_from_row(
    scope: str | None, scene: str | None, ids: Sequence[UUID] | None
) -> AudiencePolicy:
    if scope is None or scene is None:
        return UNKNOWN_AUDIENCE
    return AudiencePolicy(VisibilityScope(scope), SourceScene(scene), tuple(ids or ()))


def audience_values(policy: AudiencePolicy) -> tuple[str, str, list[UUID] | None]:
    return policy.visibility_scope, policy.source_scene, list(policy.audience_person_ids) or None


def room_audience(kind: TargetScene, members: frozenset[UUID]) -> AudiencePolicy:
    if not members:
        return UNKNOWN_AUDIENCE
    return AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene(kind), tuple(members))


@dataclass(frozen=True, slots=True)
class InboundAttachment:
    description: str
    asset_kind: Literal["sticker", "photo", "image"] = "image"
    is_marked_sticker: bool = False
    content_hash: str | None = None
    audience: AudiencePolicy | None = None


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
    conversation_kind: TargetScene = "private"
    sender_person_id: UUID | None = None
    reply_to_message_id: UUID | None = None
    attachments: tuple[InboundAttachment, ...] = ()
    trusted_channel_seq: int | None = None


@dataclass(frozen=True, slots=True)
class Room:
    id: UUID
    channel: Conversation
    display_name: str
    version: int
    read_watermark: int
    read_receipt: int
    kind: TargetScene = "private"
    peer_person_id: UUID | None = None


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
    exclusivity_retries: int = 0
    proactive_impulse_id: UUID | None = None
    promise_retry_ref: str | None = None

    @property
    def promise_ref(self) -> str | None:
        return self.trigger_ref if self.trigger == "promise" else self.promise_retry_ref


@dataclass(frozen=True, slots=True)
class ThoughtInput:
    thought: Thought
    peer_name: str
    history: tuple[ChatLine, ...]
    message_ids: tuple[UUID, ...]
    room: Room
    members: frozenset[UUID]
    audience: AudiencePolicy
    trigger_inbound_message_ids: tuple[UUID, ...]
    restricted_sources: tuple[dict[str, object], ...] = ()


def restricted_source(text: str, audience: AudiencePolicy) -> dict[str, object]:
    return {
        "text": text,
        "visibility_scope": audience.visibility_scope,
        "source_scene": audience.source_scene,
        "audience_person_ids": [str(member) for member in audience.audience_person_ids],
    }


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
                (SELECT max(applied_world_time) FROM public.world_jobs WHERE character_id = s.character_id),
                (SELECT max(finished_world_time) FROM public.memory_jobs WHERE character_id = s.character_id),
                (SELECT max(applied_world_time) FROM public.memory_jobs WHERE character_id = s.character_id),
                (SELECT max(finished_world_time) FROM public.social_jobs WHERE character_id = s.character_id),
                (SELECT max(applied_world_time) FROM public.social_jobs WHERE character_id = s.character_id),
                (SELECT max(completed_world_time) FROM public.social_alarms WHERE character_id = s.character_id)),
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
                SELECT c.channel, c.self_account, c.channel_conversation_key,
                       COALESCE(c.display_name, profile.display_name, p.display_name),
                       c.version, c.read_watermark_seq, c.read_receipt_sent_seq,
                       c.kind, c.peer_person_id
                FROM public.conversations c
                LEFT JOIN public.people p
                  ON p.character_id = c.character_id AND p.person_id = c.peer_person_id
                LEFT JOIN public.person_scoped_profiles profile
                  ON profile.character_id = c.character_id AND profile.person_id = p.person_id
                 AND profile.scope_key = 'audience:private:' || p.person_id::text
                WHERE c.character_id = %s AND c.conversation_id = %s
                FOR UPDATE OF c
                """,
                (self.character_id, room_id),
            )
        ).fetchone()
        assert row is not None
        channel = Conversation(self.character_id, row[0], row[1], row[2], room_id)
        return Room(room_id, channel, *row[3:])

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
                WHERE character_id = %s AND status = 'waiting_world'
                  AND (trigger_kind = 'promise' OR promise_retry_ref IS NOT NULL)
                  AND decision_id IS NULL
                RETURNING conversation_id, COALESCE(promise_retry_ref, trigger_ref)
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
    mood = await social.current_mood(tx)
    glance = tx.now + timedelta(
        seconds=rng.uniform(interval.minimum, interval.maximum)
        * phone_interval_factor(body)
        * mood_glance_multiplier(mood, settings.social)
    )
    due = max(glance, quiet_until)
    upcoming = await world.active_schedule_block(tx.conn, tx.character_id, due)
    return _phone_available_at(upcoming, due, pack)


async def members_at(
    conn: AsyncConnection[TupleRow], character_id: UUID, conversation_id: UUID, at: datetime
) -> frozenset[UUID]:
    rows = await (
        await conn.execute(
            """
            SELECT peer_person_id FROM public.conversations
            WHERE character_id = %(char)s AND conversation_id = %(room)s AND kind = 'private'
            UNION ALL
            SELECT m.person_id FROM public.conversation_members m
            JOIN public.conversations c USING (character_id, conversation_id)
            WHERE m.character_id = %(char)s AND m.conversation_id = %(room)s AND c.kind = 'group'
              AND joined_world_time <= %(at)s AND (left_world_time IS NULL OR %(at)s < left_world_time)
            """,
            {"char": character_id, "room": conversation_id, "at": at},
        )
    ).fetchall()
    return frozenset(row[0] for row in rows)


async def current_members(tx: ChatTransaction, room_id: UUID) -> frozenset[UUID]:
    return await members_at(tx.conn, tx.character_id, room_id, tx.now)


async def create_group(
    tx: ChatTransaction,
    key: str,
    display_name: str,
    *,
    channel: str = "cli_sim",
    self_account: str | None = None,
) -> UUID:
    self_account = tx.config.character if self_account is None else self_account
    row = await (
        await tx.conn.execute(
            """
            INSERT INTO public.conversations (
                conversation_id, character_id, channel, self_account, channel_conversation_key,
                kind, display_name
            ) VALUES (%s, %s, %s, %s, %s, 'group', %s)
            ON CONFLICT (channel, self_account, channel_conversation_key) DO NOTHING
            RETURNING conversation_id
            """,
            (new_id(), tx.character_id, channel, self_account, key, display_name),
        )
    ).fetchone()
    room = await _room_at_address(tx, channel, self_account, key) if row is None else None
    if row is not None:
        return UUID(str(row[0]))
    if room is None or room.kind != "group":
        raise ConfigError("该模拟群会话地址已被占用。")
    return room.id


async def add_group_member(
    tx: ChatTransaction, conversation_id: UUID, person_id: UUID, at: datetime
) -> None:
    room = await tx.room(conversation_id)
    if room.kind != "group":
        raise ConfigError("仅群聊支持变更成员。")
    row = await (
        await tx.conn.execute(
            """
            SELECT left_world_time FROM public.conversation_members
            WHERE character_id = %s AND conversation_id = %s AND person_id = %s
            ORDER BY joined_world_time DESC LIMIT 1
            """,
            (tx.character_id, room.id, person_id),
        )
    ).fetchone()
    if row is not None:
        if row[0] is None:
            return
        if at < row[0]:
            raise ConfigError("加入时间不能早于上次退群时间。")
    await tx.conn.execute(
        """
        INSERT INTO public.conversation_members
            (character_id, conversation_id, person_id, joined_world_time)
        VALUES (%s, %s, %s, %s)
        """,
        (tx.character_id, room.id, person_id, at),
    )
    await tx.advance_progress(at)


async def remove_group_member(
    tx: ChatTransaction, conversation_id: UUID, person_id: UUID, at: datetime
) -> None:
    room = await tx.room(conversation_id)
    if room.kind != "group":
        raise ConfigError("仅群聊支持变更成员。")
    row = await (
        await tx.conn.execute(
            """
            SELECT joined_world_time FROM public.conversation_members
            WHERE character_id = %s AND conversation_id = %s AND person_id = %s
              AND left_world_time IS NULL
            """,
            (tx.character_id, room.id, person_id),
        )
    ).fetchone()
    if row is None:
        return
    if at < row[0]:
        raise ConfigError("退群时间不能早于加入时间。")
    if at == row[0]:
        await tx.conn.execute(
            """
            DELETE FROM public.conversation_members
            WHERE character_id = %s AND conversation_id = %s AND person_id = %s
              AND left_world_time IS NULL
            """,
            (tx.character_id, room.id, person_id),
        )
    else:
        await tx.conn.execute(
            """
            UPDATE public.conversation_members SET left_world_time = %s
            WHERE character_id = %s AND conversation_id = %s AND person_id = %s
              AND left_world_time IS NULL
            """,
            (at, tx.character_id, room.id, person_id),
        )
    await tx.advance_progress(at)


async def _room_at_address(
    tx: ChatTransaction, channel: str, self_account: str, key: str
) -> Room | None:
    row = await (
        await tx.conn.execute(
            """
            SELECT conversation_id FROM public.conversations
            WHERE character_id = %s AND channel = %s AND self_account = %s
              AND channel_conversation_key = %s
            """,
            (tx.character_id, channel, self_account, key),
        )
    ).fetchone()
    return await tx.room(row[0]) if row is not None else None


async def channel_person(
    tx: ChatTransaction, display_name: str, account_key: str, *, channel: str = "cli_sim"
) -> UUID:
    account = await (
        await tx.conn.execute(
            """
            SELECT person_id FROM public.accounts
            WHERE character_id = %s AND channel = %s AND account_key = %s
            """,
            (tx.character_id, channel, account_key),
        )
    ).fetchone()
    if account is None:
        person_id = new_id()
        await tx.conn.execute(
            "INSERT INTO public.people (person_id, character_id, display_name) VALUES (%s, %s, %s)",
            (person_id, tx.character_id, display_name),
        )
        await tx.conn.execute(
            """
            INSERT INTO public.accounts (account_id, character_id, person_id, channel, account_key)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (new_id(), tx.character_id, person_id, channel, account_key),
        )
        await social.ensure_relationship(
            tx.conn, tx.character_id, person_id, tx.now, config=tx.config.runtime.social
        )
    else:
        person_id = account[0]
    return person_id


async def _inbound_room(tx: ChatTransaction, item: Inbound) -> Room:
    key = item.channel_conversation_key or item.peer_name
    self_account = tx.config.character if item.self_account is None else item.self_account
    current = await _room_at_address(tx, item.channel, self_account, key)
    if current is not None:
        if current.kind != item.conversation_kind:
            raise ConfigError("入站消息的会话类型与登记不符。")
        return current
    if item.conversation_kind == "group":
        raise ConfigError("请先登记模拟群聊和群成员。")
    person_id = item.sender_person_id or await channel_person(
        tx, item.peer_name, item.account_key or item.peer_name, channel=item.channel
    )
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
    await tx.conn.execute(
        """
        INSERT INTO public.conversation_members
            (character_id, conversation_id, person_id, joined_world_time)
        VALUES (%s, %s, %s, %s)
        """,
        (tx.character_id, room_id, person_id, min(tx.now, item.sent_world_time or tx.now)),
    )
    return await tx.room(room_id)


async def save_inbound(tx: ChatTransaction, item: Inbound, rng: Random) -> bool:
    room = await _inbound_room(tx, item)
    sent_at = item.sent_world_time or tx.now
    sender = room.peer_person_id if room.kind == "private" else item.sender_person_id
    if room.kind == "private":
        if item.sender_person_id is not None and sender != item.sender_person_id:
            raise ConfigError("私聊入站的发送人与登记不符。")
        members = frozenset((sender,)) if sender is not None else frozenset()
    else:
        members = await members_at(tx.conn, tx.character_id, room.id, sent_at)
    policy = room_audience(room.kind, members) if sender in members else UNKNOWN_AUDIENCE
    reply_to = item.reply_to_message_id
    if (
        reply_to is not None
        and await (
            await tx.conn.execute(
                "SELECT 1 FROM public.messages WHERE character_id = %s AND message_id = %s",
                (tx.character_id, reply_to),
            )
        ).fetchone()
        is None
    ):
        policy = UNKNOWN_AUDIENCE
        reply_to = None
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
    message_id = new_id()
    inserted = await tx.conn.execute(
        """
        INSERT INTO public.messages (
            message_id, character_id, conversation_id, direction, channel_seq, content,
            sent_world_time, received_world_time, sender_person_id, visibility_scope,
            source_scene, audience_person_ids, reply_to_message_id, trusted_channel_seq
        ) VALUES (%s, %s, %s, 'inbound', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (conversation_id, channel_seq) DO NOTHING
        """,
        (
            message_id,
            tx.character_id,
            room.id,
            channel_seq,
            item.content,
            sent_at,
            tx.now,
            sender,
            *audience_values(policy),
            reply_to,
            item.trusted_channel_seq,
        ),
    )
    if not inserted.rowcount:
        return False
    if room.kind == "private" and sender is not None:
        if not await social.record_inbound(tx, room.id, message_id, sender, tx.now):
            await tx.advance_progress()
            return True
    if sender is not None and policy != UNKNOWN_AUDIENCE:
        await tx.conn.execute(
            """
            INSERT INTO public.person_scoped_profiles (
                character_id, person_id, scope_key, display_name, visibility_scope,
                source_scene, audience_person_ids
            ) VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (character_id, person_id, scope_key) DO NOTHING
            """,
            (tx.character_id, sender, policy.scope_key, item.peer_name, *audience_values(policy)),
        )
    await _save_attachments(tx, message_id, policy, item.attachments)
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
    from human.store.memory_jobs import refresh_digest_alarm

    await refresh_digest_alarm(tx, room.id)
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
            ), due_commitment AS (
                SELECT conversation_id FROM public.mailbox
                WHERE character_id = %(char)s AND status = 'pending'
                  AND kind = 'promise_due' AND due_world_time <= %(now)s
                UNION ALL
                SELECT conversation_id FROM public.thoughts
                WHERE character_id = %(char)s
                  AND (trigger_kind = 'promise' OR promise_retry_ref IS NOT NULL)
                  AND status IN ('queued', 'waiting_world', 'running')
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
                SELECT 'thought', t.thought_id, %(now)s,
                    CASE WHEN t.proactive_impulse_id IS NOT NULL THEN 3 ELSE 2 END, t.thought_seq
                FROM public.thoughts t WHERE t.character_id = %(char)s AND t.status = 'queued'
                AND %(world_ready)s AND %(thought_slot_available)s
                AND NOT EXISTS (
                    SELECT 1 FROM public.thoughts active
                    WHERE active.conversation_id = t.conversation_id AND active.status = 'running'
                )
                AND NOT EXISTS (
                    SELECT 1 FROM public.social_jobs j JOIN public.messages m
                      ON m.character_id = j.character_id AND m.message_id = j.message_id
                    WHERE j.character_id = t.character_id AND j.conversation_id = t.conversation_id
                      AND j.kind = 'offense_check' AND j.status <> 'applied'
                      AND m.channel_seq <= t.read_watermark_seq
                )
                AND (t.proactive_impulse_id IS NULL OR NOT EXISTS (
                    SELECT 1 FROM due_commitment due WHERE due.conversation_id = t.conversation_id
                ))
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
    *,
    exclusivity_retries: int = 0,
    proactive_impulse_id: UUID | None = None,
    promise_retry_ref: str | None = None,
) -> None:
    await tx.conn.execute(
        """
        INSERT INTO public.thoughts (
            thought_id, character_id, conversation_id, trigger_kind, trigger_ref,
            based_on_version, read_watermark_seq, read_world_time, retry_count, trace_id,
            exclusivity_retries, proactive_impulse_id, promise_retry_ref, status
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'queued')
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
            exclusivity_retries,
            proactive_impulse_id,
            promise_retry_ref,
        ),
    )


async def peer_is_blocked(tx: ChatTransaction, room: Room) -> bool:
    card = await social.current_relationship(tx, room.peer_person_id)
    return card is not None and card.stage == RelationshipStage.BLOCKED


async def queue_proactive_thought(tx: ChatTransaction, room_id: UUID, impulse_id: UUID) -> None:
    room = await tx.room(room_id)
    await _queue_thought(
        tx,
        room.id,
        "proactive",
        str(impulse_id),
        room.version,
        room.read_watermark,
        tx.now,
        proactive_impulse_id=impulse_id,
    )


async def queue_exclusivity_retry(tx: ChatTransaction, thought: Thought, room: Room) -> bool:
    if (
        thought.exclusivity_retries >= 2
        or room.version != thought.version
        or await peer_is_blocked(tx, room)
    ):
        return False
    await _queue_thought(
        tx,
        room.id,
        "rethink",
        str(thought.id),
        thought.version,
        thought.watermark,
        thought.read_at,
        thought.retries,
        exclusivity_retries=thought.exclusivity_retries + 1,
        proactive_impulse_id=thought.proactive_impulse_id,
        promise_retry_ref=thought.promise_ref,
    )
    return True


async def read_inbound(tx: ChatTransaction, item: Mail, *, rng: Random) -> bool:
    block = await world.active_schedule_block(tx.conn, tx.character_id, tx.now)
    if block is None or block.provisional:
        return False
    available_at = _phone_available_at(block, tx.now, tx.config.character_pack)
    if available_at > tx.now:
        await tx.defer_mail(item, available_at)
        return False
    room = await tx.room(item.conversation_id)
    if await peer_is_blocked(tx, room):
        await tx.finish_mail(item, superseded=True)
        return False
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
    if await peer_is_blocked(tx, room):
        await tx.finish_mail(item, superseded=True)
        return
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
                   input_snapshot, skip_reason, exclusivity_retries, proactive_impulse_id,
                   promise_retry_ref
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
    if room.version != previous.version or await peer_is_blocked(tx, room):
        await social.mark_impulse(tx, previous.proactive_impulse_id, "expired")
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
        exclusivity_retries=previous.exclusivity_retries,
        proactive_impulse_id=previous.proactive_impulse_id,
    )
    await tx.finish_mail(item)


@dataclass(frozen=True, slots=True)
class ReferenceContext:
    messages: dict[UUID, MessageReference]
    attachments: dict[UUID, MessageAttachment]
    texts: dict[UUID, str]

    def audience_for(self, message_id: UUID) -> AudiencePolicy | None:
        if message_id not in self.messages:
            return None
        return reference_audience(self.messages[message_id], self.messages, self.attachments)

    def fragments(self, content: str, message_id: UUID) -> tuple[tuple[str, AudiencePolicy], ...]:
        # Callers first check the effective policy, which also rules out cycles.
        message = self.messages[message_id]
        segments = [(content, message.audience)]
        while True:
            segments.extend(
                (f"【附件】{self.attachments[item].description}", self.attachments[item].audience)
                for item in message.attachment_ids
            )
            if message.reply_to_message_id is None:
                return tuple(segments)
            message = self.messages[message.reply_to_message_id]
            segments.append((f"【引用】{self.texts[message.message_id]}", message.audience))

    def render(self, content: str, message_id: UUID) -> str:
        return "\n".join(text for text, _ in self.fragments(content, message_id))


async def reference_context(
    conn: AsyncConnection[TupleRow], character_id: UUID, message_ids: tuple[UUID, ...] | list[UUID]
) -> ReferenceContext:
    if not message_ids:
        return ReferenceContext({}, {}, {})
    rows = await (
        await conn.execute(
            """
            WITH RECURSIVE chain AS (
                SELECT message_id, content, reply_to_message_id, visibility_scope,
                       source_scene, audience_person_ids
                FROM public.messages
                WHERE character_id = %(char)s AND message_id = ANY(%(messages)s)
                UNION
                SELECT m.message_id, m.content, m.reply_to_message_id, m.visibility_scope,
                       m.source_scene, m.audience_person_ids
                FROM public.messages m JOIN chain c ON m.message_id = c.reply_to_message_id
                WHERE m.character_id = %(char)s
            )
            SELECT c.*, a.attachment_id, a.description,
                   a.visibility_scope, a.source_scene, a.audience_person_ids
            FROM chain c
            LEFT JOIN public.message_attachments a
                ON a.character_id = %(char)s AND a.message_id = c.message_id
            ORDER BY c.message_id, a.attachment_id
            """,
            {"char": character_id, "messages": list(message_ids)},
        )
    ).fetchall()
    references: dict[UUID, tuple[AudiencePolicy, UUID | None]] = {}
    attachments: dict[UUID, MessageAttachment] = {}
    by_message: dict[UUID, list[UUID]] = {}
    texts: dict[UUID, str] = {}
    for mid, content, reply, scope, scene, ids, aid, description, a_scope, a_scene, a_ids in rows:
        references[mid] = (audience_from_row(scope, scene, ids), reply)
        texts[mid] = content
        if aid is not None:
            attachments[aid] = MessageAttachment(
                aid, description, audience_from_row(a_scope, a_scene, a_ids)
            )
            by_message.setdefault(mid, []).append(aid)
    return ReferenceContext(
        {
            mid: MessageReference(mid, policy, reply, tuple(by_message.get(mid, ())))
            for mid, (policy, reply) in references.items()
        },
        attachments,
        texts,
    )


async def _save_attachments(
    tx: ChatTransaction,
    message_id: UUID,
    policy: AudiencePolicy,
    attachments: tuple[InboundAttachment, ...],
) -> None:
    if not attachments:
        return
    for item in attachments:
        inherited = (
            intersect_audiences((policy, item.audience)) if item.audience is not None else policy
        ) or UNKNOWN_AUDIENCE
        await tx.conn.execute(
            """
            INSERT INTO public.message_attachments (
                character_id, attachment_id, message_id, description, content_hash,
                asset_kind, is_marked_sticker, visibility_scope, source_scene, audience_person_ids
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                tx.character_id,
                new_id(),
                message_id,
                item.description,
                item.content_hash,
                item.asset_kind,
                item.is_marked_sticker,
                *audience_values(inherited),
            ),
        )
    refs = await reference_context(tx.conn, tx.character_id, (message_id,))
    effective = refs.audience_for(message_id)
    if effective is None:
        return
    for item in attachments:
        if item.content_hash is None:
            continue
        asset = MemoryMediaAsset(
            new_id(),
            item.content_hash,
            item.asset_kind,
            item.is_marked_sticker,
            item.description,
            effective,
        )
        await _store_sticker(tx.conn, tx.character_id, asset, source_message_id=message_id)


async def _store_sticker(
    conn: AsyncConnection[TupleRow],
    character_id: UUID,
    asset: MemoryMediaAsset,
    *,
    source_message_id: UUID | None,
) -> bool:
    if not sticker_pool_eligible(asset):
        return False
    row = await conn.execute(
        """
        INSERT INTO public.memory_media_assets (
            character_id, asset_id, content_hash, asset_kind, is_marked_sticker, description,
            scope_key, source_message_id, visibility_scope, source_scene, audience_person_ids
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (character_id, content_hash, scope_key) DO NOTHING
        """,
        (
            character_id,
            asset.asset_id,
            asset.content_hash,
            asset.asset_kind,
            asset.is_marked_sticker,
            asset.description,
            asset.audience.scope_key,
            source_message_id,
            *audience_values(asset.audience),
        ),
    )
    return row.rowcount == 1


async def observe_public_sticker(
    conn: AsyncConnection[TupleRow],
    character_id: UUID,
    observation: PublicMediaObservation,
) -> bool:
    """Rebuild a public sticker from the observed original and its public description."""
    if (
        not observation.is_public_source
        or not observation.content_hash
        or not observation.public_description.strip()
    ):
        return False
    return await _store_sticker(
        conn,
        character_id,
        MemoryMediaAsset(
            new_id(),
            observation.content_hash,
            observation.asset_kind,
            observation.is_marked_sticker,
            observation.public_description,
            PUBLIC_AUDIENCE,
        ),
        source_message_id=None,
    )


def _media_asset(row: TupleRow) -> MemoryMediaAsset:
    return MemoryMediaAsset(row[0], row[1], row[2], row[3], row[4], audience_from_row(*row[5:]))


async def selected_sticker(tx: ChatTransaction, asset_id: UUID) -> MemoryMediaAsset | None:
    row = await (
        await tx.conn.execute(
            """
            SELECT asset_id, content_hash, asset_kind, is_marked_sticker, description,
                   visibility_scope, source_scene, audience_person_ids
            FROM public.memory_media_assets WHERE character_id = %s AND asset_id = %s
            """,
            (tx.character_id, asset_id),
        )
    ).fetchone()
    return _media_asset(row) if row is not None else None


async def visible_stickers(
    tx: ChatTransaction, scene: TargetScene, members: frozenset[UUID]
) -> tuple[MemoryMediaAsset, ...]:
    rows = await (
        await tx.conn.execute(
            """
            SELECT asset_id, content_hash, asset_kind, is_marked_sticker, description,
                   visibility_scope, source_scene, audience_person_ids
            FROM public.memory_media_assets
            WHERE character_id = %s AND (
                (visibility_scope IN ('self', 'public') AND source_scene IN ('self', 'public'))
                OR (
                    visibility_scope = 'audience' AND source_scene <> 'unknown'
                    AND NOT (source_scene = 'private' AND %s = 'group')
                    AND cardinality(%s::uuid[]) > 0 AND %s::uuid[] <@ audience_person_ids
                )
            )
            ORDER BY (visibility_scope = 'public') DESC, content_hash, asset_id
            LIMIT 24
            """,
            (tx.character_id, scene, list(members), list(members)),
        )
    ).fetchall()
    chosen: dict[str, MemoryMediaAsset] = {}
    for row in rows:
        asset = _media_asset(row)
        if is_visible_to(asset.audience, scene, members):
            chosen.setdefault(asset.content_hash, asset)
    return tuple(chosen.values())[:3]


async def confirm_selected_sticker(tx: ChatTransaction, outbox_id: UUID) -> None:
    await tx.conn.execute(
        """
        INSERT INTO public.message_attachments (
            character_id, attachment_id, message_id, description, content_hash,
            asset_kind, is_marked_sticker, visibility_scope, source_scene, audience_person_ids
        )
        SELECT m.character_id, %s, m.message_id, a.description, a.content_hash, a.asset_kind,
               a.is_marked_sticker, m.visibility_scope, m.source_scene, m.audience_person_ids
        FROM public.outbox o
        JOIN public.messages m USING (character_id, outbox_id)
        JOIN public.memory_media_assets a ON a.character_id = o.character_id
            AND a.asset_id = o.sticker_asset_id
        WHERE o.character_id = %s AND o.outbox_id = %s AND NOT EXISTS (
            SELECT 1 FROM public.message_attachments previous
            WHERE previous.character_id = m.character_id AND previous.message_id = m.message_id
              AND previous.content_hash = a.content_hash
        )
        """,
        (new_id(), tx.character_id, outbox_id),
    )


async def _trigger_inbound_ids(tx: ChatTransaction, thought: Thought) -> tuple[UUID, ...]:
    if thought.promise_ref is not None:
        return ()
    rows = await (
        await tx.conn.execute(
            """
            WITH RECURSIVE lineage AS (
                SELECT thought_id, trigger_kind, trigger_ref, read_watermark_seq
                FROM public.thoughts WHERE character_id = %(char)s AND thought_id = %(thought)s
                UNION
                SELECT t.thought_id, t.trigger_kind, t.trigger_ref, t.read_watermark_seq
                FROM public.thoughts t
                JOIN lineage l ON t.thought_id::text = l.trigger_ref
                WHERE t.character_id = %(char)s AND t.conversation_id = %(room)s
                  AND l.trigger_kind IN ('later', 'rethink')
            ), bounds AS (
                SELECT read_watermark_seq AS upper_seq,
                    coalesce((
                        SELECT max(previous.read_watermark_seq) FROM public.thoughts previous
                        WHERE previous.conversation_id = %(room)s AND previous.trigger_kind = 'read'
                          AND previous.read_watermark_seq < lineage.read_watermark_seq
                    ), 0) AS lower_seq
                FROM lineage WHERE trigger_kind = 'read'
            )
            SELECT m.message_id FROM public.messages m CROSS JOIN bounds
            WHERE m.character_id = %(char)s AND m.conversation_id = %(room)s
              AND m.direction = 'inbound'
              AND m.channel_seq > bounds.lower_seq AND m.channel_seq <= bounds.upper_seq
            ORDER BY m.channel_seq
            """,
            {"char": tx.character_id, "thought": thought.id, "room": thought.conversation_id},
        )
    ).fetchall()
    return tuple(row[0] for row in rows)


async def start_thought(
    tx: ChatTransaction, thought_id: UUID, *, mark_running: bool = True
) -> ThoughtInput:
    thought = await load_thought(tx, thought_id)
    room = await tx.room(thought.conversation_id)
    members = await current_members(tx, room.id)
    rows = await (
        await tx.conn.execute(
            """
            SELECT m.message_id, m.sent_world_time, m.content, m.channel_seq, p.display_name
            FROM public.messages m
            LEFT JOIN public.person_scoped_profiles p
              ON p.character_id = m.character_id AND p.person_id = m.sender_person_id
             AND p.scope_key = %s
            WHERE m.conversation_id = %s AND (m.direction = 'outbound' OR m.channel_seq <= %s)
            ORDER BY m.sent_world_time DESC, m.ingest_seq DESC LIMIT 30
            """,
            (room_audience(room.kind, members).scope_key, room.id, thought.watermark),
        )
    ).fetchall()
    trigger_ids = await _trigger_inbound_ids(tx, thought)
    refs = await reference_context(
        tx.conn, tx.character_id, [*trigger_ids, *(row[0] for row in rows)]
    )
    visible = {
        mid: policy
        for mid in refs.messages
        if (policy := refs.audience_for(mid)) is not None
        and is_visible_to(policy, room.kind, members)
    }
    lines: list[ChatLine] = []
    used_ids: list[UUID] = []
    restricted: list[dict[str, object]] = []
    for message_id, at, content, seq, name in reversed(rows):
        if message_id in visible:
            fragments = refs.fragments(content, message_id)
            restricted.extend(
                restricted_source(text, policy)
                for text, policy in fragments
                if not policy.is_general
            )
            if room.kind == "group" and name and not visible[message_id].is_general:
                restricted.append(restricted_source(name, visible[message_id]))
            lines.append(
                ChatLine(
                    at,
                    "\n".join(text for text, _ in fragments),
                    seq,
                    speaker_name=name if room.kind == "group" else None,
                )
            )
            used_ids.append(message_id)
    trigger_ids = tuple(mid for mid in trigger_ids if mid in visible)
    audience = (
        intersect_audiences(
            (
                room_audience(room.kind, members),
                *(visible[mid] for mid in (*used_ids, *trigger_ids)),
            )
        )
        or UNKNOWN_AUDIENCE
    )
    if thought.proactive_impulse_id is not None:
        impulse = await social.read_impulse(tx, thought.proactive_impulse_id)
        if (
            impulse is None
            or impulse.status != "queued"
            or impulse.conversation_id != room.id
            or impulse.person_id != room.peer_person_id
            or not is_visible_to(impulse.audience, room.kind, members)
        ):
            audience = UNKNOWN_AUDIENCE
        else:
            audience = intersect_audiences((audience, impulse.audience)) or UNKNOWN_AUDIENCE
            if not impulse.audience.is_general:
                restricted.append(restricted_source(impulse.cue, impulse.audience))
    if mark_running:
        await tx.conn.execute(
            "UPDATE public.thoughts SET status = 'running' WHERE thought_id = %s", (thought.id,)
        )
        await tx.advance_progress()
    return ThoughtInput(
        thought,
        room.display_name,
        tuple(lines),
        tuple(used_ids),
        room,
        members,
        audience,
        trigger_ids,
        tuple(restricted),
    )


async def discard_thought(
    tx: ChatTransaction, thought: Thought, room: Room, *, retry_ordinary: bool = True
) -> None:
    await tx.conn.execute(
        "UPDATE public.thoughts SET status = 'discarded' WHERE thought_id = %s", (thought.id,)
    )
    if (promise_ref := thought.promise_ref) is not None:
        paused = (
            tx.mode != "normal"
            or thought.skip_reason == "paused"
            or (thought.result or {}).get("was_paused")
        )
        await advance_pending(tx, room.id, promise_ref, "pause" if paused else "version")
    elif retry_ordinary and room.version == thought.version:
        await tx.schedule(room.id, "rethink", str(thought.id))
    else:
        await social.mark_impulse(tx, thought.proactive_impulse_id, "expired")


async def prepare_thought(
    tx: ChatTransaction, inputs: ThoughtInput, activity: str
) -> tuple[PromiseSnapshot, dict[str, object]] | None:
    thought = inputs.thought
    skip: SkipReason | None = None
    card = await social.current_relationship(tx, inputs.room.peer_person_id)
    if card is not None and card.stage == RelationshipStage.BLOCKED:
        await discard_thought(tx, thought, inputs.room, retry_ordinary=False)
        return None
    promise_ref = thought.promise_ref
    if promise_ref is not None:
        pending = await get_pending(tx, thought.conversation_id, promise_ref)
        due = [pending] if pending is not None else []
        if pending is None:
            skip = "stale"
    elif thought.proactive_impulse_id is None:
        due = await list_due(tx, thought.conversation_id)
    else:
        due = []
    if skip is None and (tx.mode != "normal" or (thought.result or {}).get("was_paused")):
        skip = "paused"
    promises = PromiseSnapshot(
        due_promises=due,
        validation_basis=tx.now,
        date_rules=tx.config.runtime.promise_dates,
        prompt_version="m5-chat",
        active_promises=await list_active(tx, thought.conversation_id),
    )
    snapshot: dict[str, object] = {
        "conversation_id": str(thought.conversation_id),
        "peer_name": inputs.peer_name,
        "world_time": tx.now.isoformat(),
        "activity": activity,
        "message_ids": [str(value) for value in inputs.message_ids],
        "based_on_version": thought.version,
        "read_watermark_seq": thought.watermark,
        "trigger_inbound_message_ids": [str(value) for value in inputs.trigger_inbound_message_ids],
        "members_snapshot": [str(value) for value in sorted(inputs.members)],
        "required_visibility_scope": inputs.audience.visibility_scope,
        "required_source_scene": inputs.audience.source_scene,
        "required_audience_ids": [str(value) for value in inputs.audience.audience_person_ids],
        **promises.model_dump(mode="json"),
    }
    mood = await social.current_mood(tx)
    social_config = tx.config.runtime.social
    social_sources: list[tuple[str, AudiencePolicy]] = []
    if card is not None:
        snapshot["social_context"] = render_social_context(
            card,
            mood,
            now=tx.now,
            target_scene=inputs.room.kind,
            target_members=inputs.members,
            config=social_config,
            imprints=await social.read_imprints(tx, card.person_id),
            romantic_partner_id=await social.romantic_partner(tx.conn, tx.character_id),
            exclusivity_retry=thought.exclusivity_retries > 0,
            restricted=social_sources,
        )
    else:
        mood_text = describe_mood_for_peer(
            mood, inputs.room.kind, inputs.members, config=social_config, restricted=social_sources
        )
        budget = reply_message_budget(mood, RelationshipStage.STRANGER, social_config)
        snapshot["social_context"] = f"你这会儿{mood_text}\n{budget.guidance}"
    snapshot["restricted_sources"] = [
        *inputs.restricted_sources,
        *(restricted_source(text, audience) for text, audience in social_sources),
    ]
    snapshot["exclusivity_retry"] = thought.exclusivity_retries > 0
    if thought.proactive_impulse_id is not None:
        impulse = await social.read_impulse(tx, thought.proactive_impulse_id)
        if impulse is None or not is_visible_to(impulse.audience, inputs.room.kind, inputs.members):
            await discard_thought(tx, thought, inputs.room, retry_ordinary=False)
            return None
        snapshot.update(
            proactive_impulse_id=str(impulse.id),
            proactive_cue="你刚冒出个主动联系对方的念头" + f"「{' '.join(impulse.cue.split())}」。",
            proactive_visibility_scope=impulse.audience.visibility_scope,
            proactive_source_scene=impulse.audience.source_scene,
            proactive_audience_ids=[str(value) for value in impulse.audience.audience_person_ids],
        )
    if skip is not None:
        if promise_ref is not None:
            await advance_pending(
                tx,
                thought.conversation_id,
                promise_ref,
                "pause" if skip == "paused" else "version",
            )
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
    if (promise_ref := intent.promise_ref) is not None:
        await advance_pending(tx, intent.conversation_id, promise_ref, "failed")
        return
    if intent.retries < 2:
        due = tx.now + timedelta(seconds=tx.config.runtime.rethink_seconds)
        await tx.schedule(intent.conversation_id, "rethink", str(intent.id), due)
    else:
        await tx.event(EventType.THOUGHT_GAVE_UP, thought_id=str(intent.id), reason=reason)
        await social.mark_impulse(tx, intent.proactive_impulse_id, "abandoned")


async def reset_thoughts(tx: ChatTransaction) -> None:
    # Dispatch preflight still needs any pause marker after recovery.
    await tx.conn.execute(
        """
        UPDATE public.thoughts SET status = 'queued'
        WHERE character_id = %s AND status = 'running'
        """,
        (tx.character_id,),
    )
