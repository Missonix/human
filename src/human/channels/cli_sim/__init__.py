"""A simulated phone with independently persisted deliveries and read receipts."""

from collections import deque
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal
from uuid import UUID

from psycopg import AsyncConnection
from psycopg.rows import TupleRow
from pydantic import TypeAdapter

from human.channels.base import (
    AudienceChangedRejected,
    Conversation,
    KeyFactChangedRejected,
    Receipt,
    RomanticExclusivityRejected,
    SendFailed,
    SendUncertain,
)
from human.config import Config
from human.core.clock import Clock, ClockEvent
from human.memory.privacy import is_visible_to
from human.mind.chat import KeyFactClaim
from human.social.models import RelationshipStage
from human.store import social
from human.store.chat import ChatTransaction, audience_from_row, members_at
from human.store.db import connect
from human.store.memory_guards import key_fact_violations

_FACT_CLAIMS = TypeAdapter(tuple[KeyFactClaim, ...])


@dataclass(frozen=True, slots=True)
class SendStep:
    delay: timedelta = timedelta()
    gate: ClockEvent | None = None
    outcome: Literal["sent", "uncertain", "failed"] = "sent"
    after_delivery: Callable[[Receipt], Awaitable[None]] | None = None


@dataclass(frozen=True, slots=True)
class Activity:
    channel_conversation_key: str
    sim_seq: int
    kind: Literal["message", "read", "unfriend"]
    delivered_world_time: datetime
    content: str | None = None
    client_ref: UUID | None = None
    up_to_seq: int | None = None
    display_name: str | None = field(default=None, compare=False)
    sticker_asset_id: UUID | None = None


class CliSim:
    def __init__(
        self,
        config: Config,
        clock: Clock,
        *,
        echo_client_ref: bool = True,
        send_steps: Iterable[SendStep] = (),
    ) -> None:
        self._config = config
        self._display_name = config.character_pack.voice.display_name
        self._clock = clock
        self.echo_client_ref = echo_client_ref
        self._send_steps = deque(send_steps)
        self._activity: list[Activity] = []

    async def send(self, conversation: Conversation, text: str, client_ref: UUID) -> Receipt:
        step = self._send_steps.popleft() if self._send_steps else SendStep()
        if step.gate is not None:
            await step.gate.wait()
        if step.delay:
            await self._clock.sleep_until(self._clock.now() + step.delay)
        if step.outcome == "failed":
            raise SendFailed()

        echoed_ref = client_ref if self.echo_client_ref else None
        with self._clock.no_park("cli_sim message delivery"):
            async with connect(self._config) as conn, conn.transaction():
                # Match the Life transaction's lock order before taking the conversation lock.
                state = await (
                    await conn.execute(
                        "SELECT mode FROM public.character_state WHERE character_id = %s FOR UPDATE",
                        (conversation.character_id,),
                    )
                ).fetchone()
                if state is None:
                    raise AudienceChangedRejected()
                now, sticker_asset_id = await _check_delivery_audience(
                    conn, conversation, client_ref, text, self._clock, self._config, state[0]
                )
                row = await (
                    await conn.execute(
                        """
                        INSERT INTO public.cli_sim_deliveries (
                            character_id, self_account, channel_conversation_key, kind,
                            content, client_ref, delivered_world_time, sticker_asset_id
                        ) VALUES (%s, %s, %s, 'message', %s, %s, %s, %s)
                        RETURNING sim_seq
                        """,
                        (*_address(conversation), text, echoed_ref, now, sticker_asset_id),
                    )
                ).fetchone()
                assert row is not None
                await _advance_progress(conn, conversation.character_id, now)

        sim_seq = int(row[0])
        self._activity.append(
            Activity(
                conversation.channel_conversation_key,
                sim_seq,
                "message",
                now,
                text,
                echoed_ref,
                display_name=self._display_name,
                sticker_asset_id=sticker_asset_id,
            )
        )
        receipt = Receipt(str(sim_seq), now, sim_seq)
        if step.after_delivery is not None:
            await step.after_delivery(receipt)
        if step.outcome == "uncertain":
            raise SendUncertain()
        return receipt

    async def mark_read(self, conversation: Conversation, up_to_seq: int) -> None:
        with self._clock.no_park("cli_sim read receipt"):
            async with connect(self._config) as conn, conn.transaction():
                await conn.execute(
                    "SELECT mode FROM public.character_state WHERE character_id = %s FOR UPDATE",
                    (conversation.character_id,),
                )
                blocked = await (
                    await conn.execute(
                        """
                        SELECT 1 FROM public.conversations c JOIN public.relationships r
                          ON r.character_id = c.character_id AND r.person_id = c.peer_person_id
                        WHERE c.character_id = %s AND c.self_account = %s
                          AND c.channel_conversation_key = %s AND c.channel = %s
                          AND r.stage = 'blocked'
                        """,
                        (*_address(conversation), conversation.channel),
                    )
                ).fetchone()
                if blocked is not None:
                    raise AudienceChangedRejected()
                now = self._clock.now()
                row = await (
                    await conn.execute(
                        """
                        INSERT INTO public.cli_sim_deliveries (
                            character_id, self_account, channel_conversation_key, kind,
                            up_to_seq, delivered_world_time
                        ) VALUES (%s, %s, %s, 'read', %s, %s)
                        ON CONFLICT DO NOTHING
                        RETURNING sim_seq
                        """,
                        (*_address(conversation), up_to_seq, now),
                    )
                ).fetchone()
                if row is None:
                    return
                await _advance_progress(conn, conversation.character_id, now)

        self._activity.append(
            Activity(
                conversation.channel_conversation_key,
                int(row[0]),
                "read",
                now,
                up_to_seq=up_to_seq,
                display_name=self._display_name,
            )
        )

    async def find_sent(
        self, conversation: Conversation, text: str, after: datetime, client_ref: UUID
    ) -> tuple[Receipt, ...]:
        query = """
            SELECT sim_seq, delivered_world_time FROM public.cli_sim_deliveries
            WHERE character_id = %s AND self_account = %s AND channel_conversation_key = %s
                AND kind = 'message'
            """
        params: tuple[object, ...] = _address(conversation)
        if self.echo_client_ref:
            query += " AND client_ref = %s"
            params += (client_ref,)
        else:
            query += " AND content = %s AND delivered_world_time >= %s"
            params += (text, after)
        with self._clock.no_park("cli_sim sent history"):
            async with connect(self._config) as conn:
                rows = await (await conn.execute(query + " ORDER BY sim_seq", params)).fetchall()
        return tuple(Receipt(str(sim_seq), sent_at, sim_seq) for sim_seq, sent_at in rows)

    async def history(self, conversation: Conversation) -> tuple[Activity, ...]:
        with self._clock.no_park("cli_sim phone history"):
            async with connect(self._config) as conn:
                rows = await (
                    await conn.execute(
                        """
                        SELECT sim_seq, kind, delivered_world_time, content, client_ref, up_to_seq,
                               sticker_asset_id
                        FROM public.cli_sim_deliveries
                        WHERE character_id = %s AND self_account = %s
                            AND channel_conversation_key = %s
                        ORDER BY sim_seq
                        """,
                        _address(conversation),
                    )
                ).fetchall()
        return tuple(
            Activity(
                conversation.channel_conversation_key,
                seq,
                kind,
                delivered_at,
                content,
                client_ref,
                up_to_seq,
                self._display_name,
                asset,
            )
            for seq, kind, delivered_at, content, client_ref, up_to_seq, asset in rows
        )

    def drain_activity(self) -> list[Activity]:
        activity, self._activity = self._activity, []
        return activity


def _address(conversation: Conversation) -> tuple[UUID, str, str]:
    return (
        conversation.character_id,
        conversation.self_account,
        conversation.channel_conversation_key,
    )


async def _check_delivery_audience(
    conn: AsyncConnection[TupleRow],
    conversation: Conversation,
    client_ref: UUID,
    content: str,
    clock: Clock,
    config: Config,
    mode: str,
) -> tuple[datetime, UUID | None]:
    row = await (
        await conn.execute(
            """
            SELECT c.conversation_id, c.kind, o.required_visibility_scope,
                   o.required_source_scene, o.required_audience_ids,
                   o.sticker_asset_id, a.visibility_scope, a.source_scene, a.audience_person_ids,
                   o.source_message_key, d.decision->'fact_claims', o.is_romantic, c.peer_person_id
            FROM public.conversations c
            JOIN public.outbox o
              ON o.character_id = c.character_id AND o.conversation_id = c.conversation_id
             AND o.channel = c.channel AND o.outbox_id = %s AND o.status = 'sending' AND o.content = %s
            LEFT JOIN public.memory_media_assets a
              ON a.character_id = o.character_id AND a.asset_id = o.sticker_asset_id
            LEFT JOIN public.decision_records d
              ON d.character_id = o.character_id AND d.decision_id = o.decision_id
            WHERE c.character_id = %s AND c.self_account = %s
              AND c.channel_conversation_key = %s AND c.channel = %s
            FOR UPDATE OF c, o
            """,
            (client_ref, content, *_address(conversation), conversation.channel),
        )
    ).fetchone()
    now = clock.now()
    if row is None:
        raise AudienceChangedRejected()
    (
        room_id,
        kind,
        scope,
        scene,
        ids,
        sticker,
        a_scope,
        a_scene,
        a_ids,
        key,
        claims,
        romantic,
        peer,
    ) = row
    if conversation.conversation_id is not None and conversation.conversation_id != room_id:
        raise AudienceChangedRejected()
    members = await members_at(conn, conversation.character_id, room_id, now)
    if not is_visible_to(audience_from_row(scope, scene, ids), kind, members):
        raise AudienceChangedRejected()
    if sticker is not None and not is_visible_to(
        audience_from_row(a_scope, a_scene, a_ids), kind, members
    ):
        raise AudienceChangedRejected()
    tx = ChatTransaction(conn, conversation.character_id, config, now, mode)
    relationship = await social.current_relationship(tx, peer)
    if relationship is not None and relationship.stage == RelationshipStage.BLOCKED:
        raise AudienceChangedRejected()
    if romantic:
        partner = await social.romantic_partner(conn, conversation.character_id)
        if partner is not None and partner != peer:
            raise RomanticExclusivityRejected()
    try:
        conflicts = await key_fact_violations(
            tx,
            kind,
            members,
            {key: content},
            _FACT_CLAIMS.validate_python(claims or ()),
            delivery=True,
        )
    except ValueError as error:
        raise KeyFactChangedRejected(()) from error
    if conflicts:
        raise KeyFactChangedRejected(conflicts)
    return now, sticker


async def _advance_progress(
    conn: AsyncConnection[TupleRow], character_id: UUID, now: datetime
) -> None:
    await conn.execute(
        "UPDATE public.character_state SET life_progress_at = GREATEST(life_progress_at, %s)"
        " WHERE character_id = %s",
        (now, character_id),
    )
