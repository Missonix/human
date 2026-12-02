"""A simulated phone with independently persisted deliveries and read receipts."""

from collections import deque
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal
from uuid import UUID

from psycopg import AsyncConnection
from psycopg.rows import TupleRow

from human.channels.base import Conversation, Receipt, SendFailed, SendUncertain
from human.config import Config
from human.core.clock import Clock, ClockEvent
from human.store.db import connect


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
    kind: Literal["message", "read"]
    delivered_world_time: datetime
    content: str | None = None
    client_ref: UUID | None = None
    up_to_seq: int | None = None
    display_name: str | None = field(default=None, compare=False)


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

        now = self._clock.now()
        echoed_ref = client_ref if self.echo_client_ref else None
        with self._clock.no_park("cli_sim message delivery"):
            async with connect(self._config) as conn, conn.transaction():
                row = await (
                    await conn.execute(
                        """
                        INSERT INTO public.cli_sim_deliveries (
                            character_id, self_account, channel_conversation_key, kind,
                            content, client_ref, delivered_world_time
                        ) VALUES (%s, %s, %s, 'message', %s, %s, %s)
                        RETURNING sim_seq
                        """,
                        (*_address(conversation), text, echoed_ref, now),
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
            )
        )
        receipt = Receipt(str(sim_seq), now)
        if step.after_delivery is not None:
            await step.after_delivery(receipt)
        if step.outcome == "uncertain":
            raise SendUncertain()
        return receipt

    async def mark_read(self, conversation: Conversation, up_to_seq: int) -> None:
        now = self._clock.now()
        with self._clock.no_park("cli_sim read receipt"):
            async with connect(self._config) as conn, conn.transaction():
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
        return tuple(Receipt(str(sim_seq), sent_at) for sim_seq, sent_at in rows)

    async def history(self, conversation: Conversation) -> tuple[Activity, ...]:
        with self._clock.no_park("cli_sim phone history"):
            async with connect(self._config) as conn:
                rows = await (
                    await conn.execute(
                        """
                        SELECT sim_seq, kind, delivered_world_time, content, client_ref, up_to_seq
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
            )
            for seq, kind, delivered_at, content, client_ref, up_to_seq in rows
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


async def _advance_progress(
    conn: AsyncConnection[TupleRow], character_id: UUID, now: datetime
) -> None:
    await conn.execute(
        "UPDATE public.character_state SET life_progress_at = GREATEST(life_progress_at, %s)"
        " WHERE character_id = %s",
        (now, character_id),
    )
