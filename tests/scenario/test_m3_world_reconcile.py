from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from uuid import UUID, uuid4

import pytest
from conftest import DatabaseFactory
from psycopg.rows import TupleRow

from human.channels.base import Conversation, Receipt, SendFailed, SendUncertain
from human.channels.cli_sim import CliSim, SendStep
from human.config import Config, DurationRange
from human.core.clock import TZ, Clock, SimClock
from human.expression.chat import typing_time
from human.llm.provider import FakeProvider, Response
from human.mind.chat import ChatOutput, FuturePlanDraft, MessageDraft
from human.runtime.life import Life, start_runtime, switch_mode
from human.store.chat import Inbound
from human.store.db import connect
from human.store.world_commitments import render_block_anchors

pytestmark = pytest.mark.asyncio

_TEXT = "我在图书馆，明天回家"
_SENT_AT = datetime(2026, 12, 12, 14, tzinfo=TZ)
_BLOCK_END = _SENT_AT.replace(hour=15)
_VISIBLE_AT = _SENT_AT.replace(hour=16)


class _DelayedReceiptPhone(CliSim):
    def __init__(
        self,
        config: Config,
        clock: Clock,
        lookups: list[datetime],
        visible_at: datetime,
        *,
        timeout: bool,
        failed: bool,
        send_steps: Sequence[SendStep],
    ) -> None:
        super().__init__(config, clock, send_steps=send_steps)
        self.lookups = lookups
        self.visible_at = visible_at
        self.failed = failed
        self.timeout = (
            timedelta(seconds=config.runtime.send_timeout_seconds + 1) if timeout else None
        )

    async def send(self, conversation: Conversation, text: str, client_ref: UUID) -> Receipt:
        if self.failed:
            raise SendUncertain()
        return await super().send(conversation, text, client_ref)

    async def find_sent(
        self, conversation: Conversation, text: str, after: datetime, client_ref: UUID
    ) -> tuple[Receipt, ...]:
        now = self._clock.now()
        self.lookups.append(now)
        if self.failed:
            raise SendFailed()
        if now < self.visible_at:
            if self.timeout is not None:
                await self._clock.sleep_until(now + self.timeout)
            return ()
        return await super().find_sent(conversation, text, after, client_ref)


def _configured(config: Config, *, interval: float, timeout: float = 10) -> Config:
    zero = DurationRange(minimum=0, maximum=0)
    runtime = config.runtime.model_copy(
        update={
            "free_glance_seconds": zero,
            "class_glance_seconds": zero,
            "read_quiet_seconds": 0,
            "thinking_seconds": zero,
            "typing_jitter_seconds": 0,
            "reconcile_seconds": interval,
            "send_timeout_seconds": timeout,
        }
    )
    return config.model_copy(update={"runtime": runtime})


@asynccontextmanager
async def _running(
    config: Config,
    lookups: list[datetime],
    *,
    send: bool = False,
    timeout: bool = False,
    failed: bool = False,
    visible_at: datetime = _VISIBLE_AT,
) -> AsyncIterator[tuple[Life, SimClock]]:
    response = ChatOutput(
        reply="now",
        inner_thought="告诉她我要回家",
        messages=[MessageDraft(key="a", text=_TEXT)],
        future_plans=[
            FuturePlanDraft(message_key="a", when_text="明天", plan_text="回家", location_hint="家")
        ],
    )
    replies = [Response(response.model_dump_json(), "stop")] if send else []
    steps = [SendStep(outcome="uncertain")] if send else []
    life = await start_runtime(
        config,
        provider_factory=lambda clock: FakeProvider(clock, replies),
        channel_factory=lambda clock: _DelayedReceiptPhone(
            config, clock, lookups, visible_at, timeout=timeout, failed=failed, send_steps=steps
        ),
    )
    try:
        assert isinstance(life.clock, SimClock)
        yield life, life.clock
    finally:
        await life.stop()


async def _rows(config: Config, query: str, params: tuple[object, ...] = ()) -> list[TupleRow]:
    async with connect(config) as conn:
        return await (await conn.execute(query, params)).fetchall()


async def _lookup_state(config: Config) -> list[TupleRow]:
    return await _rows(
        config,
        """
        SELECT m.status, m.due_world_time, m.reconcile_attempts, o.status, r.status, o.sent_world_time
        FROM public.mailbox m JOIN public.outbox o ON m.ref = o.outbox_id::text
        JOIN public.reservations r ON r.outbox_id = o.outbox_id
        WHERE m.kind = 'reconcile' AND r.kind = 'plan'
        """,
    )


async def test_late_receipt_retries_across_restart_and_updates_the_closed_block(
    database_factory: DatabaseFactory,
) -> None:
    start = _SENT_AT - typing_time(_TEXT, jitter_seconds=0)
    config = _configured((await database_factory(as_of=start)).config, interval=1200)
    await switch_mode(config, "normal")
    lookups: list[datetime] = []
    first_due = _SENT_AT + timedelta(minutes=20)
    async with _running(config, lookups, send=True) as (life, clock):
        life.submit(Inbound("小周", "你在哪，明天要干嘛"))
        await clock.advance_to(first_due)
        assert lookups == [first_due]
        assert await _lookup_state(config) == [
            ("pending", _BLOCK_END, 1, "unverified", "reserved", None)
        ]

    async with _running(config, lookups) as (_, clock):
        await clock.advance(timedelta())
        assert len(lookups) == 2 and lookups[-1] < _BLOCK_END
        assert await _lookup_state(config) == [
            ("pending", _BLOCK_END, 1, "unverified", "reserved", None)
        ]
        await clock.advance_to(_BLOCK_END)
        assert await _lookup_state(config) == [
            ("pending", _VISIBLE_AT, 2, "unverified", "reserved", None)
        ]
        [(block_id, summary)] = await _rows(
            config,
            """
            SELECT block_id, actual_summary FROM public.schedule_blocks
            WHERE start_at <= %s AND end_at = %s AND superseded_at IS NULL
            """,
            (_SENT_AT, _BLOCK_END),
        )
        assert summary and "图书馆" not in summary
        assert await _rows(config, "SELECT state_value FROM public.world_anchors") == []
        assert await _rows(config, "SELECT intention_key FROM public.planned_intentions") == []

        await clock.advance_to(_VISIBLE_AT)
        assert lookups[2:] == [_BLOCK_END, _VISIBLE_AT]
        assert await _lookup_state(config) == [
            ("done", _VISIBLE_AT, 3, "sent", "committed", _SENT_AT)
        ]
        async with connect(config) as conn:
            [(character_id, peer_id, anchor)] = await (
                await conn.execute(
                    """
                    SELECT a.character_id, c.peer_person_id, a.state_value
                    FROM public.world_anchors a
                    JOIN public.outbox o USING (character_id, outbox_id)
                    JOIN public.conversations c USING (character_id, conversation_id)
                    JOIN public.people p ON p.character_id = c.character_id
                        AND p.person_id = c.peer_person_id
                    WHERE a.block_id = %s AND p.display_name = '小周'
                    """,
                    (block_id,),
                )
            ).fetchall()
            assert anchor == "图书馆"
            assert (
                await render_block_anchors(
                    conn, character_id, block_id, scene="private", members=frozenset({peer_id})
                )
                == "14:00 在图书馆"
            )
            assert (
                await render_block_anchors(
                    conn, character_id, block_id, scene="private", members=frozenset({uuid4()})
                )
                is None
            )
            assert await (
                await conn.execute(
                    """
                    SELECT b.actual_summary, b.visibility_scope, e.text, e.visibility_scope
                    FROM public.schedule_blocks b
                    JOIN public.memory_episodes e ON e.character_id = b.character_id
                        AND e.source_effect_key = 'block:' || b.block_id::text
                    WHERE b.block_id = %s
                    """,
                    (block_id,),
                )
            ).fetchall() == [("在宿舍看资料。", "self", "在宿舍看资料。", "self")]
        assert await _rows(
            config,
            "SELECT target_date, confirmed_at, data->>'plan_text' FROM public.planned_intentions",
        ) == [((_SENT_AT + timedelta(days=1)).date(), _SENT_AT, "回家")]
        assert await _rows(
            config,
            "SELECT sent_world_time, received_world_time FROM public.messages WHERE direction = 'outbound'",
        ) == [(_SENT_AT, _VISIBLE_AT)]
        assert await _rows(
            config,
            "SELECT content, delivered_world_time FROM public.cli_sim_deliveries WHERE kind = 'message'",
        ) == [(_TEXT, _SENT_AT)]


async def test_repeated_reconciliation_timeouts_stop_at_the_durable_limit(
    database_factory: DatabaseFactory,
) -> None:
    start = _SENT_AT - typing_time(_TEXT, jitter_seconds=0)
    config = _configured((await database_factory(as_of=start)).config, interval=1, timeout=1)
    await switch_mode(config, "normal")
    lookups: list[datetime] = []
    # The actual channel receipt remains unavailable through the limit and restart.
    visible_at = _SENT_AT + timedelta(days=1)
    async with _running(config, lookups, send=True, timeout=True, visible_at=visible_at) as (
        life,
        clock,
    ):
        life.submit(Inbound("小周", "你在哪，明天要干嘛"))
        await clock.advance_to(_SENT_AT + timedelta(minutes=90))
        assert len(lookups) == 12
        assert await _lookup_state(config) == [
            ("done", lookups[-1], 12, "unverified", "reserved", None)
        ]

    async with _running(config, lookups, timeout=True, visible_at=visible_at) as (_, clock):
        await clock.advance(timedelta(minutes=10))
        assert len(lookups) == 12
        assert await _lookup_state(config) == [
            ("done", lookups[-1], 12, "unverified", "reserved", None)
        ]


async def test_claimed_same_text_receipt_does_not_end_reconciliation(
    database_factory: DatabaseFactory,
) -> None:
    text = "好"
    start = _SENT_AT - typing_time(text, jitter_seconds=0)
    config = _configured((await database_factory(as_of=start)).config, interval=10)
    first_due = _SENT_AT + timedelta(seconds=10)
    retry_at = first_due + timedelta(seconds=20)
    delayed: Receipt | None = None
    lookups: list[tuple[datetime, tuple[str, ...]]] = []

    async def remember_delivery(receipt: Receipt) -> None:
        nonlocal delayed
        delayed = receipt

    class _Phone(CliSim):
        async def find_sent(
            self, conversation: Conversation, text: str, after: datetime, client_ref: UUID
        ) -> tuple[Receipt, ...]:
            candidates = await super().find_sent(conversation, text, after, client_ref)
            now = self._clock.now()
            if now < retry_at:
                candidates = tuple(receipt for receipt in candidates if receipt != delayed)
            lookups.append((now, tuple(receipt.channel_receipt for receipt in candidates)))
            return candidates

    reply = Response(
        ChatOutput(
            reply="now",
            inner_thought="回她一句",
            messages=[MessageDraft(key="a", text=text)],
        ).model_dump_json(),
        "stop",
    )
    await switch_mode(config, "normal")
    life = await start_runtime(
        config,
        provider_factory=lambda clock: FakeProvider(clock, [reply, reply]),
        channel_factory=lambda clock: _Phone(
            config,
            clock,
            echo_client_ref=False,
            send_steps=[SendStep(outcome="uncertain", after_delivery=remember_delivery)],
        ),
    )
    state = """
        SELECT m.status, m.due_world_time, m.reconcile_attempts, o.status, o.channel_receipt
        FROM public.mailbox m JOIN public.outbox o ON m.ref = o.outbox_id::text
        WHERE m.kind = 'reconcile'
    """
    history = """
        SELECT o.channel_receipt FROM public.messages m JOIN public.outbox o USING (outbox_id)
        WHERE m.direction = 'outbound' ORDER BY m.sent_world_time
    """
    try:
        assert isinstance(life.clock, SimClock)
        life.submit(Inbound("小周", "那就明天见"))
        await life.clock.advance_to(_SENT_AT)
        assert delayed is not None
        life.submit(Inbound("小周", "到时候见哦"))
        await life.clock.advance_to(first_due)
        [(claimed,)] = await _rows(config, history)
        assert lookups == [(first_due, (claimed,))]
        assert await _rows(config, state) == [("pending", retry_at, 1, "unverified", None)]

        await life.clock.advance_to(retry_at + timedelta(minutes=1))
        assert lookups == [(first_due, (claimed,)), (retry_at, (delayed.channel_receipt, claimed))]
        assert await _rows(config, state) == [
            ("done", retry_at, 2, "sent", delayed.channel_receipt)
        ]
        assert await _rows(config, history) == [(delayed.channel_receipt,), (claimed,)]
    finally:
        await life.stop()


async def test_reconciliation_definitive_failure_releases_reservation(
    database_factory: DatabaseFactory,
) -> None:
    start = _SENT_AT - typing_time(_TEXT, jitter_seconds=0)
    config = _configured((await database_factory(as_of=start)).config, interval=10)
    await switch_mode(config, "normal")
    lookups: list[datetime] = []
    async with _running(config, lookups, send=True, failed=True) as (life, clock):
        life.submit(Inbound("小周", "你在哪，明天要干嘛"))
        await clock.advance_to(_SENT_AT)
        assert await _lookup_state(config) == [
            ("pending", _SENT_AT + timedelta(seconds=10), 0, "unverified", "reserved", None)
        ]
        await clock.advance(timedelta(minutes=1))
        assert lookups == [_SENT_AT + timedelta(seconds=10)]
        assert await _lookup_state(config) == [("done", lookups[0], 1, "failed", "released", None)]
        assert await _rows(config, "SELECT intention_key FROM public.planned_intentions") == []
