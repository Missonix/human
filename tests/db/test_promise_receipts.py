from collections.abc import Coroutine
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

import pytest
from psycopg.types.json import Jsonb

from human.channels.base import Conversation, Receipt
from human.channels.cli_sim import CliSim, SendStep
from human.config import Config
from human.core.clock import TZ, SimClock
from human.core.events import EventType
from human.core.ids import new_id, new_trace_id
from human.core.rng import Rng
from human.promises.dates import PromiseDateRules
from human.store.chat import ChatStore, Inbound, read_character, save_inbound
from human.store.chat_outbox import (
    confirm_sent,
    fail_send,
    load_outbox,
    matching_receipt,
    prepare_reconcile,
)
from human.store.db import connect

pytestmark = pytest.mark.asyncio

_MONDAY = datetime(2026, 11, 30, tzinfo=TZ)
_TEXT = "我到时候来问你"


async def _drive[T](clock: SimClock, operation: Coroutine[Any, Any, T]) -> T:
    task = clock.spawn(operation, name="核对答应送达")
    await clock.advance(timedelta())
    return task.result()


def _promise(topic: str, when_text: str, basis: datetime, offset: int = 60) -> dict[str, object]:
    return {
        "topic": topic,
        "when_text": when_text,
        "validation_basis": basis.isoformat(),
        "date_rules": PromiseDateRules(today_offset_minutes=offset).model_dump(mode="json"),
    }


async def _start_outbox(
    store: ChatStore,
    clock: SimClock,
    reservations: list[tuple[str, dict[str, object]]],
) -> UUID:
    thought_id, batch_id, decision_id, outbox_id = (new_id() for _ in range(4))
    async with store.transaction(clock, "准备真实送达前的发件箱条目") as tx:
        await save_inbound(tx, Inbound("小纪", "记得问我"), Rng(1).stream("read"))
        row = await (
            await tx.conn.execute(
                """
                SELECT conversation_id, version, peer_person_id FROM public.conversations
                WHERE character_id = %s
                """,
                (tx.character_id,),
            )
        ).fetchone()
        assert row is not None
        room_id, version, peer_id = row
        await tx.conn.execute(
            """
            INSERT INTO public.thoughts (
                thought_id, character_id, conversation_id, trigger_kind, trigger_ref,
                based_on_version, read_watermark_seq, read_world_time, trace_id, status, result
            ) VALUES (%s, %s, %s, 'read', %s, %s, 0, %s, %s, 'done', '{}')
            """,
            (thought_id, tx.character_id, room_id, str(version), version, tx.now, new_trace_id()),
        )
        await tx.conn.execute(
            """
            INSERT INTO public.decision_records (
                decision_id, character_id, trace_id, world_time, trigger_kind,
                input_snapshot, decision, persona_version, prompt_version, params_version
            ) VALUES (%s, %s, %s, %s, 'read', '{}', '{}', 'test', 'test', 'test')
            """,
            (decision_id, tx.character_id, new_trace_id(), tx.now),
        )
        await tx.conn.execute(
            """
            INSERT INTO public.batches (
                batch_id, character_id, conversation_id, thought_id,
                based_on_version, started_version, status
            ) VALUES (%s, %s, %s, %s, %s, %s, 'sending')
            """,
            (batch_id, tx.character_id, room_id, thought_id, version, version),
        )
        await tx.conn.execute(
            """
            INSERT INTO public.outbox (
                outbox_id, character_id, batch_id, seq_in_batch, source_message_key,
                conversation_id, channel, content, typing_seconds, planned_world_time,
                send_started_world_time, status, decision_id, required_visibility_scope,
                required_source_scene, required_audience_ids
            ) VALUES (%s, %s, %s, 1, 'm1', %s, 'cli_sim', %s, 0, %s, %s, 'sending', %s,
                      'audience', 'private', %s)
            """,
            (
                outbox_id,
                tx.character_id,
                batch_id,
                room_id,
                _TEXT,
                tx.now,
                tx.now,
                decision_id,
                [peer_id],
            ),
        )
        for kind, payload in reservations:
            await tx.conn.execute(
                """
                INSERT INTO public.reservations (
                    reservation_id, character_id, batch_id, outbox_id, kind, payload, status
                ) VALUES (%s, %s, %s, %s, %s, %s, 'reserved')
                """,
                (new_id(), tx.character_id, batch_id, outbox_id, kind, Jsonb(payload)),
            )
    return outbox_id


async def _confirm(store: ChatStore, clock: SimClock, outbox_id: UUID, receipt: Receipt) -> None:
    async with store.transaction(clock, "应用送达回执") as tx:
        assert await confirm_sent(tx, outbox_id, receipt)


@pytest.mark.parametrize(
    ("started", "when_text", "reconcile_at", "due"),
    [
        (
            _MONDAY + timedelta(hours=24, seconds=-1),
            "明天",
            None,
            _MONDAY + timedelta(days=2, hours=20),
        ),
        (
            _MONDAY + timedelta(hours=23, seconds=-2),
            "明天",
            _MONDAY + timedelta(days=1, hours=1),
            _MONDAY + timedelta(days=1, hours=20),
        ),
        (
            _MONDAY + timedelta(hours=20, seconds=-1),
            "今天晚上",
            None,
            _MONDAY + timedelta(hours=20),
        ),
    ],
    ids=["delivery-crosses-midnight", "reconcile-next-day", "fallback-to-validation-time"],
)
async def test_promise_uses_delivery_time_or_falls_back_to_validation_time(
    sandbox_database: Config,
    started: datetime,
    when_text: str,
    reconcile_at: datetime | None,
    due: datetime,
) -> None:
    character_id, _ = await read_character(sandbox_database)
    store = ChatStore(sandbox_database, character_id)
    clock = SimClock(started)
    delay = timedelta(seconds=2)
    channel = CliSim(sandbox_database, clock, send_steps=[SendStep(delay=delay)])
    address = Conversation(character_id, "cli_sim", "jiang-haiyi", "小纪")
    try:
        await clock.advance(timedelta())
        outbox_id = await _drive(
            clock,
            _start_outbox(
                store,
                clock,
                [("promise", _promise("面试", when_text, started))],
            ),
        )
        send = clock.spawn(channel.send(address, _TEXT, outbox_id), name="发送答应")
        await clock.advance(delay)
        receipt = send.result()
        assert receipt.delivered_world_time == started + delay
        async with connect(sandbox_database) as conn:
            assert (
                await (await conn.execute("SELECT promise_id FROM public.promises")).fetchone()
                is None
            )
        if reconcile_at is not None:

            async def delay_receipt() -> None:
                async with store.transaction(clock, "登记渠道没有即时确认") as tx:
                    await fail_send(tx, await load_outbox(tx, outbox_id), uncertain=True)

            await _drive(clock, delay_receipt())
            await clock.advance_to(reconcile_at)

            async def reconcile() -> None:
                receipts = await channel.find_sent(address, _TEXT, started, outbox_id)
                async with store.transaction(clock, "次日对账") as tx:
                    delivery = await prepare_reconcile(tx, outbox_id)
                    assert delivery is not None
                    found = await matching_receipt(tx, delivery, receipts, exact=True)
                    assert found == receipt
                    assert await confirm_sent(tx, outbox_id, found)

            await _drive(clock, reconcile())
        else:
            await _drive(clock, _confirm(store, clock, outbox_id, receipt))
        async with connect(sandbox_database) as conn:
            assert await (
                await conn.execute("SELECT due_world_time, status FROM public.promises")
            ).fetchall() == [(due, "pending")]
            assert await (
                await conn.execute(
                    "SELECT due_world_time, status FROM public.mailbox WHERE kind = 'promise_due'"
                )
            ).fetchall() == [(due, "pending")]
    finally:
        await clock.close()


async def test_promise_receipts_keep_sources_and_facts_and_use_reserved_rules(
    sandbox_database: Config,
) -> None:
    character_id, _ = await read_character(sandbox_database)
    started = _MONDAY + timedelta(hours=19)
    clock = SimClock(started)
    original = ChatStore(sandbox_database, character_id)
    try:
        await clock.advance(timedelta())
        first = await _drive(
            clock,
            _start_outbox(
                original,
                clock,
                [
                    ("promise", _promise(" ＡＢ　面试 ", "今晚", started, offset=2)),
                    ("promise", _promise("改天再聊", "看情况", started)),
                    ("detail", {"text": "她已经看过消息"}),
                ],
            ),
        )
        config = sandbox_database.model_copy(
            update={
                "runtime": sandbox_database.runtime.model_copy(
                    update={
                        "promise_dates": PromiseDateRules(today_offset_minutes=120),
                    }
                ),
            }
        )
        store = ChatStore(config, character_id)
        channel = CliSim(config, clock)
        address = Conversation(character_id, "cli_sim", "jiang-haiyi", "小纪")
        receipt = await _drive(clock, channel.send(address, _TEXT, first))
        await _drive(clock, _confirm(store, clock, first, receipt))
        await _drive(clock, _confirm(store, clock, first, receipt))

        second = await _drive(
            clock, _start_outbox(store, clock, [("promise", _promise("aB面试", "今晚", started))])
        )
        second_receipt = await _drive(clock, channel.send(address, _TEXT, second))
        await _drive(clock, _confirm(store, clock, second, second_receipt))
        async with connect(config) as conn:
            assert await (
                await conn.execute("SELECT topic, topic_key, due_world_time FROM public.promises")
            ).fetchall() == [(" ＡＢ　面试 ", "ab面试", started + timedelta(minutes=2))]
            assert await (
                await conn.execute("SELECT count(*) FROM public.promise_sources")
            ).fetchone() == (2,)
            assert await (
                await conn.execute("SELECT count(*) FROM public.mailbox WHERE kind = 'promise_due'")
            ).fetchone() == (1,)
            assert await (
                await conn.execute(
                    "SELECT status FROM public.reservations WHERE payload->>'when_text' = '看情况'"
                )
            ).fetchall() == [("released",)]
            assert await (await conn.execute("SELECT text FROM public.self_facts")).fetchall() == [
                ("她已经看过消息",)
            ]
            assert await (
                await conn.execute(
                    "SELECT event_type FROM public.domain_events WHERE event_type = ANY(%s) ORDER BY seq",
                    ([EventType.PROMISE_DATE_UNRESOLVED, EventType.PROMISE_DEDUPLICATED],),
                )
            ).fetchall() == [("life.promise_date_unresolved",), ("life.promise_deduplicated",)]
            assert await (
                await conn.execute("SELECT count(*) FROM public.outbox WHERE status = 'sent'")
            ).fetchone() == (2,)
    finally:
        await clock.close()


@pytest.mark.parametrize("kind", ["promise", "care"])
async def test_bad_historical_topic_does_not_roll_back_an_accepted_receipt(
    sandbox_database: Config, kind: str
) -> None:
    character_id, _ = await read_character(sandbox_database)
    started = _MONDAY + timedelta(hours=19)
    clock = SimClock(started)
    store = ChatStore(sandbox_database, character_id)
    channel = CliSim(sandbox_database, clock)
    address = Conversation(character_id, "cli_sim", "jiang-haiyi", "小纪")
    try:
        await clock.advance(timedelta())
        outbox = await _drive(
            clock,
            _start_outbox(
                store,
                clock,
                [
                    (kind, _promise("🏀", "明天", started)),
                    ("promise", _promise("面试", "明天", started)),
                    ("detail", {"text": "已经回了消息"}),
                ],
            ),
        )
        receipt = await _drive(clock, channel.send(address, _TEXT, outbox))
        await _drive(clock, _confirm(store, clock, outbox, receipt))
        await _drive(clock, _confirm(store, clock, outbox, receipt))
        async with connect(sandbox_database) as conn:
            assert await (
                await conn.execute(
                    "SELECT status,channel_receipt FROM public.outbox WHERE outbox_id = %s",
                    (outbox,),
                )
            ).fetchall() == [("sent", receipt.channel_receipt)]
            assert await (
                await conn.execute(
                    "SELECT content FROM public.messages WHERE outbox_id = %s", (outbox,)
                )
            ).fetchall() == [(_TEXT,)]
            assert await (
                await conn.execute(
                    "SELECT payload->>'topic',status FROM public.reservations "
                    "WHERE outbox_id = %s AND kind IN ('promise', 'care') ORDER BY status DESC",
                    (outbox,),
                )
            ).fetchall() == [("🏀", "released"), ("面试", "committed")]
            assert await (await conn.execute("SELECT topic FROM public.promises")).fetchall() == [
                ("面试",)
            ]
            assert await (await conn.execute("SELECT text FROM public.self_facts")).fetchall() == [
                ("已经回了消息",)
            ]
            assert await (
                await conn.execute(
                    "SELECT count(*) FROM public.domain_events WHERE event_type = %s",
                    (EventType.PROMISE_RESERVATION_REJECTED,),
                )
            ).fetchone() == (1,)
    finally:
        await clock.close()
