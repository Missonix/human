from collections.abc import Coroutine
from datetime import date, datetime, timedelta
from typing import Any
from uuid import UUID

import pytest
from conftest import DatabaseFactory
from psycopg.types.json import Jsonb

from human.channels.base import SendFailed, SendUncertain
from human.channels.cli_sim import CliSim, SendStep
from human.config import Config
from human.core.clock import TZ, SimClock
from human.core.ids import new_id, new_trace_id
from human.core.rng import Rng
from human.llm.provider import FakeProvider, Response
from human.llm.service import LLM
from human.mind.chat import (
    ChatOutput,
    FuturePlanDraft,
    MessageDraft,
    NewDetail,
    PromiseSnapshot,
    chat_output_for,
)
from human.runtime.life import switch_mode
from human.runtime.world_jobs import Perception, run_world_job
from human.store.chat import ChatStore, Inbound, read_character, save_inbound
from human.store.chat_outbox import (
    begin_send,
    cancel_batch,
    confirm_sent,
    fail_send,
    load_outbox,
    matching_receipt,
    prepare_reconcile,
    process_thought_done,
)
from human.store.db import connect
from human.store.world import (
    active_schedule_block,
    apply_world_job,
    chat_world_context,
    claim_world_job,
    dispatch_world_alarm,
    finish_world_job,
    recover_jobs,
)
from human.store.world_commitments import backfill_anchors, render_block_anchors
from human.world.anchors import StateKind
from human.world.job_outputs import BlockActualSummary
from human.world.schedule import ScheduleBlock

pytestmark = pytest.mark.asyncio


async def _drive[T](clock: SimClock, work: Coroutine[Any, Any, T]) -> T:
    task = clock.spawn(work, name="核对世界送达承诺")
    await clock.advance(timedelta())
    return task.result()


async def _store(config: Config) -> ChatStore:
    await switch_mode(config, "normal")
    character_id, _ = await read_character(config)
    return ChatStore(config, character_id)


def _reply(
    text: str,
    *,
    when: str | None = None,
    plan_text: str = "周六回家",
    location_hint: str = "家里",
    snapshot: PromiseSnapshot | None = None,
) -> ChatOutput:
    plans = (
        [
            FuturePlanDraft(
                message_key="m1", when_text=when, plan_text=plan_text, location_hint=location_hint
            )
        ]
        if when is not None
        else []
    )
    output = chat_output_for(snapshot) if snapshot is not None else ChatOutput
    return output(
        reply="now",
        inner_thought="回一句",
        messages=[MessageDraft(key="m1", text=text)],
        future_plans=plans,
    )


async def _insert_legacy_plan(
    config: Config, outbox_id: UUID, when: str, plan_text: str, *, location_hint: str | None = None
) -> None:
    async with connect(config) as conn:
        inserted = await conn.execute(
            """
            INSERT INTO public.reservations (
                reservation_id, character_id, batch_id, outbox_id, kind, payload, status
            )
            SELECT %s, character_id, batch_id, outbox_id, 'plan', %s, 'reserved'
            FROM public.outbox WHERE outbox_id = %s
            """,
            (
                new_id(),
                Jsonb(
                    {
                        "message_key": "m1",
                        "when_text": when,
                        "plan_text": plan_text,
                        "location_hint": location_hint,
                        "date_rules": config.runtime.promise_dates.model_dump(mode="json"),
                    }
                ),
                outbox_id,
            ),
        )
        assert inserted.rowcount == 1


async def _plan(
    store: ChatStore,
    clock: SimClock,
    peer: str,
    question: str,
    reply: ChatOutput,
    *,
    input_snapshot: dict[str, object] | None = None,
    self_account: str | None = None,
) -> UUID:
    thought_id = new_id()
    async with store.transaction(clock, "结算思考输出") as tx:
        await save_inbound(
            tx, Inbound(peer, question, self_account=self_account), Rng(42).stream("read")
        )
        room = await (
            await tx.conn.execute(
                """
                SELECT conversation_id, version FROM public.conversations
                WHERE character_id = %s AND channel_conversation_key = %s AND self_account = %s
                """,
                (tx.character_id, peer, self_account or tx.config.character),
            )
        ).fetchone()
        assert room is not None
        room_id, version = room
        if input_snapshot is None:
            input_snapshot = PromiseSnapshot(
                due_promises=[], validation_basis=tx.now, date_rules=tx.config.runtime.promise_dates
            ).model_dump(mode="json")
        await tx.conn.execute(
            """
            INSERT INTO public.thoughts (
                thought_id, character_id, conversation_id, trigger_kind, trigger_ref,
                based_on_version, read_watermark_seq, read_world_time, finished_world_time,
                trace_id, input_snapshot, status, result
            ) VALUES (%s, %s, %s, 'read', %s, %s, 1, %s, %s, %s, %s, 'done', %s)
            """,
            (
                thought_id,
                tx.character_id,
                room_id,
                str(version),
                version,
                tx.now,
                tx.now,
                new_trace_id(),
                Jsonb(input_snapshot),
                Jsonb({"output": reply.model_dump(mode="json"), "model": "fake", "call_ids": []}),
            ),
        )
        await tx.schedule(room_id, "thought_done", str(thought_id))
        item = await (
            await tx.conn.execute(
                "SELECT mailbox_id FROM public.mailbox WHERE kind = 'thought_done' AND ref = %s",
                (str(thought_id),),
            )
        ).fetchone()
        assert item is not None
        await process_thought_done(tx, await tx.mail(item[0]), Rng(42))
        row = await (
            await tx.conn.execute(
                """
                SELECT outbox_id FROM public.outbox JOIN public.batches USING (batch_id)
                WHERE thought_id = %s
                """,
                (thought_id,),
            )
        ).fetchone()
        assert row is not None
        outbox_id: UUID = row[0]
        return outbox_id


async def _send(store: ChatStore, clock: SimClock, phone: CliSim, outbox_id: UUID) -> None:
    async with store.transaction(clock, "开始发件") as tx:
        delivery = await begin_send(tx, outbox_id)
    assert delivery is not None
    try:
        receipt = await phone.send(delivery.conversation, delivery.entry.content, outbox_id)
    except (SendFailed, SendUncertain) as error:
        async with store.transaction(clock, "记录渠道未确认") as tx:
            await fail_send(tx, delivery.entry, uncertain=isinstance(error, SendUncertain))
    else:
        async with store.transaction(clock, "记录渠道回执") as tx:
            assert await confirm_sent(tx, outbox_id, receipt)


async def _reconcile(store: ChatStore, clock: SimClock, phone: CliSim, outbox_id: UUID) -> None:
    async with store.transaction(clock, "准备对账") as tx:
        delivery = await prepare_reconcile(tx, outbox_id)
    assert delivery is not None
    receipts = await phone.find_sent(
        delivery.conversation, delivery.entry.content, delivery.started_at, outbox_id
    )
    async with store.transaction(clock, "对账并重复应用同一回执") as tx:
        receipt = await matching_receipt(tx, delivery, receipts, exact=True)
        assert receipt is not None
        assert await confirm_sent(tx, outbox_id, receipt)
        assert await confirm_sent(tx, outbox_id, receipt)


async def test_plan_reservations_follow_receipts_and_move_only_future_blocks(
    database_factory: DatabaseFactory,
) -> None:
    sent_at = datetime(2026, 12, 11, 23, 59, tzinfo=TZ)
    reconcile_at = datetime(2026, 12, 12, 11, tzinfo=TZ)
    config = (await database_factory(as_of=sent_at)).config
    store = await _store(config)
    clock = SimClock(sent_at)
    phone = CliSim(
        config, clock, send_steps=[SendStep(outcome="failed"), SendStep(outcome="uncertain")]
    )
    try:
        await clock.advance(timedelta())
        cancelled = await _drive(
            clock, _plan(store, clock, "甲", "什么时候回去", _reply("周六回家", when="周六"))
        )
        failed = await _drive(
            clock, _plan(store, clock, "乙", "什么时候回去", _reply("周六回家", when="周六"))
        )
        snapshot = PromiseSnapshot(
            due_promises=[], validation_basis=sent_at, date_rules=config.runtime.promise_dates
        )
        pending = await _drive(
            clock,
            _plan(
                store,
                clock,
                "丙",
                "什么时候回去",
                _reply("明天周六回家", when="明天", snapshot=snapshot),
            ),
        )

        async def cancel() -> None:
            async with store.transaction(clock, "撤销未发送的计划") as tx:
                entry = await load_outbox(tx, cancelled)
                await cancel_batch(tx, entry.batch_id, "version")

        await _drive(clock, cancel())
        await _drive(clock, _send(store, clock, phone, failed))
        await _drive(clock, _send(store, clock, phone, pending))
        async with connect(config) as conn:
            statuses = await (
                await conn.execute(
                    """
                    SELECT o.status, r.status
                    FROM public.reservations r JOIN public.outbox o USING (outbox_id)
                    WHERE r.kind = 'plan' ORDER BY o.outbox_id
                    """
                )
            ).fetchall()
            assert statuses == [
                ("cancelled", "released"),
                ("failed", "released"),
                ("unverified", "reserved"),
            ]
            assert (
                await (
                    await conn.execute("SELECT intention_key FROM public.planned_intentions")
                ).fetchall()
                == []
            )

        await clock.advance_to(reconcile_at)

        async def finish_due_world_jobs() -> None:
            async with store.transaction(clock, "推进到对账日已排班状态") as tx:
                pack = config.character_pack
                await recover_jobs(tx.conn, tx.character_id, tx.now)
                while True:
                    if await dispatch_world_alarm(tx.conn, tx.character_id, pack, tx.now):
                        continue
                    job = await claim_world_job(tx.conn, tx.character_id, tx.now)
                    if job is None:
                        break
                    await finish_world_job(tx.conn, job.job_id, {}, tx.now)
                    assert await apply_world_job(tx.conn, tx.character_id, pack, tx.now)

        await _drive(clock, finish_due_world_jobs())
        async with connect(config) as conn:
            started_before = await (
                await conn.execute(
                    """
                    SELECT block_id, data FROM public.schedule_blocks
                    WHERE wake_date = %s AND start_at <= %s ORDER BY start_at
                    """,
                    (reconcile_at.date(), reconcile_at),
                )
            ).fetchall()
            assert started_before

        await _drive(clock, _reconcile(store, clock, phone, pending))
        async with connect(config) as conn:
            rows = await (
                await conn.execute(
                    """
                    SELECT i.target_date, i.confirmed_at, i.status, r.status
                    FROM public.planned_intentions i
                    JOIN public.reservations r ON r.reservation_id = i.source_reservation_id
                    """
                )
            ).fetchall()
            assert rows == [(date(2026, 12, 12), sent_at, "scheduled", "committed")]
            assert await (
                await conn.execute(
                    """
                    SELECT data ->> 'title' FROM public.schedule_blocks
                    WHERE wake_date = %s AND start_at > %s AND data ->> 'kind' = 'intention'
                    """,
                    (reconcile_at.date(), reconcile_at),
                )
            ).fetchall() == [("周六回家",)]
            assert (
                await (
                    await conn.execute(
                        """
                    SELECT block_id, data FROM public.schedule_blocks
                    WHERE wake_date = %s AND start_at <= %s ORDER BY start_at
                    """,
                        (reconcile_at.date(), reconcile_at),
                    )
                ).fetchall()
                == started_before
            )
    finally:
        await clock.close()


async def test_confirmed_receipt_revalidates_legacy_plan_bindings(
    database_factory: DatabaseFactory,
) -> None:
    at = datetime(2026, 12, 11, 14, tzinfo=TZ)
    config = (await database_factory(as_of=at)).config
    store = await _store(config)
    clock = SimClock(at)
    phone = CliSim(config, clock, send_steps=[SendStep(outcome="uncertain")] * 3)
    try:
        await clock.advance(timedelta())
        wrong_action = await _drive(
            clock,
            _plan(
                store,
                clock,
                "甲",
                "去哪儿",
                _reply("我明天回家，后天去医院", when="明天", plan_text="回家"),
            ),
        )
        wrong_place = await _drive(
            clock,
            _plan(
                store,
                clock,
                "乙",
                "去哪儿",
                _reply("明天去书店", when="明天", plan_text="去书店", location_hint="书店"),
            ),
        )
        purpose_as_place = await _drive(
            clock,
            _plan(
                store,
                clock,
                "丙",
                "去哪儿",
                _reply(
                    "我明天去博物馆里顺便再参观展厅",
                    when="明天",
                    plan_text="去博物馆里顺便再参观展厅",
                    location_hint="博物馆",
                ),
            ),
        )
        for outbox_id in (wrong_action, wrong_place, purpose_as_place):
            await _drive(clock, _send(store, clock, phone, outbox_id))
        async with connect(config) as conn, conn.transaction():
            # Reproduce payloads admitted by the old draft validator while delivery was unknown.
            for outbox_id, field, value in (
                (wrong_action, "plan_text", "去医院"),
                (wrong_place, "location_hint", "医院"),
                (purpose_as_place, "location_hint", "博物馆里顺便再参观展厅"),
            ):
                await conn.execute(
                    """
                    UPDATE public.reservations SET payload = jsonb_set(payload, %s, to_jsonb(%s::text))
                    WHERE outbox_id = %s AND kind = 'plan' AND status = 'reserved'
                    """,
                    ([field], value, outbox_id),
                )
        for outbox_id in (wrong_action, wrong_place, purpose_as_place):
            await _drive(clock, _reconcile(store, clock, phone, outbox_id))
        async with connect(config) as conn:
            assert dict(
                await (
                    await conn.execute(
                        """
                        SELECT r.outbox_id, r.status FROM public.reservations r JOIN public.outbox o
                        USING (outbox_id) WHERE r.kind = 'plan' AND o.status = 'sent'
                        """
                    )
                ).fetchall()
            ) == {
                wrong_action: "released",
                wrong_place: "committed",
                purpose_as_place: "committed",
            }
            assert set(
                await (
                    await conn.execute(
                        "SELECT data->>'plan_text', data->>'location_hint' FROM public.planned_intentions"
                    )
                ).fetchall()
            ) == {("去书店", None), ("去博物馆里顺便再参观展厅", None)}
    finally:
        await clock.close()


async def test_receipt_archives_only_plans_grounded_in_the_delivered_message(
    database_factory: DatabaseFactory,
) -> None:
    at = datetime(2026, 12, 11, 10, tzinfo=TZ)
    config = (await database_factory(as_of=at)).config
    store = await _store(config)
    clock = SimClock(at)
    cases = [
        ("我明天回家吃饭", "明天", "回家", "committed"),
        ("你明天有空的话，我明天去书店", "明天", "去书店", "released"),
        ("若你有空，我明天去书店", "明天", "去书店", "released"),
        ("你若有空，我明天去书店", "明天", "去书店", "released"),
        ("我若无事，我明天去书店", "明天", "去书店", "released"),
        ("我明天去书店，如果我没课的话", "明天", "去书店", "released"),
        ("我明天去书店，你方便的话就来，我可能不去", "明天", "去书店", "released"),
        ("我明天去书店，你方便的话就来，但我可能不去", "明天", "去书店", "released"),
        ("我明天去书店，你方便的话就来，但我明天可能不去", "明天", "去书店", "released"),
        ("我明天去书店，你方便的话就来。但我明天可能不去", "明天", "去书店", "released"),
        ("我明天去书店，你方便的话就来。不过我明天不去书店了", "明天", "去书店", "released"),
        ("我明天去书店。我后天去医院，但我不去了", "后天", "去医院", "released"),
        ("我明天去书店。我后天去医院，但我后天不去医院了", "后天", "去医院", "released"),
        ("我明天上午去书店。我明天上午不去书店", "明天上午", "去书店", "released"),
        ("我明天上午去书店。我明天不去书店了", "明天上午", "去书店", "released"),
        ("我明天去书店，你方便的话就来，不然我也不去了", "明天", "去书店", "released"),
        ("明天去医院的是我室友", "明天", "去医院的是我室友", "released"),
        ("明天去医院的就是我室友", "明天", "去医院的就是我室友", "released"),
        ("我明天要见的那位同学，后天去医院", "后天", "去医院", "released"),
        ("明天周一回家", "明天", "回家", "released"),
        ("我明天去医院对面等你，不进医院", "明天", "去医院", "released"),
        ("我明天去医院对面打印店复印材料", "明天", "去医院", "released"),
        ("我明天去医院对面的打印店复印材料", "明天", "去医院", "released"),
        ("收到", "随时", "去医院", "released"),
    ]
    phone = CliSim(config, clock, send_steps=[SendStep(outcome="uncertain")] * len(cases))
    try:
        await clock.advance(timedelta())
        expected = {}
        for index, (text, when, plan_text, status) in enumerate(cases):
            outbox_id = await _drive(
                clock, _plan(store, clock, f"同学{index}", "有新消息吗", _reply(text))
            )
            await _drive(clock, _send(store, clock, phone, outbox_id))
            # Insert rows admitted by the old validator after an uncertain delivery.
            await _insert_legacy_plan(config, outbox_id, when, plan_text)
            await _drive(clock, _reconcile(store, clock, phone, outbox_id))
            expected[outbox_id] = status

        async with connect(config) as conn:
            rows = await (
                await conn.execute(
                    """
                    SELECT r.outbox_id, r.status FROM public.reservations r JOIN public.outbox o
                    USING (outbox_id) WHERE r.kind = 'plan' AND o.status = 'sent'
                    """
                )
            ).fetchall()
            assert dict(rows) == expected
            assert await (
                await conn.execute(
                    """
                    SELECT target_date, data->>'plan_text', status FROM public.planned_intentions
                    """
                )
            ).fetchall() == [(at.date() + timedelta(days=1), "回家", "confirmed")]
    finally:
        await clock.close()


async def test_send_rechecks_legacy_conditionals_clefts_and_calendar_aliases(
    database_factory: DatabaseFactory,
) -> None:
    at = datetime(2026, 12, 11, 10, tzinfo=TZ)
    config = (await database_factory(as_of=at)).config
    store = await _store(config)
    clock = SimClock(at)
    cases = [
        ("若你有空，我明天去书店", "明天", "去书店", None),
        ("你若有空，我明天去书店", "明天", "去书店", None),
        ("我若无事，我明天去书店", "明天", "去书店", None),
        ("我明天去书店，如果我没课的话", "明天", "去书店", None),
        ("我明天去书店，你方便的话就来，我可能不去", "明天", "去书店", None),
        ("我明天去书店，你方便的话就来，但我可能不去", "明天", "去书店", None),
        ("我明天去书店，你方便的话就来，但我明天可能不去", "明天", "去书店", None),
        ("我明天去书店，你方便的话就来。但我明天可能不去", "明天", "去书店", "书店"),
        ("我明天去书店，你方便的话就来。不过我明天不去书店了", "明天", "去书店", "书店"),
        ("我明天去书店。我后天去医院，但我不去了", "后天", "去医院", "医院"),
        ("我明天去书店。我后天去医院，但我后天不去医院了", "后天", "去医院", "医院"),
        ("我明天上午去书店。我明天上午不去书店", "明天上午", "去书店", "书店"),
        ("我明天上午去书店。我明天不去书店了", "明天上午", "去书店", "书店"),
        ("我明天去书店，你方便的话就来，不然我也不去了", "明天", "去书店", None),
        ("明天去医院的就是我室友", "明天", "去医院的就是我室友", None),
        ("我明天要见的那位同学，后天去医院", "后天", "去医院", "医院"),
        ("明天周一回家", "明天", "回家", None),
        ("今晚（周五晚上）回家", "今晚", "回家", None),
        ("我明天去博物馆参观展厅", "明天", "去博物馆参观展厅", "博物馆参观展厅"),
        ("我明天去博物馆里参观展厅", "明天", "去博物馆里参观展厅", "博物馆里参观展厅"),
        (
            "我明天去博物馆里顺便再参观展厅",
            "明天",
            "去博物馆里顺便再参观展厅",
            "博物馆里顺便再参观展厅",
        ),
        ("我明天去医院对面打印店复印材料", "明天", "去医院", "医院"),
        ("我明天去医院对面的打印店复印材料", "明天", "去医院", "医院"),
        ("我明天去医院对面打印店复印材料", "明天", "去医院对面打印店复印材料", "医院"),
        ("我明天去医院对面等你，不进医院", "明天", "去医院", "医院"),
        ("我明天去医院对面等你，不进医院", "明天", "去医院对面等你", "医院"),
        ("我明天去联系医院", "明天", "去联系医院", "联系医院"),
    ]
    try:
        await clock.advance(timedelta())
        outbox_ids = []
        for index, (text, when, plan_text, location) in enumerate(cases):
            outbox_id = await _drive(
                clock, _plan(store, clock, f"同学{index}", "你明天有什么安排", _reply(text))
            )
            await _insert_legacy_plan(config, outbox_id, when, plan_text, location_hint=location)
            outbox_ids.append(outbox_id)

        async def reject_legacy_plans() -> None:
            async with store.transaction(clock, "发送前复核旧打算") as tx:
                for outbox_id in outbox_ids:
                    assert await begin_send(tx, outbox_id) is None

        await _drive(clock, reject_legacy_plans())
        async with connect(config) as conn:
            rows = await (
                await conn.execute(
                    """
                    SELECT o.outbox_id, o.status, r.status FROM public.outbox o
                    JOIN public.reservations r USING (outbox_id)
                    WHERE r.kind = 'plan'
                    """
                )
            ).fetchall()
            assert set(rows) == {(entry, "cancelled", "released") for entry in outbox_ids}
    finally:
        await clock.close()


async def test_send_and_receipt_recheck_withdrawals_and_keep_independent_plans(
    database_factory: DatabaseFactory,
) -> None:
    at = datetime(2026, 12, 11, 8, tzinfo=TZ)
    config = (await database_factory(as_of=at)).config
    store = await _store(config)
    clock = SimClock(at)
    cases = [
        ("我打算明天去书店。我明天去书店，不过算了不去了", "明天", "去书店", "书店", None),
        ("明天我去书店，但不去了", "明天", "去书店", "书店", None),
        ("我明天去书店。我后天去医院，但我不去了", "明天", "去书店", "书店", 1),
        ("我明天去书店。我后天去医院，但我不去了", "后天", "去医院", "医院", None),
        ("我今天上午去书店。今晚不去书店了", "今天上午", "去书店", "书店", 0),
        ("我明天下午去书店。我明天（周六下午）不去书店了", "明天下午", "去书店", "书店", None),
        ("我明天整理我的笔记", "明天", "整理我的笔记", None, 1),
        (
            "我明天去医院对面的打印店复印材料。我明天不去医院对面的打印店了",
            "明天",
            "去打印店",
            "打印店",
            None,
        ),
        (
            "我明天去医院对面的打印店复印材料。我明天不去医院对面的打印店了",
            "明天",
            "去医院对面的打印店复印材料",
            "打印店",
            None,
        ),
        (
            "我明天去医院对面的打印店复印材料。我明天不去打印店了",
            "明天",
            "去打印店",
            "打印店",
            None,
        ),
        (
            "我明天去医院对面的打印店复印材料。我明天不去医院了",
            "明天",
            "去打印店",
            "打印店",
            1,
        ),
    ]
    phone = CliSim(config, clock, send_steps=[SendStep(outcome="uncertain")] * len(cases))

    async def reject_before_send(outbox_id: UUID) -> None:
        async with store.transaction(clock, "发送前复核已撤回的旧打算") as tx:
            assert await begin_send(tx, outbox_id) is None

    try:
        await clock.advance(timedelta())
        expected = set()
        for index, (text, when, plan_text, location, days) in enumerate(cases):
            reply = _reply(text)
            outbox_id = await _drive(
                clock, _plan(store, clock, f"同学{index}", "有什么安排", reply)
            )
            await _insert_legacy_plan(config, outbox_id, when, plan_text, location_hint=location)
            if days is None:
                await _drive(clock, reject_before_send(outbox_id))
                expected.add((outbox_id, "cancelled", "released", None, None, None, None))
                # Simulate an old reservation attached to a message already sent by the channel.
                outbox_id = await _drive(
                    clock, _plan(store, clock, f"书友{index}", "有什么安排", reply)
                )
                await _drive(clock, _send(store, clock, phone, outbox_id))
                await _insert_legacy_plan(
                    config, outbox_id, when, plan_text, location_hint=location
                )
                expected.add((outbox_id, "sent", "released", None, None, None, None))
            else:
                await _drive(clock, _send(store, clock, phone, outbox_id))
                expected.add(
                    (
                        outbox_id,
                        "sent",
                        "committed",
                        "confirmed",
                        at.date() + timedelta(days=days),
                        plan_text,
                        location,
                    )
                )
            await _drive(clock, _reconcile(store, clock, phone, outbox_id))

        async with connect(config) as conn:
            rows = await (
                await conn.execute(
                    """
                    SELECT o.outbox_id, o.status, r.status, i.status, i.target_date,
                           i.data->>'plan_text', i.data->>'location_hint'
                    FROM public.outbox o JOIN public.reservations r USING (outbox_id)
                    LEFT JOIN public.planned_intentions i ON i.source_reservation_id = r.reservation_id
                    WHERE r.kind = 'plan'
                    """
                )
            ).fetchall()
            assert set(rows) == expected
    finally:
        await clock.close()


async def test_independent_plans_keep_their_destination_hints_on_delivery(
    database_factory: DatabaseFactory,
) -> None:
    at = datetime(2026, 12, 11, 10, tzinfo=TZ)
    config = (await database_factory(as_of=at)).config
    store = await _store(config)
    clock = SimClock(at)
    phone = CliSim(config, clock)
    cases = [
        ("我明天回家写毕业论文初稿", "回家写毕业论文初稿", "家"),
        ("我明天去博物馆", "去博物馆", "博物馆"),
        ("我明天去博物馆参观展厅", "去博物馆参观展厅", "博物馆"),
        ("我明天去博物馆里参观展厅", "去博物馆里参观展厅", "博物馆"),
        ("我明天去博物馆里顺便再参观展厅", "去博物馆里顺便再参观展厅", "博物馆"),
        ("我明天去医院对面打印店复印材料", "去打印店", "打印店"),
        ("我明天去医院对面的打印店复印材料", "去打印店", "打印店"),
        ("我明天去医院对面打印店复印材料", "去医院对面打印店", "医院对面打印店"),
        ("我明天去打印店", "去打印店", "打印店"),
        ("我明天去书店，你若有空就来", "去书店", "书店"),
        ("我明天去书店，如果你有空的话，就一起来吧", "去书店", "书店"),
        ("我明天去书店，如果你有空的话，就一起来吧，不然你就下次来吧", "去书店", "书店"),
    ]
    try:
        await clock.advance(timedelta())
        expected = set()
        for index, (text, plan_text, location) in enumerate(cases):
            reply = _reply(text, when="明天", plan_text=plan_text, location_hint=location)
            outbox_id = await _drive(
                clock, _plan(store, clock, f"同学{index}", "明天去哪儿", reply)
            )
            await _drive(clock, _send(store, clock, phone, outbox_id))
            expected.add((outbox_id, "sent", "confirmed", date(2026, 12, 12), plan_text, location))
        for index, (text, when) in enumerate(
            (
                ("我明天去书店。我后天去医院，但我不去了", "明天"),
                ("我明天去书店。我后天去医院，但我后天不去医院了", "明天"),
                ("我明天上午去书店。我明天下午不去书店", "明天上午"),
            )
        ):
            reply = _reply(text, when=when, plan_text="去书店", location_hint="书店")
            outbox_id = await _drive(
                clock, _plan(store, clock, f"书友{index}", "什么时候去书店", reply)
            )
            await _drive(clock, _send(store, clock, phone, outbox_id))
            expected.add((outbox_id, "sent", "confirmed", date(2026, 12, 12), "去书店", "书店"))
        for index, text in enumerate(
            (
                "你方便的话就来，我后天去医院",
                "如果你有空的话，就一起来吧，我后天去医院",
            )
        ):
            reply = _reply(text, when="后天", plan_text="去医院", location_hint="医院")
            outbox_id = await _drive(
                clock, _plan(store, clock, f"朋友{index}", "后天去哪儿", reply)
            )
            await _drive(clock, _send(store, clock, phone, outbox_id))
            expected.add((outbox_id, "sent", "confirmed", date(2026, 12, 13), "去医院", "医院"))
        for index, separator in enumerate(("，", "。")):
            both_plans = ChatOutput(
                reply="now",
                inner_thought="分别说清两天的安排",
                messages=[
                    MessageDraft(
                        key="m1", text=f"我明天去书店，你方便的话就来{separator}我后天去医院"
                    )
                ],
                future_plans=[
                    FuturePlanDraft(
                        message_key="m1", when_text="明天", plan_text="去书店", location_hint="书店"
                    ),
                    FuturePlanDraft(
                        message_key="m1", when_text="后天", plan_text="去医院", location_hint="医院"
                    ),
                ],
            )
            outbox_id = await _drive(
                clock, _plan(store, clock, f"邻居{index}", "这两天去哪儿", both_plans)
            )
            await _drive(clock, _send(store, clock, phone, outbox_id))
            expected.update(
                {
                    (outbox_id, "sent", "confirmed", date(2026, 12, 12), "去书店", "书店"),
                    (outbox_id, "sent", "confirmed", date(2026, 12, 13), "去医院", "医院"),
                }
            )
        async with connect(config) as conn:
            rows = await (
                await conn.execute(
                    """
                    SELECT o.outbox_id, o.status, i.status, i.target_date,
                           i.data->>'plan_text', i.data->>'location_hint'
                    FROM public.outbox o JOIN public.reservations r USING (outbox_id)
                    JOIN public.planned_intentions i ON i.source_reservation_id = r.reservation_id
                    WHERE r.kind = 'plan'
                    """
                )
            ).fetchall()
        assert set(rows) == expected
    finally:
        await clock.close()


async def test_confirmed_anchor_overrides_model_summary_and_late_receipt_repairs_it(
    database_factory: DatabaseFactory,
) -> None:
    first_at = datetime(2026, 12, 11, 14, tzinfo=TZ)
    boundary = first_at.replace(hour=15, minute=30)
    config = (await database_factory(as_of=first_at)).config
    store = await _store(config)
    async with connect(config) as conn, conn.transaction():
        row = await (
            await conn.execute(
                "SELECT block_id, data FROM public.schedule_blocks WHERE start_at <= %s AND end_at > %s",
                (first_at, boundary),
            )
        ).fetchone()
        assert row is not None
        block_id, data = row
        template = ScheduleBlock.model_validate(data)
        before = template.model_copy(update={"end_at": boundary})
        after = template.model_copy(
            update={"key": "test:afternoon-continuation", "start_at": boundary}
        )
        await conn.execute(
            "UPDATE public.schedule_blocks SET end_at = %s, data = %s WHERE block_id = %s",
            (boundary, Jsonb(before.model_dump(mode="json")), block_id),
        )
        await conn.execute(
            """
            INSERT INTO public.schedule_blocks
                (block_id, character_id, block_key, wake_date, start_at, end_at, data, valid_from)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                new_id(),
                store.character_id,
                after.key,
                after.wake_date,
                boundary,
                after.end_at,
                Jsonb(after.model_dump(mode="json")),
                first_at,
            ),
        )
    clock = SimClock(first_at)
    phone = CliSim(config, clock, send_steps=[SendStep(outcome="uncertain"), SendStep()])
    try:
        await clock.advance(timedelta())
        pending = await _drive(
            clock, _plan(store, clock, "乙", "我室友失恋了，你在哪", _reply("我在图书馆"))
        )
        await _drive(clock, _send(store, clock, phone, pending))
        await clock.advance_to(first_at.replace(hour=15))
        delivered = await _drive(clock, _plan(store, clock, "乙", "到哪了", _reply("刚回宿舍")))
        await _drive(clock, _send(store, clock, phone, delivered))
        await clock.advance(timedelta(seconds=5))
        other_room = await _drive(clock, _plan(store, clock, "甲", "在哪", _reply("我在游泳馆")))
        await _drive(clock, _send(store, clock, phone, other_room))
        async with connect(config) as conn:
            block = await (
                await conn.execute(
                    """
                    SELECT block_id, end_at FROM public.schedule_blocks
                    WHERE start_at <= %s AND %s < end_at
                    """,
                    (first_at, first_at),
                )
            ).fetchone()
            assert block is not None
            block_id, end_at = block
            assert end_at == boundary
            await conn.execute(
                """
                UPDATE public.schedule_blocks SET visibility_scope = 'audience',
                    source_scene = 'private',
                    audience_person_ids = ARRAY(
                        SELECT peer_person_id FROM public.conversations
                        WHERE character_id = %s AND channel_conversation_key = '乙'
                    )
                WHERE block_id = %s
                """,
                (store.character_id, block_id),
            )
            assert await (
                await conn.execute(
                    "SELECT state_value FROM public.world_anchors ORDER BY sent_world_time"
                )
            ).fetchall() == [("宿舍",), ("游泳馆",)]
        await clock.advance_to(end_at)

        async def summaries() -> tuple[str, str]:
            async with connect(config) as conn:
                row = await (
                    await conn.execute(
                        """
                        SELECT b.actual_summary, e.text FROM public.schedule_blocks b
                        JOIN public.memory_episodes e USING (character_id)
                        WHERE b.block_id = %s AND e.source_effect_key = %s
                          AND e.visibility_scope = b.visibility_scope AND e.source_scene = b.source_scene
                          AND e.audience_person_ids = b.audience_person_ids
                        """,
                        (block_id, f"block:{block_id}"),
                    )
                ).fetchone()
            assert row is not None
            return str(row[0]), str(row[1])

        async def summarize() -> None:
            async with store.transaction(clock, "领取块结束总结") as tx:
                await recover_jobs(tx.conn, tx.character_id, tx.now)
                assert await dispatch_world_alarm(
                    tx.conn, tx.character_id, config.character_pack, tx.now
                )
                job = await claim_world_job(tx.conn, tx.character_id, tx.now)
                assert job is not None and job.kind == "block_summary"
            output = BlockActualSummary(
                actual_location="宿舍",
                actual_activity="休息",
                summary="在宿舍睡觉，听说对方室友失恋了",
            )
            provider = FakeProvider(
                clock,
                by_request={
                    ("life_detail", "block_summary"): [Response(output.model_dump_json(), "stop")]
                },
            )
            llm = await LLM.open(config, clock, provider=provider)
            try:
                result = await run_world_job(llm, config, job, Perception())
            finally:
                await llm.close()
            (request,) = provider.requests
            assert request.purpose == "block_summary"
            assert result["summary"] == output.summary
            async with store.transaction(clock, "应用块结束总结") as tx:
                await finish_world_job(tx.conn, job.job_id, result, tx.now)
                assert await apply_world_job(
                    tx.conn, tx.character_id, config.character_pack, tx.now
                )

        await _drive(clock, summarize())
        assert await summaries() == ("15:00 回宿舍",) * 2

        await clock.advance_to(first_at.replace(hour=16))
        await _drive(clock, _reconcile(store, clock, phone, pending))
        assert await summaries() == ("14:00 在图书馆，15:00 回宿舍",) * 2

        async with connect(config) as conn:
            await conn.execute(
                "UPDATE public.schedule_blocks SET actual_summary = '旧摘要在游泳馆' WHERE block_id = %s",
                (block_id,),
            )
            await conn.execute(
                "UPDATE public.memory_episodes SET text = '旧摘要在游泳馆' WHERE source_effect_key = %s",
                (f"block:{block_id}",),
            )

        async def repair_history() -> None:
            async with store.transaction(clock, "历史锚点补录") as tx:
                await backfill_anchors(tx.conn, tx.character_id, tx.now)

        await _drive(clock, repair_history())
        assert await summaries() == ("14:00 在图书馆，15:00 回宿舍",) * 2
    finally:
        await clock.close()


@pytest.mark.parametrize(
    "case",
    ["expiry-before-send", "shortened-before-send", "late-receipt", "late-receipt-dual-date"],
)
async def test_plan_expiration_preserves_delivery_truth(
    database_factory: DatabaseFactory, case: str
) -> None:
    drafted_at = datetime(2026, 12, 11, 14, 58, tzinfo=TZ)
    late_receipt = case in ("late-receipt", "late-receipt-dual-date")
    starts_at = (
        drafted_at.replace(minute=59) if late_receipt else drafted_at.replace(hour=15, minute=0)
    )
    config = (await database_factory(as_of=drafted_at)).config
    store = await _store(config)
    clock = SimClock(drafted_at)
    sent_at = starts_at + timedelta(minutes=2)
    phone = CliSim(config, clock, send_steps=[SendStep(delay=sent_at - starts_at)])
    text = "今天下午（周五）去医院" if case == "late-receipt-dual-date" else "今天下午去医院"
    snapshot = PromiseSnapshot(
        due_promises=[], validation_basis=drafted_at, date_rules=config.runtime.promise_dates
    )
    try:
        await clock.advance(timedelta())
        outbox_id = await _drive(
            clock,
            _plan(
                store,
                clock,
                "甲",
                "什么时候去医院",
                _reply(
                    text,
                    when="今天下午",
                    plan_text="去医院",
                    location_hint="医院",
                    snapshot=snapshot,
                ),
            ),
        )
        if case == "shortened-before-send":
            async with connect(config) as conn:
                updated = await conn.execute(
                    """
                    UPDATE public.reservations
                    SET payload = jsonb_set(payload, '{when_text}', to_jsonb(%s::text))
                    WHERE outbox_id = %s AND kind = 'plan' AND status = 'reserved'
                    """,
                    ("今天", outbox_id),
                )
                assert updated.rowcount == 1
        await clock.advance_to(starts_at)
        if late_receipt:
            task = clock.spawn(_send(store, clock, phone, outbox_id), name="渠道迟到送达")
            await clock.advance_to(sent_at)
            task.result()
        else:

            async def reject_expired() -> None:
                async with store.transaction(clock, "发送前拒绝过期计划") as tx:
                    assert await begin_send(tx, outbox_id) is None

            await _drive(clock, reject_expired())
        async with connect(config) as conn:
            assert await (
                await conn.execute(
                    """
                    SELECT o.status, o.send_started_world_time, o.sent_world_time,
                           r.status, p.target_date, p.status, p.confirmed_at,
                           p.data->>'preferred_at', p.data->>'location_hint'
                    FROM public.outbox o JOIN public.reservations r USING (outbox_id)
                    LEFT JOIN public.planned_intentions p ON p.source_reservation_id = r.reservation_id
                    WHERE o.outbox_id = %s AND r.kind = 'plan'
                    """,
                    (outbox_id,),
                )
            ).fetchall() == (
                [
                    (
                        "sent",
                        starts_at,
                        sent_at,
                        "committed",
                        drafted_at.date(),
                        "deferred",
                        sent_at,
                        "15:00:00",
                        "医院",
                    )
                ]
                if late_receipt
                else [("cancelled", None, None, "released", None, None, None, None, None)]
            )
            assert await (
                await conn.execute(
                    """
                    SELECT payload->>'phase', payload->>'outbox_id', payload->'used_delivery_date'
                    FROM public.domain_events WHERE event_type = 'life.plan_date_unresolved'
                    """
                )
            ).fetchall() == [
                (
                    "receipt" if late_receipt else "before_send",
                    str(outbox_id),
                    False if late_receipt else None,
                )
            ]
            assert await (
                await conn.execute(
                    "SELECT count(*) FROM public.mailbox WHERE kind = 'rethink' AND status = 'pending'"
                )
            ).fetchone() == (int(not late_receipt),)
    finally:
        await clock.close()


@pytest.mark.parametrize(
    ("draft_time", "text", "when", "delay", "target_day", "deferred"),
    [
        ("23:59", "明天周六晚上回家", "周六晚上", timedelta(minutes=2), 12, False),
        ("23:59", "明天周六晚上回家", "周六晚上", timedelta(hours=20, minutes=2), 12, True),
        ("10:00", "今晚（周五晚上）回家", "周五晚上", timedelta(hours=10, minutes=1), 11, True),
    ],
    ids=["before-evening", "after-evening", "tonight-after-evening"],
)
async def test_dual_date_plan_receipt_preserves_the_alias_evening_period(
    database_factory: DatabaseFactory,
    draft_time: str,
    text: str,
    when: str,
    delay: timedelta,
    target_day: int,
    deferred: bool,
) -> None:
    friday = datetime.fromisoformat(f"2026-12-11T{draft_time}").replace(tzinfo=TZ)
    delivered_at = friday + delay
    target_date = date(2026, 12, target_day)
    config = (await database_factory(as_of=friday)).config
    store = await _store(config)
    clock = SimClock(friday)
    phone = CliSim(config, clock, send_steps=[SendStep(delay=delay)])
    snapshot = PromiseSnapshot(
        due_promises=[], validation_basis=friday, date_rules=config.runtime.promise_dates
    )
    reply = _reply(text, when=when, plan_text="回家", snapshot=snapshot)
    try:
        await clock.advance(timedelta())
        outbox_id = await _drive(clock, _plan(store, clock, "甲", "什么时候回家", reply))
        task = clock.spawn(_send(store, clock, phone, outbox_id), name="送达双日期打算")
        await clock.advance_to(delivered_at)
        task.result()
        async with connect(config) as conn:
            assert await (
                await conn.execute(
                    """
                    SELECT i.target_date, i.data->>'preferred_at', r.status, i.confirmed_at,
                           i.status = 'deferred'
                    FROM public.planned_intentions i
                    JOIN public.reservations r ON r.reservation_id = i.source_reservation_id
                    WHERE r.outbox_id = %s AND r.kind = 'plan'
                    """,
                    (outbox_id,),
                )
            ).fetchall() == [(target_date, "20:00:00", "committed", delivered_at, deferred)]
            assert await (
                await conn.execute(
                    """
                    SELECT payload->>'phase', payload->>'target_date', payload->'used_delivery_date'
                    FROM public.domain_events WHERE event_type = 'life.plan_date_unresolved'
                      AND payload->>'outbox_id' = %s
                    """,
                    (str(outbox_id),),
                )
            ).fetchall() == ([("receipt", target_date.isoformat(), False)] if deferred else [])
    finally:
        await clock.close()


@pytest.mark.parametrize(
    ("start_time", "delivery_time", "expected_status"),
    [
        ("18:59", "19:00", "scheduled"),
        ("19:59", "20:01", "deferred"),
        ("20:00", "20:01", "deferred"),
    ],
    ids=["before-deadline", "late-delivery", "already-past-deadline-at-send"],
)
async def test_legacy_tonight_receipt_recovers_the_stated_evening(
    database_factory: DatabaseFactory, start_time: str, delivery_time: str, expected_status: str
) -> None:
    started_at = datetime.fromisoformat(f"2026-12-11T{start_time}").replace(tzinfo=TZ)
    delivered_at = datetime.fromisoformat(f"2026-12-11T{delivery_time}").replace(tzinfo=TZ)
    config = (await database_factory(as_of=started_at)).config
    store = await _store(config)
    clock = SimClock(started_at)
    phone = CliSim(
        config, clock, send_steps=[SendStep(delay=delivered_at - started_at, outcome="uncertain")]
    )
    try:
        await clock.advance(timedelta())
        outbox_id = await _drive(
            clock, _plan(store, clock, "甲", "什么时候回家", _reply("今晚（周五晚上）回家"))
        )
        task = clock.spawn(_send(store, clock, phone, outbox_id), name="送达历史今晚打算")
        await clock.advance_to(delivered_at)
        task.result()
        await _insert_legacy_plan(config, outbox_id, "今晚", "回家")
        await _drive(clock, _reconcile(store, clock, phone, outbox_id))

        async with connect(config) as conn:
            assert await (
                await conn.execute(
                    """
                    SELECT o.status, r.status, i.status, i.target_date, i.confirmed_at,
                           i.data->>'preferred_at'
                    FROM public.outbox o JOIN public.reservations r USING (outbox_id)
                    JOIN public.planned_intentions i ON i.source_reservation_id = r.reservation_id
                    WHERE o.outbox_id = %s AND r.kind = 'plan'
                    """,
                    (outbox_id,),
                )
            ).fetchall() == [
                ("sent", "committed", expected_status, started_at.date(), delivered_at, "20:00:00")
            ]
            assert await (
                await conn.execute(
                    """
                    SELECT b.start_at, b.data->>'kind', b.data->>'title'
                    FROM public.reservations r
                    JOIN public.planned_intentions i ON i.source_reservation_id = r.reservation_id
                    JOIN public.schedule_blocks b ON b.character_id = i.character_id
                      AND b.wake_date = i.target_date AND b.data->>'intention_key' = i.intention_key
                    WHERE r.outbox_id = %s AND r.kind = 'plan'
                      AND b.superseded_at IS NULL AND NOT b.provisional
                    """,
                    (outbox_id,),
                )
            ).fetchall() == (
                [(delivered_at.replace(hour=20, minute=0), "intention", "回家")]
                if expected_status == "scheduled"
                else []
            )
            assert await (
                await conn.execute(
                    """
                    SELECT payload->>'phase', payload->>'target_date', payload->'used_delivery_date'
                    FROM public.domain_events WHERE event_type = 'life.plan_date_unresolved'
                      AND payload->>'outbox_id' = %s
                    """,
                    (str(outbox_id),),
                )
            ).fetchall() == (
                [("receipt", "2026-12-11", False)] if expected_status == "deferred" else []
            )
    finally:
        await clock.close()


async def test_send_rejects_legacy_dual_date_that_only_becomes_valid_after_midnight(
    database_factory: DatabaseFactory,
) -> None:
    thursday = datetime(2026, 12, 10, 23, 59, tzinfo=TZ)
    config = (await database_factory(as_of=thursday)).config
    store = await _store(config)
    clock = SimClock(thursday)
    try:
        await clock.advance(timedelta())
        outbox_id = await _drive(
            clock, _plan(store, clock, "甲", "什么时候回家", _reply("明天周六晚上回家"))
        )
        await _insert_legacy_plan(config, outbox_id, "周六晚上", "回家")
        await clock.advance_to(thursday + timedelta(minutes=2))

        async def reject_original_contradiction() -> None:
            async with store.transaction(clock, "拒绝原始双日期矛盾的待发打算") as tx:
                assert await begin_send(tx, outbox_id) is None

        await _drive(clock, reject_original_contradiction())
        async with connect(config) as conn:
            assert await (
                await conn.execute(
                    """
                    SELECT o.status, r.status, e.payload->>'phase'
                    FROM public.outbox o JOIN public.reservations r USING (outbox_id)
                    JOIN public.domain_events e ON e.payload->>'outbox_id' = o.outbox_id::text
                    WHERE o.outbox_id = %s AND r.kind = 'plan'
                      AND e.event_type = 'life.plan_date_unresolved'
                    """,
                    (outbox_id,),
                )
            ).fetchall() == [("cancelled", "released", "before_send")]
            assert await (
                await conn.execute(
                    "SELECT count(*) FROM public.mailbox WHERE kind = 'rethink' AND status = 'pending'"
                )
            ).fetchone() == (1,)
    finally:
        await clock.close()


@pytest.mark.parametrize(
    ("days", "basis_source"),
    [
        pytest.param(7, "reservation", id="drifted"),
        pytest.param(7, "decision", id="drifted-legacy-reservation"),
        pytest.param(7, "missing", id="drifted-without-original-basis"),
        pytest.param(8, "reservation", id="contradictory-on-saturday"),
    ],
)
async def test_send_rejects_stale_dual_date_plans_before_channel_delivery(
    database_factory: DatabaseFactory, days: int, basis_source: str
) -> None:
    friday = datetime(2026, 12, 11, 10, tzinfo=TZ)
    config = (await database_factory(as_of=friday)).config
    store = await _store(config)
    clock = SimClock(friday)
    text = "明天周六晚上回家"
    try:
        await clock.advance(timedelta())
        if basis_source == "missing":
            outbox_id = await _drive(
                clock,
                _plan(store, clock, "甲", "什么时候回家", _reply(text), input_snapshot={}),
            )
            await _insert_legacy_plan(config, outbox_id, "周六晚上", "回家")
        else:
            snapshot = PromiseSnapshot(
                due_promises=[], validation_basis=friday, date_rules=config.runtime.promise_dates
            )
            reply = _reply(text, when="周六晚上", plan_text="回家", snapshot=snapshot)
            outbox_id = await _drive(clock, _plan(store, clock, "甲", "什么时候回家", reply))
        if basis_source == "decision":
            async with connect(config) as conn:
                updated = await conn.execute(
                    """
                    UPDATE public.reservations SET payload = payload - 'validation_basis'
                    WHERE outbox_id = %s AND kind = 'plan'
                    """,
                    (outbox_id,),
                )
                assert updated.rowcount == 1
        await clock.advance_to(friday + timedelta(days=days))

        async def reject_stale() -> None:
            async with store.transaction(clock, "拒绝日期漂移的待发打算") as tx:
                assert await begin_send(tx, outbox_id) is None

        await _drive(clock, reject_stale())
        async with connect(config) as conn:
            assert await (
                await conn.execute(
                    """
                    SELECT o.status, o.send_started_world_time, o.sent_world_time, r.status,
                           i.target_date
                    FROM public.outbox o JOIN public.reservations r USING (outbox_id)
                    LEFT JOIN public.planned_intentions i ON i.source_reservation_id = r.reservation_id
                    WHERE o.outbox_id = %s AND r.kind = 'plan'
                    """,
                    (outbox_id,),
                )
            ).fetchall() == [("cancelled", None, None, "released", None)]
            assert await (
                await conn.execute(
                    """
                    SELECT payload->>'phase' FROM public.domain_events
                    WHERE event_type = 'life.plan_date_unresolved' AND payload->>'outbox_id' = %s
                    """,
                    (str(outbox_id),),
                )
            ).fetchall() == [("before_send",)]
            assert await (
                await conn.execute(
                    "SELECT count(*) FROM public.mailbox WHERE kind = 'rethink' AND status = 'pending'"
                )
            ).fetchone() == (1,)
    finally:
        await clock.close()


async def test_legacy_expired_plan_without_original_basis_defers_on_delivery_date(
    database_factory: DatabaseFactory,
) -> None:
    started_at = datetime(2026, 12, 11, 15, 1, tzinfo=TZ)
    delivered_at = started_at + timedelta(minutes=1)
    config = (await database_factory(as_of=started_at)).config
    store = await _store(config)
    clock = SimClock(started_at)
    phone = CliSim(
        config, clock, send_steps=[SendStep(delay=delivered_at - started_at, outcome="uncertain")]
    )
    try:
        await clock.advance(timedelta())
        outbox_id = await _drive(
            clock,
            _plan(
                store,
                clock,
                "甲",
                "什么时候去医院",
                _reply("今天下午去医院"),
                input_snapshot={},
            ),
        )
        task = clock.spawn(_send(store, clock, phone, outbox_id), name="旧计划消息迟到送达")
        await clock.advance_to(delivered_at)
        task.result()
        await _insert_legacy_plan(config, outbox_id, "今天下午", "去医院")
        async with connect(config) as conn:
            assert await (
                await conn.execute(
                    """
                    SELECT d.input_snapshot ? 'validation_basis', r.payload ? 'validation_basis'
                    FROM public.outbox o JOIN public.decision_records d USING (decision_id)
                    JOIN public.reservations r USING (outbox_id)
                    WHERE o.outbox_id = %s AND r.kind = 'plan'
                    """,
                    (outbox_id,),
                )
            ).fetchone() == (False, False)

        await _drive(clock, _reconcile(store, clock, phone, outbox_id))
        async with connect(config) as conn:
            assert await (
                await conn.execute(
                    """
                    SELECT o.status, o.send_started_world_time, o.sent_world_time, r.status,
                           i.status, i.target_date, i.confirmed_at
                    FROM public.outbox o JOIN public.reservations r USING (outbox_id)
                    JOIN public.planned_intentions i ON i.source_reservation_id = r.reservation_id
                    WHERE o.outbox_id = %s AND r.kind = 'plan'
                    """,
                    (outbox_id,),
                )
            ).fetchall() == [
                (
                    "sent",
                    started_at,
                    delivered_at,
                    "committed",
                    "deferred",
                    delivered_at.date(),
                    delivered_at,
                )
            ]
            assert await (
                await conn.execute(
                    """
                    SELECT payload->>'phase', payload->>'target_date', payload->'used_delivery_date'
                    FROM public.domain_events WHERE event_type = 'life.plan_date_unresolved'
                      AND payload->>'outbox_id' = %s
                    """,
                    (str(outbox_id),),
                )
            ).fetchall() == [("receipt", delivered_at.date().isoformat(), True)]
    finally:
        await clock.close()


async def test_structured_own_state_keeps_original_details_and_anchors_on_delivery(
    database_factory: DatabaseFactory,
) -> None:
    at = datetime(2026, 12, 11, 14, tzinfo=TZ)
    config = (await database_factory(as_of=at)).config
    store = await _store(config)
    clock = SimClock(at)
    phone = CliSim(config, clock)
    claims: list[tuple[str, str, StateKind, str]] = [
        ("我在书店", "我到了书店", "location", "书店"),
        ("我正在整理明信片", "整理明信片", "activity", "整理明信片"),
        ("我在图书馆，四楼有我的固定座位", "图书馆四楼有我的固定座位", "location", "图书馆"),
    ]
    try:
        await clock.advance(timedelta())
        for index, (text, detail, kind, value) in enumerate(claims):
            output = ChatOutput(
                reply="now",
                inner_thought="就说实话",
                messages=[MessageDraft(key="m1", text=text)],
                new_details=[
                    NewDetail(message_key="m1", text=detail, state_kind=kind, state_value=value)
                ],
            )
            outbox_id = await _drive(clock, _plan(store, clock, f"好友{index}", "在哪儿", output))
            await _drive(clock, _send(store, clock, phone, outbox_id))
        async with connect(config) as conn:
            assert await (
                await conn.execute(
                    "SELECT kind, status, count(*) FROM public.reservations GROUP BY kind, status ORDER BY kind"
                )
            ).fetchall() == [("detail", "committed", 3), ("self_anchor", "committed", 3)]
            assert set(
                await (await conn.execute("SELECT text FROM public.self_facts")).fetchall()
            ) == {(detail,) for _, detail, _, _ in claims}
            assert set(
                await (
                    await conn.execute("SELECT state_kind, state_value FROM public.world_anchors")
                ).fetchall()
            ) == {(kind, value) for _, _, kind, value in claims}
    finally:
        await clock.close()


@pytest.mark.parametrize(
    ("first_piece", "second_piece", "anchor_piece", "location", "missing_draft"),
    [
        pytest.param(
            "我刚刚看了下周的排班表，也跟同事确认好换班的具体时间了，明天15:00以后，",
            "我在医院",
            1,
            "医院",
            False,
            id="future-time",
        ),
        pytest.param(
            "我在图书馆。",
            "充电器落在教室桌上了等我忙完手头这些事情走之前再顺路取一下免得手机彻底没电了。",
            0,
            "图书馆",
            False,
            id="independent-current-state",
        ),
        pytest.param(
            "我在图书馆。",
            "充电器落在教室桌上了等我忙完手头这些事情走之前再顺路取一下免得手机彻底没电了。",
            0,
            "图书馆",
            True,
            id="legacy-split-without-draft",
        ),
    ],
)
async def test_split_anchors_require_full_draft_and_delivered_piece_agreement(
    database_factory: DatabaseFactory,
    first_piece: str,
    second_piece: str,
    anchor_piece: int,
    location: str,
    missing_draft: bool,
) -> None:
    at = datetime(2026, 12, 11, 10, tzinfo=TZ)
    config = (await database_factory(as_of=at)).config
    store = await _store(config)
    clock = SimClock(at)
    phone = CliSim(config, clock)
    short_text = "我在医院"
    reply = ChatOutput(
        reply="now",
        inner_thought="说清安排和现状",
        messages=[
            MessageDraft(key="m1", text=first_piece + second_piece),
            MessageDraft(key="m2", text=short_text),
        ],
    )
    try:
        await clock.advance(timedelta())
        entry = await _drive(clock, _plan(store, clock, "甲", "什么时候换班", reply))
        async with connect(config) as conn:
            parts = await (
                await conn.execute(
                    """
                    SELECT outbox_id, source_message_key, content FROM public.outbox
                    WHERE batch_id = (SELECT batch_id FROM public.outbox WHERE outbox_id = %s)
                    ORDER BY seq_in_batch
                    """,
                    (entry,),
                )
            ).fetchall()
            assert [(key, text) for _, key, text in parts] == [
                ("m1", first_piece),
                ("m1", second_piece),
                ("m2", short_text),
            ]
            first, second, whole = (outbox_id for outbox_id, _, _ in parts)
            fragment = parts[anchor_piece][0]
            expected_reserved = {(whole, "reserved")}
            if anchor_piece == 0:
                expected_reserved.add((fragment, "reserved"))
            assert (
                set(
                    await (
                        await conn.execute(
                            "SELECT outbox_id, status FROM public.reservations WHERE kind = 'self_anchor'"
                        )
                    ).fetchall()
                )
                == expected_reserved
            )
            if missing_draft:
                updated = await conn.execute(
                    """
                    WITH planned AS (
                        SELECT batch_id, decision_id FROM public.outbox WHERE outbox_id = %s
                    ), legacy AS (
                        INSERT INTO public.decision_records (
                            decision_id, character_id, trace_id, world_time, trigger_kind,
                            trigger_ref, conversation_id, input_snapshot, decision, persona_version,
                            prompt_version, params_version, model, llm_call_ids, schema_version
                        )
                        SELECT %s, d.character_id, d.trace_id, d.world_time, d.trigger_kind,
                               d.trigger_ref, d.conversation_id, d.input_snapshot,
                               d.decision - 'messages', d.persona_version, d.prompt_version,
                               d.params_version, d.model, d.llm_call_ids, d.schema_version
                        FROM public.decision_records d JOIN planned p USING (decision_id)
                        RETURNING decision_id
                    )
                    UPDATE public.outbox o SET decision_id = legacy.decision_id
                    FROM planned, legacy WHERE o.batch_id = planned.batch_id
                    """,
                    (entry, new_id()),
                )
                assert updated.rowcount == len(parts)

        for part in (first, second):
            await _drive(clock, _send(store, clock, phone, part))
        keep_fragment = anchor_piece == 0 and not missing_draft
        expected_anchors = {(fragment, location)} if keep_fragment else set()
        async with connect(config) as conn, conn.transaction():
            assert (
                set(
                    await (
                        await conn.execute(
                            "SELECT outbox_id, state_value FROM public.world_anchors"
                        )
                    ).fetchall()
                )
                == expected_anchors
            )
            block = await active_schedule_block(conn, store.character_id, at)
            assert block is not None
            if not keep_fragment:
                # An old, wrongly generated anchor still has to pass the render-time check.
                await conn.execute(
                    """
                    INSERT INTO public.world_anchors (
                        character_id, block_id, outbox_id, state_kind, state_value, state_verb,
                        sent_world_time
                    ) VALUES (%s, %s, %s, 'location', %s, '在', %s)
                    """,
                    (store.character_id, block.block_id, fragment, location, at),
                )
            assert await render_block_anchors(conn, store.character_id, block.block_id) == (
                f"10:00 在{location}" if keep_fragment else None
            )
            if not keep_fragment:
                await conn.execute(
                    "DELETE FROM public.world_anchors WHERE outbox_id = %s", (fragment,)
                )

        await _drive(clock, _send(store, clock, phone, whole))
        expected_anchors.add((whole, "医院"))
        async with connect(config) as conn, conn.transaction():
            query = "SELECT outbox_id, state_value FROM public.world_anchors"
            assert set(await (await conn.execute(query)).fetchall()) == expected_anchors
            await conn.execute(
                "DELETE FROM public.world_anchors WHERE block_id = %s", (block.block_id,)
            )
            await backfill_anchors(conn, store.character_id, at)
            assert set(await (await conn.execute(query)).fetchall()) == expected_anchors
    finally:
        await clock.close()


@pytest.mark.parametrize(
    "delivered_index", [pytest.param(1, id="future-only"), pytest.param(3, id="current-only")]
)
async def test_only_the_piece_with_the_current_state_span_produces_an_anchor(
    database_factory: DatabaseFactory, delivered_index: int
) -> None:
    at = datetime(2026, 12, 11, 10, tzinfo=TZ)
    config = (await database_factory(as_of=at)).config
    store = await _store(config)
    clock = SimClock(at)
    phone = CliSim(config, clock)
    pieces = (
        "我刚刚看了下周的排班表，也跟同事确认好换班的具体时间了，明天15:00以后，",
        "我在医院。",
        "这边还要去跟同事核对一下等我把今天和明天的具体排班时间都弄明白了就回你消息。",
        "我现在在医院。",
    )
    try:
        await clock.advance(timedelta())
        entry = await _drive(
            clock, _plan(store, clock, "甲", "什么时候换班", _reply("".join(pieces)))
        )
        async with connect(config) as conn:
            planned = await (
                await conn.execute(
                    """
                    SELECT outbox_id, content FROM public.outbox
                    WHERE batch_id = (SELECT batch_id FROM public.outbox WHERE outbox_id = %s)
                    ORDER BY seq_in_batch
                    """,
                    (entry,),
                )
            ).fetchall()
            assert tuple(content for _, content in planned) == pieces
            delivered = planned[delivered_index][0]
            current_piece = planned[3][0]
            assert await (
                await conn.execute(
                    "SELECT outbox_id, payload->>'state_value', status FROM public.reservations WHERE kind = 'self_anchor'"
                )
            ).fetchall() == [(current_piece, "医院", "reserved")]

        await _drive(clock, _send(store, clock, phone, delivered))

        async def cancel_undelivered() -> None:
            async with store.transaction(clock, "取消未送达的拆条") as tx:
                await cancel_batch(tx, (await load_outbox(tx, delivered)).batch_id, "version")

        await _drive(clock, cancel_undelivered())
        current_delivered = delivered == current_piece
        expected_anchors = [(current_piece, "医院")] if current_delivered else []
        expected_render = "10:00 在医院" if current_delivered else None
        async with connect(config) as conn, conn.transaction():
            assert dict(
                await (await conn.execute("SELECT outbox_id, status FROM public.outbox")).fetchall()
            ) == {
                outbox_id: "sent" if outbox_id == delivered else "cancelled"
                for outbox_id, _ in planned
            }
            query = "SELECT outbox_id, state_value FROM public.world_anchors"
            assert await (await conn.execute(query)).fetchall() == expected_anchors
            block = await active_schedule_block(conn, store.character_id, at)
            assert block is not None
            if not current_delivered:
                # Recheck a row the previous value-only extractor could have saved.
                await conn.execute(
                    """
                    INSERT INTO public.world_anchors (
                        character_id, block_id, outbox_id, state_kind, state_value, state_verb,
                        sent_world_time
                    ) VALUES (%s, %s, %s, 'location', '医院', '在', %s)
                    """,
                    (store.character_id, block.block_id, delivered, at),
                )
            assert (
                await render_block_anchors(conn, store.character_id, block.block_id)
                == expected_render
            )
            await conn.execute(
                "DELETE FROM public.world_anchors WHERE block_id = %s", (block.block_id,)
            )
            await backfill_anchors(conn, store.character_id, at)
            assert await (await conn.execute(query)).fetchall() == expected_anchors
    finally:
        await clock.close()


@pytest.mark.parametrize(
    ("content", "legacy_value", "expected"),
    [
        ("我在小雨确诊白血病那家医院", "小雨确诊白血病那家医院", "14:00 在医院"),
        ("昨天下午，我在图书馆", "图书馆", None),
        ("明天15:00以后，我在医院", "医院", None),
        ("明天15:00之后，我在医院", "医院", None),
        ("12号下午三点多，我在医院", "医院", None),
        ("我明天要见的那位同学，现在在医院", "医院", None),
        ("我在图书馆？", "图书馆", None),
    ],
    ids=[
        "private-description",
        "past-location",
        "after-clock",
        "later-than-clock",
        "approx-clock",
        "relative-clause-subject",
        "question",
    ],
)
async def test_world_context_rechecks_only_legacy_anchor_against_sent_clauses(
    database_factory: DatabaseFactory, content: str, legacy_value: str, expected: str | None
) -> None:
    at = datetime(2026, 12, 11, 14, tzinfo=TZ)
    config = (await database_factory(as_of=at)).config
    store = await _store(config)
    clock = SimClock(at)
    phone = CliSim(config, clock)
    try:
        await clock.advance(timedelta())
        outbox_id = await _drive(clock, _plan(store, clock, "好友", "你在哪里", _reply(content)))
        await _drive(clock, _send(store, clock, phone, outbox_id))

        async with connect(config) as conn, conn.transaction():
            block = await active_schedule_block(conn, store.character_id, at)
            assert block is not None
            # Replace the current extractor's output with the old anchor on the original send.
            await conn.execute(
                "DELETE FROM public.world_anchors WHERE outbox_id = %s", (outbox_id,)
            )
            await conn.execute(
                """
                INSERT INTO public.world_anchors (
                    character_id, block_id, outbox_id, state_kind, state_value, state_verb,
                    sent_world_time
                )
                SELECT character_id, %s, outbox_id, 'location', %s, '在', sent_world_time
                FROM public.messages WHERE outbox_id = %s
                """,
                (block.block_id, legacy_value, outbox_id),
            )
            assert await (
                await conn.execute(
                    "SELECT outbox_id, state_value FROM public.world_anchors WHERE block_id = %s",
                    (block.block_id,),
                )
            ).fetchall() == [(outbox_id, legacy_value)]
            assert (
                await render_block_anchors(conn, store.character_id, block.block_id, at=at)
                == expected
            )
            context = await chat_world_context(conn, store.character_id, config.character_pack, at)
        if expected is None:
            assert "自己确认过的状态：" not in context
        else:
            assert f"自己确认过的状态：{expected}。" in context
            assert legacy_value not in context
    finally:
        await clock.close()


@pytest.mark.parametrize(("day", "allowed"), [(10, False), (13, True)])
async def test_send_rechecks_committed_key_facts(
    database_factory: DatabaseFactory, day: int, allowed: bool
) -> None:
    now = datetime(2026, 12, day, 11, tzinfo=TZ)
    config = (await database_factory(as_of=now)).config
    store = await _store(config)
    clock = SimClock(now)
    try:
        await clock.advance(timedelta())
        outbox = await _drive(clock, _plan(store, clock, "甲", "六级考了几次", _reply("考过")))

        async def inject_and_check() -> None:
            async with store.transaction(clock, "核对已落盘待发内容") as tx:
                await tx.conn.execute(
                    "UPDATE public.outbox SET content = '我已经考过三次六级了' WHERE outbox_id = %s",
                    (outbox,),
                )
                assert bool(await begin_send(tx, outbox)) == allowed
                assert (await load_outbox(tx, outbox)).status == (
                    "sending" if allowed else "cancelled"
                )
                events = await (
                    await tx.conn.execute(
                        """
                        SELECT payload ->> 'outbox_id' FROM public.domain_events
                        WHERE event_type = 'life.key_fact_conflict'
                        """
                    )
                ).fetchall()
                assert events == ([] if allowed else [(str(outbox),)])

        await _drive(clock, inject_and_check())
    finally:
        await clock.close()
