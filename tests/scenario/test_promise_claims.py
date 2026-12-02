from datetime import timedelta
from json import loads

import pytest
from test_promises import _THURSDAY, _promise, _receive, _register, _response, _scenario

from human.channels.cli_sim import CliSim
from human.core.clock import SimClock
from human.core.rng import Rng
from human.store.chat import (
    ChatStore,
    Inbound,
    complete_thought,
    prepare_thought,
    process_promise_due,
    read_inbound,
    save_inbound,
    start_thought,
)
from human.store.chat_outbox import begin_send, confirm_sent, process_thought_done
from human.store.world import active_schedule_block

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("proactive_first", (True, False), ids=("proactive-first", "reply-first"))
async def test_stale_snapshots_compete_and_failed_reply_claim_rolls_back(
    sandbox_database, proactive_first
):
    async with _scenario(sandbox_database, _promise("问面试结果", "问考试成绩")) as seeded:
        await _register(seeded)
        await seeded.clock.advance_to(_THURSDAY - timedelta(seconds=1))
        config, character_id = seeded.config, seeded.character_id

    clock = SimClock(_THURSDAY)
    store = ChatStore(config, character_id)
    rng = Rng(config.random.seed)

    async def settle_both():
        async with store.transaction(clock, "构造同一对话的两份未结算快照") as tx:

            async def one(query, params=()):
                row = await (await tx.conn.execute(query, params)).fetchone()
                assert row is not None
                return row[0]

            block = await active_schedule_block(tx.conn, character_id, tx.now)
            assert block is not None and not block.provisional
            assert block.block.phone_availability != "unavailable"
            await save_inbound(
                tx, Inbound("小周", "你也喜欢那本书吗", channel_seq=2), rng.stream("read")
            )
            read = await one(
                "SELECT mailbox_id FROM public.mailbox WHERE kind = 'read' AND status = 'pending'"
            )
            assert await read_inbound(tx, await tx.mail(read), rng=rng.stream("read"))
            reply = await one("SELECT thought_id FROM public.thoughts WHERE status = 'queued'")

            target = await one(
                "SELECT promise_id FROM public.promises ORDER BY promise_id DESC LIMIT 1"
            )
            due = await one(
                "SELECT mailbox_id FROM public.mailbox WHERE kind = 'promise_due' AND ref = %s",
                (f"{target}:1",),
            )
            assert await process_promise_due(tx, await tx.mail(due))
            proactive = await one(
                "SELECT thought_id FROM public.thoughts WHERE trigger_kind = 'promise'"
            )
            await tx.conn.execute(
                "UPDATE public.mailbox SET due_world_time = %s "
                "WHERE kind = 'promise_due' AND status = 'pending'",
                (_THURSDAY + timedelta(minutes=10),),
            )

            regular_output = (
                _response("我也喜欢那本书", "另一件咋样", "面试咋样", asks={"P1": 1, "P2": 2})
                if proactive_first
                else _response("我也喜欢那本书", "面试咋样", asks={"P1": None, "P2": 1})
            )
            active_output = _response("面试咋样", asks={"P1": 0})
            for thought_id, response in ((reply, regular_output), (proactive, active_output)):
                inputs = await start_thought(tx, thought_id)
                prepared = await prepare_thought(tx, inputs, "空闲")
                assert prepared is not None
                snapshot, raw = prepared
                assert len(snapshot.due_promises) == (2 if thought_id == reply else 1)
                assert snapshot.due_promises[-1].promise_id == target
                await complete_thought(
                    tx,
                    inputs.thought,
                    {
                        "output": loads(response.content),
                        "model": "fake",
                        "call_ids": [],
                    },
                    raw,
                )

        ordered = (proactive, reply) if proactive_first else (reply, proactive)
        for thought_id, claimed in zip(ordered, (True, False), strict=True):
            async with store.transaction(clock, "竞争结算于独立事务") as tx:
                mail_id = await one(
                    "SELECT mailbox_id FROM public.mailbox WHERE kind = 'thought_done' AND ref = %s",
                    (str(thought_id),),
                )
                assert await process_thought_done(tx, await tx.mail(mail_id), rng) is claimed

        async with store.transaction(clock, "核对批次和回滚后的认领") as tx:
            assert (
                await one(
                    "SELECT count(*) FROM public.batches b JOIN public.thoughts t USING (thought_id) WHERE t.thought_id = %s",
                    (ordered[0],),
                )
                == 1
            )
            assert (
                await one(
                    "SELECT count(*) FROM public.batches WHERE thought_id = %s", (ordered[1],)
                )
                == 0
            )
            assert (
                await one("SELECT status FROM public.thoughts WHERE thought_id = %s", (ordered[1],))
                == "discarded"
            )
            assert (
                await one("SELECT status FROM public.promises WHERE promise_id = %s", (target,))
                == "asking"
            )
            assert (
                await one("SELECT status FROM public.promises WHERE promise_id <> %s", (target,))
                == "pending"
            )
            assert await one(
                "SELECT count(*) FROM public.mailbox WHERE kind = 'rethink' AND status = 'pending'"
            ) == int(proactive_first)

        # Acknowledge the winner using the same channel and receipt path as the life participant.
        channel = CliSim(config, clock)
        while True:
            async with store.transaction(clock, "发送抢先认领成功的问句批次") as tx:
                row = await (
                    await tx.conn.execute(
                        "SELECT outbox_id FROM public.outbox WHERE status = 'planned' ORDER BY seq_in_batch LIMIT 1"
                    )
                ).fetchone()
                if row is None:
                    break
                delivery = await begin_send(tx, row[0])
                assert delivery is not None
            receipt = await channel.send(
                delivery.conversation, delivery.entry.content, client_ref=delivery.entry.id
            )
            async with store.transaction(clock, "确认实际收到的问句") as tx:
                assert await confirm_sent(tx, delivery.entry.id, receipt)

    try:
        await clock.advance(timedelta(0))
        task = clock.spawn(settle_both(), name="promise-claim-competition")
        await clock.advance(timedelta(0))
        task.result()
    finally:
        await clock.close()

    outcomes = (_response("我也喜欢那本书", asks={"P1": None}),) if proactive_first else ()
    async with _scenario(config, *outcomes) as recovered:
        await recovered.advance(30)
        received = await _receive(recovered)
        assert received.count("面试咋样") == 1
        assert received.count("我也喜欢那本书") == 1
        assert "另一件咋样" not in received
        assert len(recovered.provider.requests) == int(proactive_first)
