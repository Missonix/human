from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from uuid import UUID

import pytest

from human.channels.base import Conversation, Receipt
from human.channels.cli_sim import Activity, CliSim, SendStep
from human.config import Config, DurationRange, RuntimeConfig
from human.core.clock import SimClock
from human.llm.provider import FakeProvider, Response
from human.mind.chat import ChatOutput, MessageDraft, NewDetail
from human.runtime.life import Life, start_runtime, switch_mode
from human.store.chat import Inbound
from human.store.chat_outbox import confirm_sent
from human.store.db import connect

pytestmark = pytest.mark.asyncio


def _reply(*messages: str, details: tuple[tuple[int, str], ...] = ()) -> Response:
    output = ChatOutput(
        reply="now",
        inner_thought="想说几句",
        messages=[MessageDraft(key=str(i), text=text) for i, text in enumerate(messages, 1)],
        new_details=[NewDetail(message_key=str(i), text=text) for i, text in details],
    )
    return Response(output.model_dump_json(), "stop")


@asynccontextmanager
async def _scenario(
    config: Config,
    *responses: Response,
    steps: Sequence[SendStep],
    echo: bool = True,
) -> AsyncIterator[tuple[Life, SimClock, CliSim]]:
    settings = RuntimeConfig(
        free_glance_seconds=DurationRange(minimum=1, maximum=1),
        read_quiet_seconds=1,
        thinking_seconds=DurationRange(minimum=0, maximum=0),
        typing_jitter_seconds=0,
    )
    config = config.model_copy(update={"runtime": settings})
    await switch_mode(config, "normal")
    life = await start_runtime(
        config,
        provider_factory=lambda clock: FakeProvider(clock, responses),
        channel_factory=lambda clock: CliSim(config, clock, echo_client_ref=echo, send_steps=steps),
    )
    try:
        assert isinstance(life.clock, SimClock)
        assert isinstance(life.channel, CliSim)
        yield life, life.clock, life.channel
    finally:
        await life.stop()


async def _received(life: Life, clock: SimClock, phone: CliSim) -> list[Activity]:
    address = Conversation(life.store.character_id, "cli_sim", "jiang-haiyi", "小顾")
    task = clock.spawn(phone.history(address), name="查对方收到的消息")
    await clock.advance(timedelta(0))
    return [activity for activity in task.result() if activity.kind == "message"]


@pytest.mark.parametrize("echo", [True, False])
async def test_uncertain_send_is_only_recorded_after_reconciliation(
    sandbox_database: Config,
    echo: bool,
) -> None:
    reply = _reply(
        "我一般坐二楼靠窗", "我会带耳机", details=((1, "常坐二楼"), (1, "习惯靠窗"), (2, "带耳机"))
    )
    async with _scenario(
        sandbox_database, reply, steps=[SendStep(outcome="uncertain")], echo=echo
    ) as scenario:
        life, clock, phone = scenario
        life.submit(Inbound("小顾", "你常去图书馆吗"))
        await clock.advance(timedelta(seconds=10))
        received = await _received(life, clock, phone)
        assert [activity.content for activity in received] == ["我一般坐二楼靠窗"]
        async with connect(sandbox_database) as conn:
            outbox = await (
                await conn.execute(
                    "SELECT outbox_id, status, channel_receipt FROM public.outbox ORDER BY seq_in_batch"
                )
            ).fetchall()
            assert [(status, receipt) for _, status, receipt in outbox] == [
                ("unverified", None),
                ("cancelled", None),
            ]
            assert await (
                await conn.execute("SELECT status FROM public.reservations ORDER BY reservation_id")
            ).fetchall() == [("reserved",), ("reserved",), ("released",)]
            assert await (await conn.execute("SELECT text FROM public.self_facts")).fetchall() == []
        await clock.advance(timedelta(seconds=60))
        assert await _received(life, clock, phone) == received
        delivered = received[0]
        assert (delivered.client_ref is not None) is echo
        receipt = Receipt(str(delivered.sim_seq), delivered.delivered_world_time)
        async with connect(sandbox_database) as conn:
            assert await (
                await conn.execute(
                    "SELECT status, channel_receipt FROM public.outbox WHERE outbox_id = %s",
                    (outbox[0][0],),
                )
            ).fetchone() == ("sent", receipt.channel_receipt)

        async def reconfirm() -> None:
            async with life.store.transaction(clock, "重复确认测试") as tx:
                assert await confirm_sent(tx, outbox[0][0], receipt)

        duplicate = clock.spawn(reconfirm(), name="重复确认")
        await clock.advance(timedelta(0))
        duplicate.result()
        async with connect(sandbox_database) as conn:
            assert await (
                await conn.execute(
                    "SELECT content FROM public.messages WHERE direction = 'outbound'"
                )
            ).fetchall() == [("我一般坐二楼靠窗",)]
            assert await (
                await conn.execute("SELECT text FROM public.self_facts ORDER BY text")
            ).fetchall() == sorted([("常坐二楼",), ("习惯靠窗",)])
            assert await (
                await conn.execute(
                    "SELECT status, channel_receipt FROM public.outbox WHERE outbox_id = %s",
                    (outbox[0][0],),
                )
            ).fetchone() == ("sent", receipt.channel_receipt)


async def test_split_chat_does_not_claim_detail_belonging_to_failed_message(
    sandbox_database: Config,
) -> None:
    first = "啊" * 35 + "，" + "哈哈" * 10
    fact = "我一般坐二楼靠窗"
    reply = _reply(first, fact, details=((2, "常坐二楼"),))
    async with _scenario(
        sandbox_database,
        reply,
        steps=[SendStep(), SendStep(), SendStep(outcome="failed")],
    ) as scenario:
        life, clock, phone = scenario
        life.submit(Inbound("小顾", "你常去图书馆吗"))
        await clock.advance(timedelta(minutes=2))
        assert [item.content for item in await _received(life, clock, phone)] == [
            first[:36],
            first[36:],
        ]
        async with connect(sandbox_database) as conn:
            assert await (
                await conn.execute(
                    """
                    SELECT o.content, o.status, r.status
                    FROM public.reservations r JOIN public.outbox o USING (outbox_id)
                    """
                )
            ).fetchall() == [(fact, "failed", "released")]
            assert await (await conn.execute("SELECT text FROM public.self_facts")).fetchall() == []


@pytest.mark.parametrize("echo", [True, False])
async def test_reconciliation_requires_exact_or_bidirectionally_unique_match(
    sandbox_database: Config,
    echo: bool,
) -> None:
    async with _scenario(
        sandbox_database,
        _reply("好"),
        _reply("好"),
        steps=[SendStep(delay=timedelta(seconds=20)), SendStep(outcome="uncertain")],
        echo=echo,
    ) as scenario:
        life, clock, phone = scenario
        life.submit(Inbound("小顾", "第一句"))
        await clock.advance(timedelta(seconds=15))
        life.submit(Inbound("小顾", "第二句"))
        await clock.advance(timedelta(minutes=2))
        received = await _received(life, clock, phone)
        assert [item.content for item in received] == ["好"]
        async with connect(sandbox_database) as conn:
            rows = await (
                await conn.execute(
                    """
                    SELECT o.status, o.channel_receipt
                    FROM public.outbox o JOIN public.batches b USING (batch_id)
                    ORDER BY b.batch_seq
                    """
                )
            ).fetchall()
        assert rows[0] == ("unverified", None)
        assert rows[1] == (("sent", str(received[0].sim_seq)) if echo else ("unverified", None))


async def test_non_echo_reconciliation_refuses_two_deliveries_for_one_outbox(
    sandbox_database: Config,
) -> None:
    async def duplicate_delivery(receipt: Receipt) -> None:
        with clock.no_park("模拟渠道写入额外的同文送达"):
            async with connect(sandbox_database) as conn:
                await conn.execute(
                    """
                    INSERT INTO public.cli_sim_deliveries (
                        character_id, self_account, channel_conversation_key, kind,
                        content, delivered_world_time
                    )
                    SELECT character_id, self_account, channel_conversation_key, kind,
                           content, delivered_world_time
                    FROM public.cli_sim_deliveries WHERE sim_seq = %s
                    """,
                    (int(receipt.channel_receipt),),
                )

    async with _scenario(
        sandbox_database,
        _reply("好"),
        steps=[SendStep(outcome="uncertain", after_delivery=duplicate_delivery)],
        echo=False,
    ) as scenario:
        life, clock, phone = scenario
        life.submit(Inbound("小顾", "今天能来吗"))
        await clock.advance(timedelta(minutes=2))

        deliveries = await _received(life, clock, phone)
        assert [(delivery.content, delivery.client_ref) for delivery in deliveries] == [
            ("好", None),
            ("好", None),
        ]
        async with connect(sandbox_database) as conn:
            assert await (
                await conn.execute(
                    "SELECT status, reconcile_attempts FROM public.mailbox WHERE kind = 'reconcile'"
                )
            ).fetchall() == [("pending", 1)]
            assert await (
                await conn.execute("SELECT status, channel_receipt FROM public.outbox")
            ).fetchall() == [("unverified", None)]
            assert not await (
                await conn.execute(
                    "SELECT content FROM public.messages WHERE direction = 'outbound'"
                )
            ).fetchall()


async def test_second_uncertain_send_reconciles_from_its_own_start_time(
    sandbox_database: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _scenario(
        sandbox_database,
        _reply("我看到了", "我晚上有空"),
        steps=[SendStep(), SendStep(outcome="uncertain")],
        echo=False,
    ) as scenario:
        life, clock, phone = scenario
        lookups: list[tuple[str, datetime, UUID]] = []
        find_sent = phone.find_sent

        async def record_lookup(
            conversation: Conversation, text: str, after: datetime, client_ref: UUID
        ) -> tuple[Receipt, ...]:
            lookups.append((text, after, client_ref))
            return await find_sent(conversation, text, after, client_ref)

        monkeypatch.setattr(phone, "find_sent", record_lookup)
        life.submit(Inbound("小顾", "今晚一起走吗"))
        await clock.advance(timedelta(seconds=10))
        async with connect(sandbox_database) as conn:
            first, second = await (
                await conn.execute(
                    "SELECT outbox_id, send_started_world_time, status FROM public.outbox"
                    " ORDER BY seq_in_batch"
                )
            ).fetchall()
        assert (first[2], second[2]) == ("sent", "unverified")
        assert first[1] < second[1]
        assert not lookups

        await clock.advance(timedelta(minutes=1))

        deliveries = await _received(life, clock, phone)
        assert [delivery.content for delivery in deliveries] == ["我看到了", "我晚上有空"]
        assert lookups == [("我晚上有空", second[1], second[0])]
        async with connect(sandbox_database) as conn:
            assert await (
                await conn.execute(
                    "SELECT status, channel_receipt FROM public.outbox WHERE outbox_id = %s",
                    (second[0],),
                )
            ).fetchone() == ("sent", str(deliveries[1].sim_seq))
