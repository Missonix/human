from datetime import datetime, timedelta
from uuid import UUID

import pytest
from conftest import DatabaseFactory
from test_m3_world_receipts import _plan, _reply

from human import startup
from human.channels.base import (
    AudienceChangedRejected,
    Conversation,
    KeyFactChangedRejected,
    SendFailed,
    SendUncertain,
)
from human.channels.cli_sim import CliSim, SendStep
from human.config import Config
from human.core.clock import TZ, SimClock
from human.core.ids import new_id
from human.runtime.life import switch_mode
from human.store.chat import ChatStore
from human.store.chat_outbox import begin_send
from human.store.db import connect


async def _phone(config):
    await switch_mode(config, "normal")
    async with startup.check(config) as conn:
        character_id, _, started_at, _ = await startup.character_state(conn, config.character)
    clock = SimClock(started_at)
    await clock.advance(timedelta())
    conversation = Conversation(character_id, "cli_sim", "jiang-haiyi", "小周")
    return clock, conversation


async def _start_delivery(
    config: Config, clock: SimClock, conversation: Conversation, text: str
) -> tuple[Conversation, UUID]:
    store = ChatStore(config, conversation.character_id)
    outbox_id = await _plan(
        store,
        clock,
        conversation.channel_conversation_key,
        "收到吗？",
        _reply(text),
        self_account=conversation.self_account,
    )
    async with store.transaction(clock, "准备独立渠道测试") as tx:
        delivery = await begin_send(tx, outbox_id)
    assert delivery is not None
    return delivery.conversation, outbox_id


@pytest.mark.asyncio
async def test_uncertain_delivery_and_idempotent_reads_survive_reopening(sandbox_database):
    config = sandbox_database
    clock, conversation = await _phone(config)
    client_ref = None
    first_phone = CliSim(
        config, clock, send_steps=(SendStep(outcome="uncertain"), SendStep(outcome="failed"))
    )
    await clock.advance(timedelta(minutes=2))
    delivered_at = clock.now()

    async def deliver():
        nonlocal client_ref
        address, client_ref = await _start_delivery(config, clock, conversation, "看到啦")
        with pytest.raises(SendUncertain):
            await first_phone.send(address, "看到啦", client_ref)
        await first_phone.mark_read(conversation, 3)
        await first_phone.mark_read(conversation, 3)
        with pytest.raises(SendFailed):
            address, unsent = await _start_delivery(config, clock, conversation, "这句没送达")
            await first_phone.send(address, "这句没送达", unsent)

    try:
        delivery = clock.spawn(deliver(), name="phone-delivery")
        await clock.advance(timedelta())
        delivery.result()
        assert client_ref is not None
        activity = first_phone.drain_activity()
        assert [(row.kind, row.content, row.up_to_seq) for row in activity] == [
            ("message", "看到啦", None),
            ("read", None, 3),
        ]
        assert not first_phone.drain_activity()
        assert activity[0].sim_seq < activity[1].sim_seq

        second_phone = CliSim(config, clock)

        async def lookup():
            await second_phone.mark_read(conversation, 3)
            return (
                await second_phone.history(conversation),
                await second_phone.find_sent(conversation, "不同文本", delivered_at, client_ref),
                await second_phone.find_sent(conversation, "看到啦", delivered_at, new_id()),
            )

        observer = clock.spawn(lookup(), name="phone-reopened")
        await clock.advance(timedelta())
        history, found, missing = observer.result()
        assert history == tuple(activity)
        assert not second_phone.drain_activity()
        assert len(found) == 1
        assert found[0].channel_receipt == str(activity[0].sim_seq)
        assert found[0].delivered_world_time == delivered_at
        assert not missing

        async with startup.check(config) as conn:
            _, _, progress, _ = await startup.character_state(conn, config.character)
        assert progress == delivered_at
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_missing_client_ref_uses_text_time_and_account(sandbox_database):
    config = sandbox_database
    clock, conversation = await _phone(config)
    other_account = Conversation(conversation.character_id, "cli_sim", "other", "小周")
    phone = CliSim(config, clock, echo_client_ref=False)

    async def deliver():
        address, outbox_id = await _start_delivery(config, clock, conversation, "好")
        await phone.send(address, "好", outbox_id)
        await clock.sleep_until(clock.now() + timedelta(seconds=5))
        for target, text in ((conversation, "好"), (conversation, "好的"), (other_account, "好")):
            address, outbox_id = await _start_delivery(config, clock, target, text)
            await phone.send(address, text, outbox_id)

    async def lookup(after):
        return (
            await phone.find_sent(conversation, "好", after, new_id()),
            await phone.history(conversation),
        )

    try:
        started_at = clock.now()
        send = clock.spawn(deliver(), name="deliver-without-client-ref")
        await clock.advance(timedelta(seconds=5))
        send.result()
        observer = clock.spawn(lookup(clock.now()), name="lookup-by-content-time")
        await clock.advance(timedelta())
        found, history = observer.result()
        assert len(history) == 3
        assert history[0].delivered_world_time == started_at
        assert all(row.client_ref is None for row in history)
        assert len(found) == 1
        assert found[0].channel_receipt == str(history[1].sim_seq)
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_simulated_delay_times_out_and_gate_defers_delivery(sandbox_database):
    config = sandbox_database
    clock, conversation = await _phone(config)
    release = clock.event()
    phone = CliSim(
        config, clock, send_steps=(SendStep(delay=timedelta(seconds=30)), SendStep(gate=release))
    )

    async def deliver():
        address, expired = await _start_delivery(config, clock, conversation, "过期没送达")
        with pytest.raises(TimeoutError):
            async with clock.timeout_at(clock.now() + timedelta(seconds=10)):
                await phone.send(address, "过期没送达", expired)
        address, accepted = await _start_delivery(config, clock, conversation, "放行后送达")
        await phone.send(address, "放行后送达", accepted)

    try:
        deliver_task = clock.spawn(deliver(), name="delayed-and-gated-deliveries")
        await clock.advance(timedelta(seconds=20))
        assert not deliver_task.done()
        assert not phone.drain_activity()
        release.set()
        await clock.advance(timedelta())
        deliver_task.result()
        observer = clock.spawn(phone.history(conversation), name="phone-after-release")
        await clock.advance(timedelta())
        assert [row.content for row in observer.result()] == ["放行后送达"]
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_channel_rejects_unregistered_address_and_unmatched_sending_outbox(
    sandbox_database: Config,
) -> None:
    clock, conversation = await _phone(sandbox_database)
    phone = CliSim(sandbox_database, clock)

    async def deliver() -> None:
        with pytest.raises(AudienceChangedRejected):
            await phone.send(conversation, "没有会话", new_id())
        address, _ = await _start_delivery(sandbox_database, clock, conversation, "真实发件")
        with pytest.raises(AudienceChangedRejected):
            await phone.send(address, "真实发件", new_id())

    try:
        task = clock.spawn(deliver(), name="reject-unmatched-deliveries")
        await clock.advance(timedelta())
        task.result()
        async with connect(sandbox_database) as conn:
            assert await (
                await conn.execute("SELECT count(*) FROM public.cli_sim_deliveries")
            ).fetchone() == (0,)
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_channel_rechecks_facts_when_delivery_waits_across_cet6_boundary(
    database_factory: DatabaseFactory,
) -> None:
    before = datetime(2026, 12, 12, 17, 24, 55, tzinfo=TZ)
    config = (await database_factory(as_of=before)).config
    clock, conversation = await _phone(config)
    phone = CliSim(config, clock, send_steps=[SendStep(delay=timedelta(seconds=5))])
    old_fact = "我考过两次六级"

    async def deliver() -> None:
        address, outbox_id = await _start_delivery(config, clock, conversation, old_fact)
        with pytest.raises(KeyFactChangedRejected) as rejected:
            await phone.send(address, old_fact, outbox_id)
        assert rejected.value.fact_keys == ("cet6_attempts",)

    try:
        task = clock.spawn(deliver(), name="channel-crosses-cet6-boundary")
        await clock.advance(timedelta())
        assert not task.done()
        await clock.advance(timedelta(seconds=5))
        task.result()
        async with connect(config) as conn:
            assert (
                await (
                    await conn.execute("SELECT content FROM public.cli_sim_deliveries")
                ).fetchall()
                == []
            )
    finally:
        await clock.close()
