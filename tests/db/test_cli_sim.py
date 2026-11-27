from datetime import timedelta

import pytest

from human import startup
from human.channels.base import Conversation, SendFailed, SendUncertain
from human.channels.cli_sim import CliSim, SendStep
from human.core.clock import SimClock
from human.core.ids import new_id


async def _phone(config):
    async with startup.check(config) as conn:
        character_id, _, started_at, _ = await startup.character_state(conn, config.character)
    clock = SimClock(started_at)
    await clock.advance(timedelta())
    conversation = Conversation(character_id, "cli_sim", "jiang-haiyi", "小周")
    return clock, conversation


@pytest.mark.asyncio
async def test_uncertain_delivery_and_idempotent_reads_survive_reopening(sandbox_database):
    config = sandbox_database
    clock, conversation = await _phone(config)
    client_ref = new_id()
    first_phone = CliSim(
        config, clock, send_steps=(SendStep(outcome="uncertain"), SendStep(outcome="failed"))
    )
    await clock.advance(timedelta(minutes=2))
    delivered_at = clock.now()

    async def deliver():
        with pytest.raises(SendUncertain):
            await first_phone.send(conversation, "看到啦", client_ref)
        await first_phone.mark_read(conversation, 3)
        await first_phone.mark_read(conversation, 3)
        with pytest.raises(SendFailed):
            await first_phone.send(conversation, "这句没送达", new_id())

    try:
        delivery = clock.spawn(deliver(), name="phone-delivery")
        await clock.advance(timedelta())
        delivery.result()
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
        await phone.send(conversation, "好", new_id())
        await clock.sleep_until(clock.now() + timedelta(seconds=5))
        await phone.send(conversation, "好", new_id())
        await phone.send(conversation, "好的", new_id())
        await phone.send(other_account, "好", new_id())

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
        with pytest.raises(TimeoutError):
            async with clock.timeout_at(clock.now() + timedelta(seconds=10)):
                await phone.send(conversation, "过期没送达", new_id())
        await phone.send(conversation, "放行后送达", new_id())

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
