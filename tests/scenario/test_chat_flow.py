import asyncio
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

import pytest
from psycopg.rows import TupleRow

from human.channels.base import Conversation
from human.channels.cli_sim import Activity, CliSim
from human.config import Config, DurationRange, RuntimeConfig
from human.core.clock import TZ, Clock, SimClock
from human.core.events import EventType
from human.llm.provider import FakeProvider, Request, RequestRejected, Response
from human.mind.chat import ChatOutput, MessageDraft, NewDetail
from human.runtime.life import Life, ModeChange, TimeJump, start_runtime, switch_mode
from human.store.chat import Inbound, read_character
from human.store.db import connect

pytestmark = pytest.mark.asyncio


def _reply(text: str, *, detail: str | None = None) -> Response:
    return Response(
        ChatOutput(
            reply="now",
            inner_thought="现在方便回",
            messages=[MessageDraft(key="m1", text=text)],
            new_details=[NewDetail(message_key="m1", text=detail)] if detail else [],
        ).model_dump_json(),
        "stop",
    )


def _later() -> Response:
    return Response(
        ChatOutput(
            reply="later", later_minutes=20, inner_thought="忙完手上的事再说"
        ).model_dump_json(),
        "stop",
    )


@dataclass
class Scenario:
    runtime: Life
    clock: SimClock
    channel: CliSim
    provider: FakeProvider
    config: Config
    character_id: UUID

    def inbound(self, text: str, seq: int, peer: str = "小周") -> None:
        self.runtime.submit(Inbound(peer_name=peer, content=text, channel_seq=seq))

    async def advance(self, seconds: float = 0) -> None:
        await self.clock.advance(timedelta(seconds=seconds))

    async def history(self, peer: str = "小周") -> tuple[Activity, ...]:
        return await self._probe(
            self.channel.history(
                Conversation(self.character_id, "cli_sim", self.config.character, peer)
            )
        )

    async def select(self, query: str, params: tuple[object, ...] = ()) -> list[TupleRow]:
        async def read() -> list[TupleRow]:
            with self.clock.no_park("chat assertions"):
                async with connect(self.config) as conn:
                    return await (await conn.execute(query, params)).fetchall()

        return await self._probe(read())

    async def _probe[T](self, query: Coroutine[Any, Any, T]) -> T:
        probe = self.clock.spawn(query, name="chat-assertions")
        await self.advance()
        return probe.result()


@asynccontextmanager
async def _scenario(
    config: Config,
    *outcomes: Response | BaseException,
    normal: bool = True,
    sim_idle_seconds: float = 3600,
    provider_factory: Callable[[Clock], FakeProvider] | None = None,
) -> AsyncIterator[Scenario]:
    settings = RuntimeConfig(
        free_glance_seconds=DurationRange(minimum=60, maximum=60),
        thinking_seconds=DurationRange(minimum=10, maximum=10),
        typing_jitter_seconds=0,
        sim_idle_seconds=sim_idle_seconds,
    )
    routes = {
        **config.llm.routes,
        "chat": config.llm.routes["chat"].model_copy(update={"fallback": None}),
    }
    config = config.model_copy(
        update={"runtime": settings, "llm": config.llm.model_copy(update={"routes": routes})}
    )
    if normal:
        await switch_mode(config, "normal")
    character_id, _ = await read_character(config)
    provider: FakeProvider | None = None

    def make_provider(clock: Clock) -> FakeProvider:
        nonlocal provider
        provider = (
            provider_factory(clock)
            if provider_factory is not None
            else FakeProvider(clock, outcomes)
        )
        return provider

    runtime = await start_runtime(config, provider_factory=make_provider)
    try:
        assert isinstance(runtime.clock, SimClock)
        assert isinstance(runtime.channel, CliSim)
        assert provider is not None
        yield Scenario(runtime, runtime.clock, runtime.channel, provider, config, character_id)
    finally:
        await runtime.stop()


def _effects(history: tuple[Activity, ...]) -> list[tuple[str, str | int | None]]:
    return [
        (entry.kind, entry.content if entry.kind == "message" else entry.up_to_seq)
        for entry in history
    ]


async def test_duplicate_and_burst_share_one_read_and_one_reply(sandbox_database: Config) -> None:
    async with _scenario(
        sandbox_database, _reply("我一般坐二楼靠窗", detail="常坐图书馆二楼靠窗")
    ) as chat:
        chat.inbound("晚上去图书馆吗", 1)
        await chat.advance()
        pending = (
            "SELECT due_world_time FROM public.mailbox WHERE kind = 'read' AND status = 'pending'"
        )
        due_before_duplicate = await chat.select(pending)
        assert len(due_before_duplicate) == 1

        await chat.advance(20)
        chat.inbound("晚上去图书馆吗", 1)
        await chat.advance()
        assert await chat.select(pending) == due_before_duplicate
        assert await chat.select("SELECT version FROM public.conversations") == [(1,)]

        chat.inbound("我打算去二楼", 2)
        await chat.advance(20)
        chat.inbound("你想坐哪里呀", 3)
        await chat.advance(59)
        assert await chat.history() == ()
        assert chat.provider.requests == []
        await chat.advance(1)
        assert _effects(await chat.history()) == [("read", 3)]
        await chat.advance(20)
        assert _effects(await chat.history()) == [
            ("read", 3),
            ("message", "我一般坐二楼靠窗"),
        ]

        assert await chat.select("SELECT version FROM public.conversations") == [(3,)]
        assert await chat.select(
            "SELECT direction, content FROM public.messages ORDER BY sent_world_time, message_id"
        ) == [
            ("inbound", "晚上去图书馆吗"),
            ("inbound", "我打算去二楼"),
            ("inbound", "你想坐哪里呀"),
            ("outbound", "我一般坐二楼靠窗"),
        ]
        assert await chat.select("SELECT text FROM public.self_facts") == [("常坐图书馆二楼靠窗",)]
        assert len(chat.provider.requests) == 1
        context = chat.provider.requests[0].messages[1]["content"]
        assert isinstance(context, str)
        assert all(text in context for text in ("晚上去图书馆吗", "我打算去二楼", "你想坐哪里呀"))


async def test_configured_lin_role_runs_through_the_0005_private_chat(database_factory) -> None:
    config = (await database_factory(character="lin-su")).config
    voice = config.character_pack.voice
    cue = "我刚才没按约定来，隔了几小时才看到消息。"
    reply = "知道了，我们下次提前说一声。"
    async with _scenario(config, _reply(reply)) as chat:
        wake = datetime(2026, 11, 26, 8, 30, tzinfo=TZ)
        now = chat.clock.now()
        assert await chat.select(
            """
            SELECT data->>'kind', data->>'phone_availability', end_at
            FROM public.schedule_blocks WHERE start_at <= %s AND end_at > %s
            """,
            (now, now),
        ) == [("sleep", "unavailable", wake)]
        chat.inbound(cue, 1)
        await chat.advance(120)
        assert await chat.history() == ()
        assert chat.provider.requests == []
        await chat.clock.advance_to(wake)
        await chat.advance(120)
        assert await chat.select("SELECT slug, display_name FROM public.characters") == [
            ("lin-su", "林素")
        ]
        assert await chat.select("SELECT self_account FROM public.conversations") == [("lin-su",)]
        assert await chat.select("SELECT persona_version FROM public.decision_records") == [
            (voice.persona_version,)
        ]
        activities = await chat.history()
        assert _effects(activities) == [("read", 1), ("message", reply)]
        assert [entry.display_name for entry in activities] == ["林素", "林素"]
        (request,) = chat.provider.requests
        system, context = (message["content"] for message in request.messages)
        assert isinstance(system, str) and isinstance(context, str)
        assert system.startswith(voice.fixed_system_prefix)
        assert "南京" in system and "你（林素）" in context and cue in context
        assert "姜海怡" not in system + context and "嘴硬" not in system


async def test_in_process_resume_reschedules_paused_arrivals_once(sandbox_database: Config) -> None:
    async with _scenario(sandbox_database, _reply("这就来"), normal=False) as chat:
        chat.inbound("到图书馆了", 1)
        chat.inbound("门口等你", 2)
        await chat.advance(150)
        assert await chat.history() == ()
        assert chat.provider.requests == []

        chat.runtime.submit(ModeChange("normal"))
        await chat.advance(59)
        assert await chat.history() == ()
        await chat.advance(21)
        assert _effects(await chat.history()) == [("read", 2), ("message", "这就来")]
        assert len(chat.provider.requests) == 1


async def test_external_pause_is_applied_even_across_one_rescan(sandbox_database: Config) -> None:
    async with _scenario(
        sandbox_database, _reply("取消的旧回复"), _reply("暂停后重想的回复"), sim_idle_seconds=20
    ) as chat:
        chat.inbound("你要怎么回", 1)
        await chat.advance(60)
        assert _effects(await chat.history()) == [("read", 1)]
        assert await chat.select("SELECT status FROM public.outbox") == [("planned",)]

        # Separate database connections with no simulated time advance or runtime wake.
        await asyncio.create_task(switch_mode(chat.config, "paused"))
        await asyncio.create_task(switch_mode(chat.config, "normal"))
        assert await chat.select(
            "SELECT status FROM public.outbox WHERE content = '取消的旧回复'"
        ) == [("cancelled",)]
        assert await chat.select("SELECT mode FROM public.character_state") == [("normal",)]

        await chat.advance(640)
        assert _effects(await chat.history()) == [
            ("read", 1),
            ("message", "暂停后重想的回复"),
        ]
        assert len(chat.provider.requests) == 2


async def test_external_resume_is_observed_by_idle_recheck(sandbox_database: Config) -> None:
    async with _scenario(
        sandbox_database, _reply("好啊"), normal=False, sim_idle_seconds=15
    ) as chat:
        chat.inbound("明天一起去吗", 1)
        await chat.advance(120)
        assert await chat.history() == ()
        await asyncio.create_task(switch_mode(chat.config, "normal"))
        await chat.advance(14)
        assert await chat.history() == ()
        await chat.advance(1)
        assert _effects(await chat.history()) == [("read", 1)]
        await chat.advance(20)
        assert _effects(await chat.history()) == [("read", 1), ("message", "好啊")]


async def test_seen_no_reply_records_private_reason(sandbox_database: Config) -> None:
    seen = Response(
        ChatOutput(reply="seen_no_reply", inner_thought="表情包不用接").model_dump_json(),
        "stop",
    )
    async with _scenario(sandbox_database, seen) as chat:
        chat.inbound("[表情包]", 1)
        await chat.advance(1200)
        assert _effects(await chat.history()) == [("read", 1)]
        assert await chat.select(
            "SELECT decision->>'reply', decision->>'inner_thought' FROM public.decision_records"
        ) == [("seen_no_reply", "表情包不用接")]
        assert len(chat.provider.requests) == 1


async def test_later_waits_twenty_minutes_and_keeps_its_watermark(sandbox_database: Config) -> None:
    async with _scenario(sandbox_database, _later(), _reply("刚忙完")) as chat:
        chat.inbound("晚上有空不", 1)
        await chat.advance(60)
        assert _effects(await chat.history()) == [("read", 1)]
        await chat.advance(19 * 60 + 59)
        assert len(chat.provider.requests) == 1
        assert _effects(await chat.history()) == [("read", 1)]
        await chat.advance(1)
        assert len(chat.provider.requests) == 2
        await chat.advance(20)
        assert _effects(await chat.history()) == [("read", 1), ("message", "刚忙完")]
        assert await chat.select(
            "SELECT trigger_kind, based_on_version, read_watermark_seq"
            " FROM public.thoughts ORDER BY thought_seq"
        ) == [("read", 1, 1), ("later", 1, 1)]


@pytest.mark.parametrize("kind", ["later", "rethink"])
async def test_new_read_obsoletes_the_old_due_work(sandbox_database: Config, kind: str) -> None:
    prior = _later() if kind == "later" else RequestRejected()
    async with _scenario(sandbox_database, prior, _reply("我看到你补的那句了")) as chat:
        chat.inbound("你在食堂吗", 1)
        await chat.advance(60)
        assert await chat.select("SELECT kind FROM public.mailbox WHERE status = 'pending'") == [
            (kind,)
        ]

        chat.inbound("发现你没在，我先去排队", 2)
        await chat.advance(80)
        expected = [("read", 1), ("read", 2), ("message", "我看到你补的那句了")]
        assert _effects(await chat.history()) == expected
        await chat.advance(1200)
        assert len(chat.provider.requests) == 2
        assert _effects(await chat.history()) == expected
        assert await chat.select("SELECT status FROM public.mailbox WHERE kind = %s", (kind,)) == [
            ("superseded",)
        ]


async def test_model_failure_retries_original_read_at_most_twice(sandbox_database: Config) -> None:
    async with _scenario(sandbox_database, *(RequestRejected() for _ in range(3))) as chat:
        chat.inbound("在吗", 1)
        await chat.advance(60 + 3 * 600)
        assert _effects(await chat.history()) == [("read", 1)]
        assert len(chat.provider.requests) == 3
        assert await chat.select(
            "SELECT based_on_version, read_watermark_seq, retry_count, status"
            " FROM public.thoughts ORDER BY thought_seq"
        ) == [(1, 1, 0, "failed"), (1, 1, 1, "failed"), (1, 1, 2, "failed")]
        assert await chat.select(
            "SELECT count(*) FROM public.domain_events WHERE event_type = %s",
            (str(EventType.THOUGHT_GAVE_UP),),
        ) == [(1,)]


class _GatedProvider(FakeProvider):
    def __init__(self, clock: Clock) -> None:
        super().__init__(clock, [_reply("乙等到回复"), _reply("甲等到回复")])
        self.gate = clock.event()
        self.a_waiting = False

    async def complete(self, request: Request) -> Response:
        context = request.messages[1]["content"]
        if isinstance(context, str) and "甲的首条私聊" in context:
            self.a_waiting = True
            await self.gate.wait()
        return await super().complete(request)


async def test_first_turn_for_b_finishes_while_a_is_gated(sandbox_database: Config) -> None:
    async with _scenario(sandbox_database, provider_factory=_GatedProvider) as chat:
        chat.inbound("甲的首条私聊", 1, peer="小甲")
        chat.inbound("乙的首条私聊", 1, peer="小乙")
        await chat.advance(80)
        provider = chat.provider
        assert isinstance(provider, _GatedProvider)
        assert provider.a_waiting
        assert _effects(await chat.history("小甲")) == [("read", 1)]
        assert _effects(await chat.history("小乙")) == [("read", 1), ("message", "乙等到回复")]

        provider.gate.set()
        await chat.advance(20)
        assert _effects(await chat.history("小甲")) == [("read", 1), ("message", "甲等到回复")]
        assert _effects(await chat.history("小乙")) == [("read", 1), ("message", "乙等到回复")]
        assert len(provider.requests) == 2


class _GatedFirstTurn(FakeProvider):
    def __init__(self, clock: Clock, *, follow_up: str = "看到你补的消息了") -> None:
        super().__init__(
            clock,
            [
                _reply("旧的未发送细节", detail="不能登记成她说过的话"),
                _reply(follow_up),
            ],
        )
        self.gate = clock.event()

    async def complete(self, request: Request) -> Response:
        response = await super().complete(request)
        if len(self.requests) == 1:
            await self.gate.wait()
        return response


async def test_new_unread_message_discards_an_inflight_thought(sandbox_database: Config) -> None:
    async with _scenario(sandbox_database, provider_factory=_GatedFirstTurn) as chat:
        provider = chat.provider
        assert isinstance(provider, _GatedFirstTurn)
        chat.inbound("最早那句", 1)
        await chat.advance(60)
        assert len(provider.requests) == 1

        chat.inbound("这句刚到还没读", 2)
        await chat.advance()
        provider.gate.set()
        await chat.advance(59)
        assert len(provider.requests) == 1
        assert _effects(await chat.history()) == [("read", 1)]
        assert await chat.select("SELECT status FROM public.thoughts") == [("discarded",)]
        assert await chat.select("SELECT content FROM public.outbox") == []
        assert await chat.select("SELECT payload FROM public.reservations") == []

        await chat.advance(21)
        assert len(provider.requests) == 2
        assert _effects(await chat.history()) == [
            ("read", 1),
            ("read", 2),
            ("message", "看到你补的消息了"),
        ]
        assert await chat.select("SELECT text FROM public.self_facts") == []


async def test_pause_then_resume_discards_model_reply_still_in_flight(
    sandbox_database: Config,
) -> None:
    async with _scenario(
        sandbox_database,
        provider_factory=lambda clock: _GatedFirstTurn(clock, follow_up="刚回来，现在有空啦"),
    ) as chat:
        provider = chat.provider
        assert isinstance(provider, _GatedFirstTurn)
        chat.inbound("有空吗", 1)
        await chat.advance(60)
        assert len(provider.requests) == 1

        chat.runtime.submit(ModeChange("paused"))
        await chat.advance()
        assert await chat.select("SELECT mode FROM public.character_state") == [("paused",)]
        chat.runtime.submit(ModeChange("normal"))
        await chat.advance()
        assert await chat.select("SELECT mode FROM public.character_state") == [("normal",)]
        assert len(provider.requests) == 1

        provider.gate.set()
        await chat.advance(40)
        assert _effects(await chat.history()) == [("read", 1), ("message", "刚回来，现在有空啦")]
        assert len(provider.requests) == 2
        assert await chat.select(
            """
            SELECT trigger_kind, status, decision_id IS NOT NULL
            FROM public.thoughts ORDER BY thought_seq
            """
        ) == [("read", "discarded", False), ("rethink", "done", True)]
        assert await chat.select("SELECT text FROM public.self_facts") == []


async def test_sleeping_character_waits_until_morning_to_read(sandbox_database: Config) -> None:
    async with _scenario(sandbox_database, _reply("刚醒哈哈")) as chat:
        overnight = (chat.clock.now() + timedelta(days=1)).replace(hour=3, minute=0)
        chat.runtime.submit(TimeJump(overnight))
        await chat.clock.advance_to(overnight)
        [(wake,)] = await chat.select(
            "SELECT end_at FROM public.schedule_blocks WHERE start_at <= %s AND end_at > %s",
            (overnight, overnight),
        )
        chat.inbound("你睡了吗", 1)
        await chat.clock.advance_to(wake - timedelta(seconds=1))
        assert await chat.history() == ()
        assert chat.provider.requests == []
        await chat.advance(1)
        assert _effects(await chat.history()) == [("read", 1)]
        await chat.advance(20)
        assert _effects(await chat.history()) == [("read", 1), ("message", "刚醒哈哈")]


class _SaturatedThoughtProvider(FakeProvider):
    def __init__(self, clock: Clock) -> None:
        super().__init__(clock, [_reply("暂停前想好的话")] * 3 + [_reply("恢复后新想的话")] * 5)
        self.gate = clock.event()

    async def complete(self, request: Request) -> Response:
        response = await super().complete(request)
        if len(self.requests) <= 3:
            await self.gate.wait()
        return response


async def test_pause_discards_waiting_thought_and_invalidates_results_returned_during_pause(
    sandbox_database: Config,
) -> None:
    async with _scenario(sandbox_database, provider_factory=_SaturatedThoughtProvider) as chat:
        provider = chat.provider
        assert isinstance(provider, _SaturatedThoughtProvider)
        peers = [f"同学{i}" for i in range(4)]
        for peer in peers:
            chat.inbound("在忙吗", 1, peer=peer)
        await chat.advance(60)
        assert len(provider.requests) == 3

        chat.runtime.submit(ModeChange("paused"))
        await chat.advance()
        provider.gate.set()
        await chat.advance()
        assert len(provider.requests) == 3
        assert await chat.select(
            "SELECT status, count(*) FROM public.thoughts GROUP BY status ORDER BY status"
        ) == [("done", 3), ("queued", 1)]

        chat.runtime.submit(ModeChange("normal"))
        await chat.advance(30)
        assert len(provider.requests) == 7
        for peer in peers:
            assert _effects(await chat.history(peer)) == [
                ("read", 1),
                ("message", "恢复后新想的话"),
            ]
        assert await chat.select(
            "SELECT count(*) FROM public.thoughts WHERE status = 'discarded'"
        ) == [(4,)]


@pytest.mark.parametrize("new_message_during_pause", [False, True])
async def test_paused_waiter_skips_model_after_resuming(
    sandbox_database: Config, new_message_during_pause: bool
) -> None:
    async with _scenario(sandbox_database, provider_factory=_SaturatedThoughtProvider) as chat:
        provider = chat.provider
        assert isinstance(provider, _SaturatedThoughtProvider)
        for peer in ("阿甲", "阿乙", "阿丙"):
            chat.inbound("在忙吗", 1, peer=peer)
        await chat.advance(60)
        assert len(provider.requests) == 3

        fourth = "阿丁"
        chat.inbound("忙完说一声", 1, peer=fourth)
        await chat.advance(60)
        thoughts = """
            SELECT t.trigger_kind, t.based_on_version, t.status,
                   EXISTS (SELECT 1 FROM public.llm_calls l WHERE l.trace_id = t.trace_id)
            FROM public.thoughts t JOIN public.conversations c USING (conversation_id)
            WHERE c.channel_conversation_key = %s
            ORDER BY t.thought_seq
            """
        assert await chat.select(thoughts, (fourth,)) == [("read", 1, "queued", False)]

        chat.runtime.submit(ModeChange("paused"))
        if new_message_during_pause:
            chat.inbound("我先出门啦", 2, peer=fourth)
        chat.runtime.submit(ModeChange("normal"))
        await chat.advance()
        assert await chat.select("SELECT mode FROM public.character_state") == [("normal",)]
        assert len(provider.requests) == 3

        provider.gate.set()
        await chat.advance(80)
        assert len(provider.requests) == 7
        expected_thought = (
            ("read", 2, "done", True) if new_message_during_pause else ("rethink", 1, "done", True)
        )
        assert await chat.select(thoughts, (fourth,)) == [
            ("read", 1, "discarded", False),
            expected_thought,
        ]
        expected_effects = [("read", 1)]
        if new_message_during_pause:
            expected_effects.append(("read", 2))
        assert _effects(await chat.history(fourth)) == [
            *expected_effects,
            ("message", "恢复后新想的话"),
        ]


async def test_paused_waiter_stays_invalidated_on_restart(sandbox_database: Config) -> None:
    fourth = "阿丁"
    thoughts = """
        SELECT t.trigger_kind, t.status,
               EXISTS (SELECT 1 FROM public.llm_calls l WHERE l.trace_id = t.trace_id)
        FROM public.thoughts t JOIN public.conversations c USING (conversation_id)
        WHERE c.channel_conversation_key = %s
        ORDER BY t.thought_seq
        """
    async with _scenario(sandbox_database, provider_factory=_SaturatedThoughtProvider) as chat:
        for peer in ("阿甲", "阿乙", "阿丙"):
            chat.inbound("在忙吗", 1, peer=peer)
        await chat.advance(60)
        chat.inbound("忙完说一声", 1, peer=fourth)
        await chat.advance(60)
        assert len(chat.provider.requests) == 3
        chat.runtime.submit(ModeChange("paused"))
        chat.runtime.submit(ModeChange("normal"))
        await chat.advance()
        assert await chat.select(thoughts, (fourth,)) == [("read", "queued", False)]

    replies = [_reply("现在有空啦")] * 4
    async with _scenario(sandbox_database, *replies) as restarted:
        await restarted.advance(30)
        assert await restarted.select(thoughts, (fourth,)) == [
            ("read", "discarded", False),
            ("rethink", "done", True),
        ]
        assert _effects(await restarted.history(fourth)) == [
            ("read", 1),
            ("message", "现在有空啦"),
        ]


async def test_later_beyond_world_time_range_retries_without_blocking_mailbox(
    sandbox_database: Config,
) -> None:
    late = Response(
        '{"reply":"later","later_minutes":5000000000,"inner_thought":"很久以后才方便"}',
        "stop",
    )
    async with _scenario(sandbox_database, late, _reply("隔一会儿回")) as chat:
        chat.inbound("等你空了说一声", 1)
        await chat.advance(60)
        assert await chat.select("SELECT status FROM public.thoughts") == [("failed",)]
        assert _effects(await chat.history()) == [("read", 1)]
        await chat.advance(20)
        assert len(chat.provider.requests) == 1
        await chat.advance(600)
        assert _effects(await chat.history()) == [("read", 1), ("message", "隔一会儿回")]
