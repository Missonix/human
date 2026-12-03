from collections.abc import Callable, Iterable
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from json import dumps

import pytest
from test_chat_flow import Scenario

from human.channels.cli_sim import CliSim, SendStep
from human.config import Config, DurationRange
from human.core.clock import TZ, Clock, SimClock
from human.core.events import EventType
from human.llm.provider import FakeProvider, FakeStep, Request, RequestRejected, Response
from human.runtime.life import Hook, ModeChange, start_runtime, switch_mode
from human.store.chat import read_character

pytestmark = pytest.mark.asyncio

_MONDAY = datetime(2026, 11, 30, 20, tzinfo=TZ)
_THURSDAY = _MONDAY + timedelta(days=3)
_GREETING = "在吗"
_QUESTION = "面试咋样"
_PROMISE = "周四我问你"
_STATE = "SELECT status, run_seq, chances_used, interrupts FROM public.promises"
_NEXT_DUE = """
    SELECT due_world_time FROM public.mailbox WHERE kind = 'promise_due' AND status = 'pending'
"""
_SEND_FAILED_AT = "SELECT world_time FROM public.domain_events WHERE event_type = %s"
_WORLD_WORK_THROUGH = """
    SELECT
        (SELECT count(*) FROM public.world_jobs WHERE status <> 'applied'),
        (SELECT count(*) FROM public.alarms WHERE status = 'pending' AND due_world_time <= %s)
"""


def _response(
    *texts: str,
    topics: tuple[str, ...] = (),
    asks: dict[str, int | None] | None = None,
    later: bool = False,
) -> Response:
    output = {
        "reply": "later" if later else "now",
        "later_minutes": 4 if later else None,
        "inner_thought": "想好了",
        "messages": [{"key": f"m{index}", "text": text} for index, text in enumerate(texts)],
        "promises": [
            {"topic": topic, "when_text": "周四晚上", "message_key": "m0"} for topic in topics
        ],
        "due_promises": [
            {
                "handle": handle,
                "asked": index is not None,
                "message_key": f"m{index}" if index is not None else None,
            }
            for handle, index in (asks or {}).items()
        ],
    }
    return Response(dumps(output, ensure_ascii=False), "stop")


def _promise(*topics: str) -> Response:
    return _response(_PROMISE, topics=topics or ("问面试结果",))


def _ask() -> Response:
    return _response(_GREETING, _QUESTION, asks={"P1": 1})


@asynccontextmanager
async def _scenario(
    config: Config,
    *outcomes: Response | BaseException | FakeStep,
    send_steps: Iterable[SendStep] = (),
    provider_factory: Callable[[Clock], FakeProvider] | None = None,
    hook: Hook | None = None,
):
    zero = DurationRange(minimum=0, maximum=0)
    config = config.model_copy(
        update={
            "clock": config.clock.model_copy(update={"start": _MONDAY}),
            "runtime": config.runtime.model_copy(
                update={
                    "classes": (),
                    "free_glance_seconds": zero,
                    "class_glance_seconds": zero,
                    "read_quiet_seconds": 1,
                    "thinking_seconds": zero,
                    "typing_jitter_seconds": 0,
                }
            ),
            "llm": config.llm.model_copy(
                update={
                    "routes": {
                        **config.llm.routes,
                        "chat": config.llm.routes["chat"].model_copy(update={"fallback": None}),
                    }
                }
            ),
        }
    )
    await switch_mode(config, "normal")
    _, progress = await read_character(config, resume_thoughts=True)
    provider = None

    def make_provider(clock: Clock) -> FakeProvider:
        nonlocal provider
        provider = provider_factory(clock) if provider_factory else FakeProvider(clock, outcomes)
        return provider

    life = await start_runtime(
        config,
        start_at=max(_MONDAY, progress),
        provider_factory=make_provider,
        channel_factory=lambda clock: CliSim(config, clock, send_steps=send_steps),
        hook=hook,
    )
    try:
        assert isinstance(life.clock, SimClock)
        assert isinstance(life.channel, CliSim)
        assert provider is not None
        yield Scenario(life, life.clock, life.channel, provider, config, life.store.character_id)
    finally:
        await life.stop()


async def _receive(chat: Scenario, peer: str = "小周") -> list[str | None]:
    return [entry.content for entry in await chat.history(peer) if entry.kind == "message"]


async def _register(chat: Scenario) -> None:
    chat.inbound("周四下午面试", 1)
    await chat.advance(15)


def _context(request: Request) -> str:
    return "\n".join(
        message["content"]
        for message in request.messages
        if message["role"] == "user" and isinstance(message["content"], str)
    )


async def test_thursday_promise_is_registered_on_delivery_and_asked_once(sandbox_database):
    async with _scenario(sandbox_database, _promise(), _ask()) as chat:
        chat.inbound("周四下午面试", 1)
        await chat.advance(1)
        assert await chat.select(_STATE) == []
        assert await _receive(chat) == []

        await chat.advance(15)
        assert await chat.select(_STATE) == [("pending", 1, 0, 0)]
        assert await chat.select(_NEXT_DUE) == [(_THURSDAY,)]
        assert await _receive(chat) == [_PROMISE]

        await chat.clock.advance_to(_THURSDAY + timedelta(minutes=1))
        assert await chat.select(_STATE) == [("fulfilled", 1, 0, 0)]
        assert await _receive(chat) == [_PROMISE, _GREETING, _QUESTION]
        assert len(chat.provider.requests) == 2


async def test_two_due_thoughts_keep_distinct_due_handles_with_active_promise_context(
    sandbox_database,
):
    topics = ("问面试结果", "问考试成绩")
    async with _scenario(
        sandbox_database, _promise(*topics), _ask(), _response("考试咋样", asks={"P1": 0})
    ) as chat:
        await _register(chat)
        await chat.clock.advance_to(_THURSDAY + timedelta(minutes=1))

        contexts = [_context(request) for request in chat.provider.requests[1:]]
        assert len(contexts) == 2
        assert {topic for context in contexts for topic in topics if topic in context} == set(
            topics
        )
        due_lines = [
            next(line for line in context.splitlines() if line.startswith("[P1] 你之前答应过"))
            for context in contexts
        ]
        assert all(sum(topic in line for topic in topics) == 1 for line in due_lines)
        assert any("[A1]" in context and "[A2]" in context for context in contexts)
        assert all("[P1]" in context and "[P2]" not in context for context in contexts)
        assert await chat.select(
            """
            SELECT jsonb_array_length(input_snapshot -> 'due_promises')
            FROM public.thoughts WHERE trigger_kind = 'promise'
            """
        ) == [(1,), (1,)]
        assert await chat.select(_STATE) == [("fulfilled", 1, 0, 0)] * 2
        assert await _receive(chat) == [_PROMISE, _GREETING, _QUESTION, "考试咋样"]


@pytest.mark.parametrize(
    ("first_greeting", "first_question", "first_received"),
    [
        (SendStep(), SendStep(outcome="failed"), [_PROMISE, _GREETING]),
        (SendStep(delay=timedelta(seconds=11)), SendStep(), [_PROMISE]),
    ],
    ids=["definite-question-failure", "greeting-times-out"],
)
async def test_a_question_known_not_to_have_been_sent_uses_one_chance(
    sandbox_database, first_greeting, first_question, first_received
):
    # The timeout cancels the still-planned question, so it never consumes a channel step.
    steps = (SendStep(), first_greeting)
    if first_greeting.delay == timedelta():
        steps += (first_question,)
    async with _scenario(sandbox_database, _promise(), _ask(), _ask(), send_steps=steps) as chat:
        await _register(chat)
        await chat.clock.advance_to(_THURSDAY + timedelta(minutes=1))
        assert await chat.select(_STATE) == [("pending", 2, 1, 0)]
        assert await _receive(chat) == first_received
        assert len(chat.provider.requests) == 2
        [(next_due,)] = await chat.select(_NEXT_DUE)
        if first_question.outcome == "failed":
            [(failed_at,)] = await chat.select(_SEND_FAILED_AT, (EventType.SEND_FAILED,))
            assert next_due == failed_at + timedelta(minutes=30)
        else:
            assert _THURSDAY + timedelta(minutes=30) <= next_due < _THURSDAY + timedelta(minutes=31)

        await chat.clock.advance_to(next_due - timedelta(minutes=1))
        assert await _receive(chat) == first_received
        assert len(chat.provider.requests) == 2

        await chat.clock.advance_to(next_due + timedelta(minutes=1))
        assert await chat.select(_STATE) == [("fulfilled", 2, 1, 0)]
        assert await _receive(chat) == [*first_received, _GREETING, _QUESTION]
        assert len(chat.provider.requests) == 3


async def test_ordinary_reply_can_ask_during_the_proactive_cooldown(sandbox_database):
    ordinary = _response(_QUESTION, asks={"P1": 0})
    steps = (SendStep(), SendStep(), SendStep(outcome="failed"))
    async with _scenario(sandbox_database, _promise(), _ask(), ordinary, send_steps=steps) as chat:
        await _register(chat)
        await chat.clock.advance_to(_THURSDAY + timedelta(minutes=1))
        assert await chat.select(_STATE) == [("pending", 2, 1, 0)]
        assert await _receive(chat) == [_PROMISE, _GREETING]
        [(failed_at,)] = await chat.select(_SEND_FAILED_AT, (EventType.SEND_FAILED,))
        [(next_due,)] = await chat.select(_NEXT_DUE)
        assert next_due == failed_at + timedelta(minutes=30)

        await chat.clock.advance_to(failed_at + timedelta(minutes=1))
        chat.inbound("在", 2)
        await chat.advance(10)
        assert await chat.select(_STATE) == [("fulfilled", 2, 1, 0)]
        assert await _receive(chat) == [_PROMISE, _GREETING, _QUESTION]
        assert await chat.select(_NEXT_DUE) == [(next_due,)]
        assert len(chat.provider.requests) == 3
        context = _context(chat.provider.requests[-1])
        assert "[P1] 你之前答应过" in context and '对方："在"' in context

        await chat.clock.advance_to(next_due + timedelta(minutes=1))
        assert await chat.select(_STATE) == [("fulfilled", 2, 1, 0)]
        assert await chat.select(_NEXT_DUE) == []
        assert await _receive(chat) == [_PROMISE, _GREETING, _QUESTION]
        assert len(chat.provider.requests) == 3


async def test_question_timeout_leaves_the_promise_awaiting_without_another_attempt(
    sandbox_database,
):
    timeout = SendStep(delay=timedelta(seconds=11))
    async with _scenario(
        sandbox_database, _promise(), _ask(), send_steps=(SendStep(), SendStep(), timeout)
    ) as chat:
        await _register(chat)
        await chat.clock.advance_to(_THURSDAY + timedelta(minutes=1))
        assert await chat.select(_STATE) == [("awaiting", 1, 0, 0)]
        assert await chat.select(
            "SELECT status FROM public.outbox WHERE fulfills_promise_id IS NOT NULL"
        ) == [("unverified",)]
        await chat.advance(7200)
        assert await chat.select(_STATE) == [("awaiting", 1, 0, 0)]
        assert await chat.select(_NEXT_DUE) == []
        assert await _receive(chat) == [_PROMISE, _GREETING]
        assert len(chat.provider.requests) == 2


async def test_new_version_cancels_an_unstarted_proactive_batch_and_retries(sandbox_database):
    ordinary = _response("我也喜欢那本书")
    async with _scenario(sandbox_database, _promise(), _ask(), ordinary, _ask()) as chat:
        await _register(chat)
        await chat.clock.advance_to(_THURSDAY)
        assert await chat.select(_STATE) == [("asking", 1, 0, 0)]
        chat.inbound("我很喜欢这本书", 2)
        await chat.advance(30)

        assert await chat.select(
            """SELECT status, send_started_world_time FROM public.outbox
               WHERE fulfills_promise_id IS NOT NULL"""
        ) == [("cancelled", None)]
        assert await chat.select(_STATE) == [("pending", 2, 0, 1)]
        assert await _receive(chat) == [_PROMISE, "我也喜欢那本书"]
        [(next_due,)] = await chat.select(_NEXT_DUE)
        await chat.clock.advance_to(next_due + timedelta(minutes=1))
        assert await chat.select(_STATE) == [("fulfilled", 2, 0, 1)]
        assert await _receive(chat) == [_PROMISE, "我也喜欢那本书", _GREETING, _QUESTION]
        assert len(chat.provider.requests) == 4


class _GatedProvider(FakeProvider):
    def __init__(
        self,
        clock: Clock,
        outcomes: Iterable[Response],
        peers: Iterable[str],
    ) -> None:
        super().__init__(clock, outcomes)
        self.gates = {peer: clock.event() for peer in peers}

    async def complete(self, request: Request) -> Response:
        context = _context(request)
        for peer, gate in self.gates.items():
            if f'对方叫 "{peer}"' in context:
                self.requests.append(request)
                await gate.wait()
                return _response("收到")
        return await super().complete(request)


@pytest.mark.parametrize(
    ("topics", "max_concurrency"),
    [
        (("问面试结果",), 1),
        (("问面试结果",), 3),
        (("问面试结果", "问考试成绩"), 3),
    ],
)
async def test_reply_waiting_for_a_slot_claims_every_due_promise_before_proactive_thought(
    sandbox_database, topics, max_concurrency
):
    llm = sandbox_database.llm
    config = sandbox_database.model_copy(
        update={
            "llm": llm.model_copy(
                update={
                    "provider": llm.provider.model_copy(update={"max_concurrency": max_concurrency})
                }
            )
        }
    )
    messages = ("我也喜欢那本书", _QUESTION, "考试咋样")[: len(topics) + 1]
    outcomes = (
        _promise(*topics),
        _response(*messages, asks={f"P{i}": i for i in range(1, len(topics) + 1)}),
    )
    peers = ("甲", "乙", "丙")[:max_concurrency]
    async with _scenario(
        config, provider_factory=lambda clock: _GatedProvider(clock, outcomes, peers)
    ) as chat:
        await _register(chat)
        await chat.clock.advance_to(_THURSDAY - timedelta(seconds=10))
        for peer in peers:
            chat.inbound("等等", 1, peer)
        await chat.advance(1)
        assert len(chat.provider.requests) == 1 + max_concurrency

        chat.inbound("我很喜欢这本书", 2)
        await chat.clock.advance_to(_THURSDAY)
        assert len(chat.provider.requests) == 1 + max_concurrency
        assert isinstance(chat.provider, _GatedProvider)
        for gate in chat.provider.gates.values():
            gate.set()
        await chat.advance(30)

        requests = [
            request for request in chat.provider.requests if '对方叫 "小周"' in _context(request)
        ]
        assert len(requests) == 2
        assert all(topic in _context(requests[1]) for topic in topics)
        assert await _receive(chat) == [_PROMISE, *messages]
        assert await chat.select(_STATE) == [("fulfilled", 1, 0, 0)] * len(topics)
        assert await chat.select(
            "SELECT skip_reason FROM public.thoughts WHERE trigger_kind = 'promise'"
        ) == [("stale",)] * len(topics)


@pytest.mark.parametrize("reply_in_flight", [True, False], ids=["reply-first", "proactive-first"])
async def test_normal_reply_and_proactive_thought_deliver_one_question(
    sandbox_database, reply_in_flight
):
    reply = _response("我也喜欢那本书")
    outcomes = (FakeStep(reply, delay_seconds=8), _ask()) if reply_in_flight else (_ask(), reply)
    async with _scenario(sandbox_database, _promise(), *outcomes) as chat:
        await _register(chat)
        offset = timedelta(seconds=-4 if reply_in_flight else 2)
        await chat.clock.advance_to(_THURSDAY + offset)
        chat.inbound("我很喜欢这本书", 2)
        await chat.advance(2)
        if reply_in_flight:
            assert len(chat.provider.requests) == 2

        await chat.clock.advance_to(_THURSDAY + timedelta(minutes=1))
        received = await _receive(chat)
        assert received.count(_QUESTION) == 1
        assert received.count("我也喜欢那本书") == 1
        assert len(chat.provider.requests) == 3
        ordinary_context = next(
            _context(request)
            for request in chat.provider.requests
            if "我很喜欢这本书" in _context(request)
            and "对方现在没有发新消息" not in _context(request)
        )
        assert '[A1] 答应 "问面试结果"' in ordinary_context
        assert not any(line.startswith("[P") for line in ordinary_context.splitlines())


@pytest.mark.parametrize("reply_asks", [True, False])
@pytest.mark.parametrize("active_fails", [True, False])
async def test_inbound_interrupts_the_proactive_thought_before_model_outcome(
    sandbox_database, reply_asks, active_fails
):
    ordinary = _ask() if reply_asks else _response("我也喜欢那本书", asks={"P1": None})
    active = FakeStep(RequestRejected() if active_fails else _ask(), delay_seconds=6)
    outcomes = (_promise(), active, ordinary, *(() if reply_asks else (_ask(),)))
    async with _scenario(sandbox_database, *outcomes) as chat:
        await _register(chat)
        await chat.clock.advance_to(_THURSDAY)
        assert len(chat.provider.requests) == 2
        chat.inbound("我很喜欢这本书", 2)
        await chat.advance(45)
        assert "问面试结果" in _context(chat.provider.requests[2])
        assert await chat.select(_STATE) == [("fulfilled" if reply_asks else "pending", 2, 0, 1)]
        [(next_due,)] = await chat.select(_NEXT_DUE)
        assert next_due == _THURSDAY + timedelta(minutes=10, seconds=6)
        assert (await _receive(chat)).count(_QUESTION) == int(reply_asks)

        await chat.clock.advance_to(next_due + timedelta(minutes=1))
        assert await chat.select(_STATE) == [("fulfilled", 2, 0, 1)]
        assert await chat.select(_NEXT_DUE) == []
        assert (await _receive(chat)).count(_QUESTION) == 1
        assert len(chat.provider.requests) == (3 if reply_asks else 4)


async def test_six_interruptions_have_three_grace_rounds_then_exhaust_the_promise(sandbox_database):
    outcomes: list[Response | FakeStep] = [_promise()]
    for index in range(6):
        outcomes.extend(
            [
                FakeStep(_ask(), delay_seconds=6),
                _response("我看到啦", asks={"P1": None} if index < 5 else None),
            ]
        )
    async with _scenario(sandbox_database, *outcomes) as chat:
        await _register(chat)
        for interrupt in range(1, 7):
            [(due,)] = await chat.select(_NEXT_DUE)
            await chat.clock.advance_to(due)
            chat.inbound(f"另外有件事 {interrupt}", interrupt + 1)
            await chat.advance(20)

            spent = max(0, interrupt - 3)
            assert await chat.select(_STATE) == [
                (
                    "pending" if spent < 3 else "exhausted",
                    min(interrupt + 1, 6),
                    spent,
                    min(interrupt, 3),
                )
            ]
            delay = timedelta(minutes=10 if interrupt <= 3 else 30, seconds=6)
            assert await chat.select(_NEXT_DUE) == ([(due + delay,)] if spent < 3 else [])
        assert _QUESTION not in await _receive(chat)
        assert len(chat.provider.requests) == 13


async def _assert_world_settled(chat: Scenario, through: datetime) -> None:
    assert await chat.select(_WORLD_WORK_THROUGH, (through,)) == [(0, 0)]


@pytest.mark.parametrize(
    "pause_at",
    ["calling", "failed-call", "committed-result", "planned-batch", "external-mode"],
)
async def test_pause_restarts_the_promise_round_without_spending_a_chance(
    sandbox_database, pause_at
):
    chat: Scenario | None = None
    paused = False

    def hook(point: str) -> None:
        nonlocal paused
        if (
            pause_at == "committed-result"
            and point == "before_thought_wake"
            and not paused
            and chat is not None
            and chat.clock.now() >= _THURSDAY
        ):
            paused = True
            chat.runtime.submit(ModeChange("paused"))

    result_delay = 1
    if pause_at in {"calling", "failed-call"}:
        active = FakeStep(
            RequestRejected() if pause_at == "failed-call" else _ask(), delay_seconds=6
        )
    elif pause_at == "committed-result":
        # 20:00 also ends a world block. Hold the chat result while Life drains world wakes.
        active = FakeStep(_ask(), delay_seconds=result_delay)
    else:
        active = _ask()
    async with _scenario(sandbox_database, _promise(), active, _ask(), hook=hook) as running:
        chat = running
        await _register(chat)
        before_due = _THURSDAY - timedelta(seconds=1)
        await chat.clock.advance_to(before_due)
        await _assert_world_settled(chat, before_due)
        await chat.clock.advance_to(_THURSDAY)
        if pause_at == "committed-result":
            assert not paused
            assert await chat.select(
                "SELECT status FROM public.thoughts WHERE trigger_kind = 'promise'"
            ) == [("running",)]
            await _assert_world_settled(chat, _THURSDAY + timedelta(seconds=result_delay))
        elif pause_at == "external-mode":
            await switch_mode(chat.config, "paused")
        else:
            chat.runtime.submit(ModeChange("paused"))
        await chat.advance(15)
        if pause_at == "committed-result":
            assert paused
        assert await chat.select("SELECT mode FROM public.character_state") == [("paused",)]
        assert await _receive(chat) == [_PROMISE]
        if pause_at in {"planned-batch", "external-mode"}:
            assert await chat.select(
                "SELECT status, send_started_world_time FROM public.outbox"
                " WHERE fulfills_promise_id IS NOT NULL"
            ) == [("cancelled", None)]
        else:
            assert (
                await chat.select(
                    "SELECT status FROM public.outbox WHERE fulfills_promise_id IS NOT NULL"
                )
                == []
            )

        if pause_at == "external-mode":
            await switch_mode(chat.config, "normal")
        else:
            chat.runtime.submit(ModeChange("normal"))
        await chat.advance(
            chat.config.runtime.sim_idle_seconds + 30 if pause_at == "external-mode" else 30
        )
        assert await chat.select(_STATE) == [("fulfilled", 2, 0, 0)]
        assert await _receive(chat) == [_PROMISE, _GREETING, _QUESTION]
        assert len(chat.provider.requests) == 3


@pytest.mark.parametrize("later", [True, False], ids=["later", "declined"])
async def test_three_unasked_proactive_rounds_exhaust_and_send_no_messages(sandbox_database, later):
    decline = _response(_QUESTION, asks={"P1": None}, later=later)
    async with _scenario(sandbox_database, _promise(), decline, decline, decline) as chat:
        await _register(chat)
        for _ in range(3):
            [(due,)] = await chat.select(_NEXT_DUE)
            await chat.clock.advance_to(due + timedelta(minutes=1))
        await chat.advance(3600)
        assert await chat.select(_STATE) == [("exhausted", 3, 3, 0)]
        assert await chat.select(
            "SELECT count(*) FROM public.domain_events WHERE event_type = %s",
            (EventType.PROMISE_EXHAUSTED,),
        ) == [(1,)]
        assert await chat.select(_NEXT_DUE) == []
        assert await _receive(chat) == [_PROMISE]
        assert len(chat.provider.requests) == 4


async def test_a_blocked_conversation_does_not_block_another_promise(sandbox_database):
    async with _scenario(
        sandbox_database,
        provider_factory=lambda clock: _GatedProvider(clock, (_promise(), _ask()), ("甲",)),
    ) as chat:
        await _register(chat)
        await chat.clock.advance_to(_THURSDAY - timedelta(seconds=2))
        chat.inbound("等下答我", 1, "甲")
        await chat.advance(2)
        assert len(chat.provider.requests) == 3

        await chat.advance(15)
        assert await _receive(chat, "甲") == []
        assert await _receive(chat) == [_PROMISE, _GREETING, _QUESTION]
        assert await chat.select(_STATE) == [("fulfilled", 1, 0, 0)]

        assert isinstance(chat.provider, _GatedProvider)
        chat.provider.gates["甲"].set()
        await chat.advance(15)
        assert await _receive(chat, "甲") == ["收到"]
