from collections import deque
from collections.abc import Callable, Iterable
from datetime import timedelta
from json import dumps, loads
from pathlib import Path
from re import escape, search
from uuid import UUID

import pytest
from conftest import DatabaseFactory
from test_promises import (
    _MONDAY,
    _NEXT_DUE,
    _PROMISE,
    _THURSDAY,
    _context,
    _promise,
    _receive,
    _register,
    _response,
    _scenario,
)
from test_promises_crash import _COMMIT_CRASH, _rows
from test_terminal_chat import (
    _CHAT_ARGS,
    _FAKE_CLI,
    _RECOVERY_CLI,
    _STOP_HOOK,
    _chat_at_crash_hook,
    _invoke_cli,
    _monday_sandbox,
    _simulated_deliveries,
)

from human.channels.base import Receipt
from human.channels.cli_sim import SendStep
from human.config import Config
from human.core.clock import Clock, SimClock
from human.llm.provider import FakeProvider, Request, Response
from human.memory.models import CommitmentChangeDraft, CommitmentDraft, DigestOutput
from human.mind.chat import (
    CareDraft,
    ChatOutput,
    CommitmentUpdate,
    DuePromiseDecision,
    MessageDraft,
    PromiseDraft,
)
from human.promises.store import apply_digest_commitments
from human.runtime.life import start_runtime
from human.store.chat import Inbound, add_group_member, create_group

pytestmark = pytest.mark.asyncio
_TOPIC = "周四下午复诊"
_QUESTION = "今天复诊怎么样"
_RESULT = "没事，医生说结果很好"
_RESCHEDULE = "面试不用周四问了，改到周五晚上吧"
_CANCEL = "面试已经取消了，不用问了"
_STATE = """
    SELECT kind, status, run_seq, asking_run_seq, chances_used
    FROM public.promises ORDER BY due_world_time, topic
"""

type ChatScript = Response | Callable[[Request], Response]
type DigestScript = Callable[[Request], DigestOutput]


class _PromisesProvider(FakeProvider):
    def __init__(
        self,
        clock: Clock,
        chat: Iterable[ChatScript],
        digest: DigestScript | None = None,
    ) -> None:
        super().__init__(clock)
        self.chat = deque(chat)
        self.digest = digest

    def has_script(self, route: str | None, purpose: str | None) -> bool:
        return (route, purpose) == ("digest", "digest") and self.digest is not None

    async def complete(self, request: Request) -> Response:
        if (request.route, request.purpose) == ("digest", "digest") and self.digest is not None:
            self.requests.append(request)
            return Response(self.digest(request).model_dump_json(), "stop")
        if (request.route, request.purpose) != ("chat", "chat"):
            return await super().complete(request)
        self.requests.append(request)
        assert self.chat, _context(request)
        outcome = self.chat.popleft()
        return outcome(request) if callable(outcome) else outcome


def _source(request: Request, text: str) -> UUID:
    match = search(rf'(?m)^本轮入站来源 ([0-9a-f-]+) "{escape(text)}"$', _context(request))
    assert match is not None, _context(request)
    return UUID(match[1])


def _without_reply(
    *, cares: list[CareDraft] | None = None, updates: list[CommitmentUpdate] | None = None
) -> Response:
    return Response(
        ChatOutput(
            reply="seen_no_reply",
            inner_thought="先记下这一件事",
            cares=cares or [],
            commitment_updates=updates or [],
        ).model_dump_json(),
        "stop",
    )


def _register_care(request: Request) -> Response:
    return _without_reply(
        cares=[
            CareDraft(
                source_message_id=_source(request, _TOPIC), topic="复诊", when_text="周四晚上"
            )
        ]
    )


def _changed(request: Request, text: str, action: str, *, when_text: str | None = None) -> Response:
    assert "[A1]" in _context(request)
    update = CommitmentUpdate.model_validate(
        dict(
            handle="A1",
            source_message_id=_source(request, text),
            action=action,
            when_text=when_text,
        )
    )
    return _without_reply(updates=[update])


def _due_reply(request: Request, *, asked: bool) -> Response:
    context = _context(request)
    assert '[A1] 关心 "复诊"' in context
    assert '[P1] 你之前关心过："复诊"' in context
    return Response(
        ChatOutput(
            reply="now" if asked else "seen_no_reply",
            inner_thought="记着对方的事",
            messages=[MessageDraft(key="m1", text=_QUESTION)] if asked else [],
            due_promises=[
                DuePromiseDecision(handle="P1", asked=asked, message_key="m1" if asked else None)
            ],
        ).model_dump_json(),
        "stop",
    )


@pytest.mark.parametrize(
    ("tier", "asked", "final_status"),
    [
        ("stranger", False, "skipped"),
        ("acquaintance", True, "fulfilled"),
        ("friend", False, "skipped"),
    ],
)
async def test_due_care_uses_relationship_gate_and_decline_does_not_spend_a_chance(
    sandbox_database: Config, tier: str, asked: bool, final_status: str
) -> None:
    def provider(clock: Clock) -> FakeProvider:
        outcomes: list[ChatScript] = [_register_care]
        if tier != "stranger":
            outcomes.append(lambda request: _due_reply(request, asked=asked))
        return _PromisesProvider(clock, outcomes)

    async with _scenario(sandbox_database, provider_factory=provider) as chat:
        chat.inbound(_TOPIC, 1)
        await chat.advance(15)
        assert await chat.select(_STATE) == [("care", "pending", 1, None, 0)]
        assert await chat.select(
            "SELECT relationship_tier FROM public.people WHERE origin = 'chat'"
        ) == [("stranger",)]
        await chat.select(
            "UPDATE public.people SET relationship_tier = %s WHERE origin = 'chat' RETURNING person_id",
            (tier,),
        )
        await chat.clock.advance_to(_THURSDAY + timedelta(minutes=1))
        expected_run = 1 if asked else None
        assert await chat.select(_STATE) == [("care", final_status, 1, expected_run, 0)]
        assert await chat.select(_NEXT_DUE) == []
        assert await _receive(chat) == ([_QUESTION] if asked else [])
        chats = [req for req in chat.provider.requests if req.route == "chat"]
        assert len(chats) == (1 if tier == "stranger" else 2)
        assert await chat.select(
            """
            SELECT o.status, o.fulfills_promise_run_seq, m.content
            FROM public.outbox o JOIN public.messages m USING (character_id, outbox_id)
            """
        ) == ([("sent", 1, _QUESTION)] if asked else [])


async def test_afternoon_result_satisfies_the_future_care_before_the_alarm(
    sandbox_database: Config,
) -> None:
    async with _scenario(
        sandbox_database,
        provider_factory=lambda clock: _PromisesProvider(
            clock, [_register_care, lambda request: _changed(request, _RESULT, "satisfied")]
        ),
    ) as chat:
        chat.inbound(_TOPIC, 1)
        await chat.advance(15)
        await chat.select(
            "UPDATE public.people SET relationship_tier = 'friend' WHERE origin = 'chat' RETURNING person_id"
        )
        await chat.clock.advance_to(_THURSDAY - timedelta(hours=4))
        chat.inbound(_RESULT, 2)
        await chat.advance(60)
        assert await chat.select(_STATE) == [("care", "satisfied", 1, None, 0)]
        await chat.clock.advance_to(_THURSDAY + timedelta(minutes=1))
        assert await chat.select(_NEXT_DUE) == []
        assert await _receive(chat) == []
        assert len([req for req in chat.provider.requests if req.route == "chat"]) == 2


@pytest.mark.parametrize("asked_on_old_round", [False, True])
async def test_source_bound_reschedule_takes_priority_over_the_old_due_handle(
    sandbox_database: Config, asked_on_old_round: bool
) -> None:
    source_text = "复诊改到周五了，周五晚上问吧"
    confirmation = "行，周五再问你"

    def reply(request: Request) -> Response:
        context = _context(request)
        assert '[A1] 关心 "复诊"' in context
        assert '[P1] 你之前关心过："复诊"' in context
        messages = [MessageDraft(key="new_time", text=confirmation)]
        if asked_on_old_round:
            messages.insert(0, MessageDraft(key="old_question", text=_QUESTION))
        return Response(
            ChatOutput(
                reply="now",
                inner_thought="对方说明了新日期",
                messages=messages,
                due_promises=[
                    DuePromiseDecision(
                        handle="P1",
                        asked=asked_on_old_round,
                        message_key="old_question" if asked_on_old_round else None,
                    ),
                ],
                commitment_updates=[
                    CommitmentUpdate(
                        handle="A1",
                        source_message_id=_source(request, source_text),
                        action="reschedule",
                        when_text="周五晚上",
                    )
                ],
            ).model_dump_json(),
            "stop",
        )

    # A definite send failure leaves a pending care in its proactive cooldown.
    async with _scenario(
        sandbox_database,
        send_steps=(SendStep(outcome="failed"),),
        provider_factory=lambda clock: _PromisesProvider(
            clock,
            [
                _register_care,
                lambda request: _due_reply(request, asked=True),
                reply,
                lambda request: _due_reply(request, asked=True),
            ],
        ),
    ) as chat:
        chat.inbound(_TOPIC, 1)
        await chat.advance(15)
        await chat.select(
            "UPDATE public.people SET relationship_tier = 'friend' "
            "WHERE origin = 'chat' RETURNING person_id"
        )
        await chat.clock.advance_to(_THURSDAY + timedelta(minutes=1))
        assert await chat.select(_STATE) == [("care", "pending", 2, None, 1)]
        chat.inbound(source_text, 2)
        await chat.advance(15)

        rescheduled_due = _THURSDAY + timedelta(days=1)
        assert await chat.select(_STATE) == [("care", "pending", 3, None, 1)]
        assert await chat.select(_NEXT_DUE) == [(rescheduled_due,)]
        assert await _receive(chat) == [confirmation]
        assert await chat.select(
            "SELECT status, fulfills_promise_run_seq, content FROM public.outbox ORDER BY planned_world_time"
        ) == [("failed", 1, _QUESTION), ("sent", None, confirmation)]

        await chat.clock.advance_to(rescheduled_due + timedelta(minutes=1))
        assert await chat.select(_STATE) == [("care", "fulfilled", 3, 3, 1)]
        assert await _receive(chat) == [confirmation, _QUESTION]


_UPDATE_EVIDENCE = """
    SELECT m.content, e.action, e.previous_run_seq, e.result_run_seq
    FROM public.promise_update_evidences e JOIN public.messages m
        ON m.character_id = e.character_id AND m.message_id = e.source_message_id
    ORDER BY m.ingest_seq
"""


@pytest.mark.parametrize("digest_action", ["reschedule", "cancel"])
async def test_live_reschedule_evidence_is_idempotent_in_a_later_digest(
    sandbox_database: Config,
    digest_action: str,
) -> None:
    digest_replays: list[UUID] = []

    def digest(request: Request) -> DigestOutput:
        payload = loads(_context(request))
        entries = [item for item in payload["messages"] if item["text"] == _RESCHEDULE]
        if not entries:
            return DigestOutput()
        assert payload["active_commitments"]["A1"]["run_seq"] == 2
        assert len(entries) == 1
        source = UUID(entries[0]["message_id"])
        digest_replays.append(source)
        return DigestOutput(
            commitment_updates=(
                CommitmentChangeDraft.model_validate(
                    {
                        "handle": "A1",
                        "source_message_id": source,
                        "action": digest_action,
                        "when_text": "周五晚上" if digest_action == "reschedule" else None,
                    }
                ),
            )
        )

    async with _scenario(
        sandbox_database,
        provider_factory=lambda clock: _PromisesProvider(
            clock,
            [
                _promise(),
                lambda request: _changed(request, _RESCHEDULE, "reschedule", when_text="周五晚上"),
            ],
            digest,
        ),
    ) as chat:
        await _register(chat)
        chat.inbound(_RESCHEDULE, 2)
        await chat.advance(15)
        assert await chat.select(_STATE) == [("promise", "pending", 2, None, 0)]
        assert await chat.select(_UPDATE_EVIDENCE) == [(_RESCHEDULE, "reschedule", 1, 2)]
        await chat.advance(615)
        assert len(digest_replays) == 1
        assert await chat.select("SELECT status FROM public.memory_jobs WHERE kind = 'digest'") == [
            ("applied",)
        ]
        assert await chat.select(_STATE) == [("promise", "pending", 2, None, 0)]
        assert await chat.select(_NEXT_DUE) == [(_THURSDAY + timedelta(days=1),)]
        assert await chat.select(_UPDATE_EVIDENCE) == [(_RESCHEDULE, "reschedule", 1, 2)]


async def test_frozen_digest_applies_a_later_source_after_live_advance(
    sandbox_database: Config,
) -> None:
    later = "刚确认，还是周六晚上再问我吧"

    def digest(request: Request) -> DigestOutput:
        payload = loads(_context(request))
        assert payload["active_commitments"]["A1"]["run_seq"] == 1
        assert len(payload["messages"]) == 30
        message = next(row for row in payload["messages"] if row["text"] == later)
        return DigestOutput(
            commitment_updates=(
                CommitmentChangeDraft(
                    handle="A1",
                    source_message_id=message["message_id"],
                    action="reschedule",
                    when_text="周六晚上",
                ),
            )
        )

    class DelayedDigest(_PromisesProvider):
        async def complete(self, request: Request) -> Response:
            response = await super().complete(request)
            if request.route == "digest":
                await self._clock.sleep_until(self._clock.now() + timedelta(seconds=30))
            return response

    async with _scenario(
        sandbox_database,
        provider_factory=lambda clock: DelayedDigest(
            clock,
            [
                _promise(),
                lambda request: _changed(request, _RESCHEDULE, "reschedule", when_text="周五晚上"),
            ],
            digest,
        ),
    ) as chat:
        await _register(chat)
        # Reach the batch size limit with both change sources in the same inbound burst.
        for seq in range(2, 28):
            chat.inbound(f"补充近况 {seq}", seq)
        chat.inbound(_RESCHEDULE, 28)
        chat.inbound(later, 29)
        await chat.advance(15)
        assert await chat.select("SELECT status FROM public.memory_jobs WHERE kind = 'digest'") == [
            ("running",)
        ]
        assert await chat.select(_UPDATE_EVIDENCE) == [(_RESCHEDULE, "reschedule", 1, 2)]
        assert await chat.select(_NEXT_DUE) == [(_THURSDAY + timedelta(days=1),)]

        await chat.advance(30)
        assert await chat.select("SELECT status FROM public.memory_jobs WHERE kind = 'digest'") == [
            ("applied",)
        ]
        assert await chat.select(_UPDATE_EVIDENCE) == [
            (_RESCHEDULE, "reschedule", 1, 2),
            (later, "reschedule", 2, 3),
        ]
        assert await chat.select(_NEXT_DUE) == [(_THURSDAY + timedelta(days=2),)]


@pytest.mark.parametrize("cancel_in_digest", [False, True], ids=["retry", "frozen-cancel"])
async def test_changing_one_planned_question_preserves_the_other_promises_last_chance(
    sandbox_database: Config, cancel_in_digest: bool
) -> None:
    first_topic, second_topic = "问面试结果", "问考试成绩"
    greeting = "晚上好"
    first_question = "你今天下午那场面试感觉发挥得怎么样"
    second_question = "对了你今天的考试成绩出了吗"
    cancel = "不用再问我考试成绩了"
    retry_at = _THURSDAY + timedelta(minutes=30)

    async def after_greeting(_: Receipt) -> None:
        chat.inbound(_RESCHEDULE, 3)
        if cancel_in_digest:
            chat.inbound(cancel, 4)
            # Freeze the batch at the count limit while both questions are still planned.
            for seq in range(5, 31):
                chat.inbound(f"补充近况 {seq}", seq)

    def ask_both(request: Request) -> Response:
        context = _context(request)
        assert f'[P1] 你之前答应过："{first_topic}"' in context
        assert f'[P2] 你之前答应过："{second_topic}"' in context
        return _response(greeting, first_question, second_question, asks={"P1": 1, "P2": 2})

    class SiblingQuestionsProvider(_PromisesProvider):
        def __init__(self, clock: Clock) -> None:
            self.frozen = clock.event()
            super().__init__(
                clock,
                [
                    _promise(first_topic, second_topic),
                    ask_both,
                    lambda request: _changed(
                        request, _RESCHEDULE, "reschedule", when_text="周五晚上"
                    ),
                    _response(second_question, asks={"P1": 0}),
                ],
                self.cancel_from_digest if cancel_in_digest else None,
            )

        def cancel_from_digest(self, request: Request) -> DigestOutput:
            payload = loads(_context(request))
            source = next((row for row in payload["messages"] if row["text"] == cancel), None)
            if source is None:
                return DigestOutput()
            target = payload["active_commitments"]["A2"]
            assert (target["topic"], target["status"], target["run_seq"]) == (
                second_topic,
                "asking",
                1,
            )
            self.frozen.set()
            return DigestOutput(
                commitment_updates=(
                    CommitmentChangeDraft(
                        handle="A2", source_message_id=source["message_id"], action="cancel"
                    ),
                )
            )

        async def complete(self, request: Request) -> Response:
            response = await super().complete(request)
            if cancel_in_digest and cancel in _context(request):
                if request.route == "digest":
                    await self._clock.sleep_until(self._clock.now() + timedelta(seconds=60))
                else:
                    await self.frozen.wait()
            return response

    async with _scenario(
        sandbox_database,
        send_steps=(SendStep(), SendStep(after_delivery=after_greeting)),
        provider_factory=SiblingQuestionsProvider,
    ) as chat:
        await _register(chat)
        last_chance = chat.config.runtime.promise_max_chances - 1
        await chat.select(
            """
            UPDATE public.promises
            SET due_world_time = CASE WHEN topic = %s THEN %s ELSE due_world_time END,
                chances_used = CASE WHEN topic = %s THEN %s ELSE chances_used END
            RETURNING promise_id
            """,
            (first_topic, _THURSDAY - timedelta(minutes=1), second_topic, last_chance),
        )
        await chat.select(
            "UPDATE public.mailbox SET due_world_time = %s "
            "WHERE kind = 'promise_due' AND status = 'pending' RETURNING mailbox_id",
            (retry_at,),
        )
        await chat.clock.advance_to(_THURSDAY)
        chat.inbound("在吗", 2)
        await chat.advance(30)
        assert await _receive(chat) == [_PROMISE, greeting]
        assert await chat.select(
            "SELECT content, status, fulfills_promise_run_seq FROM public.outbox "
            "WHERE fulfills_promise_id IS NOT NULL "
            "ORDER BY seq_in_batch"
        ) == [(first_question, "cancelled", 1), (second_question, "cancelled", 1)]
        assert await chat.select(
            "SELECT topic, status, run_seq, chances_used, due_world_time "
            "FROM public.promises ORDER BY due_world_time"
        ) == [
            (second_topic, "pending", 2, last_chance, _THURSDAY),
            (first_topic, "pending", 2, 0, _THURSDAY + timedelta(days=1)),
        ]
        assert await chat.select(_NEXT_DUE + " ORDER BY due_world_time") == [
            (retry_at,),
            (_THURSDAY + timedelta(days=1),),
        ]

        if cancel_in_digest:
            assert await chat.select(
                "SELECT status FROM public.memory_jobs WHERE kind = 'digest' AND status = 'running'"
            ) == [("running",)]
            await chat.advance(60)
            assert await chat.select(
                "SELECT status, run_seq, chances_used FROM public.promises WHERE topic = %s",
                (second_topic,),
            ) == [("cancelled", 2, last_chance)]
            assert await chat.select(_UPDATE_EVIDENCE) == [
                (_RESCHEDULE, "reschedule", 1, 2),
                (cancel, "cancel", 2, 2),
            ]
            assert await chat.select(_NEXT_DUE) == [(_THURSDAY + timedelta(days=1),)]
            await chat.clock.advance_to(retry_at + timedelta(seconds=30))
            assert await _receive(chat) == [_PROMISE, greeting]
            return

        await chat.clock.advance_to(retry_at + timedelta(seconds=30))
        assert await _receive(chat) == [_PROMISE, greeting, second_question]
        assert await chat.select(
            "SELECT status, asking_run_seq, chances_used FROM public.promises WHERE topic = %s",
            (second_topic,),
        ) == [("fulfilled", 2, last_chance)]


@pytest.mark.parametrize("spoken", [False, True])
async def test_moved_appointment_retains_original_source_and_frees_original_date(
    sandbox_database: Config,
    spoken: bool,
) -> None:
    original = "周四晚上要去医院复诊"
    move = "那次医院复诊改到周六了"
    additional = "周四又另外约了一次医院复诊"
    topic = "医院复诊"
    appointments = "SELECT promise_id, kind, due_world_time, dedupe_key FROM public.promises"

    def care_for(text: str) -> Callable[[Request], Response]:
        def care(request: Request) -> Response:
            return _without_reply(
                cares=[
                    CareDraft(
                        source_message_id=_source(request, text),
                        topic=topic,
                        when_text="周四晚上",
                    )
                ]
            )

        return care

    def digest(request: Request) -> DigestOutput:
        payload = loads(_context(request))
        assert payload["active_commitments"]["A1"]["run_seq"] == 2
        source = next(row for row in payload["messages"] if row["text"] == original)
        return DigestOutput(
            commitments=(
                CommitmentDraft(
                    source_message_id=source["message_id"],
                    topic="医院复诊结果",
                    when_text="周四晚上",
                    kind="care",
                ),
            )
        )

    async with _scenario(
        sandbox_database,
        provider_factory=lambda clock: _PromisesProvider(
            clock,
            [
                _promise(topic) if spoken else care_for(original),
                lambda request: _changed(request, move, "reschedule", when_text="周六晚上"),
                care_for(additional),
            ],
            digest,
        ),
    ) as chat:
        chat.inbound(original, 1)
        await chat.advance(15)
        [(original_promise, kind, original_due, before_key)] = await chat.select(appointments)
        assert (kind, original_due) == ("promise" if spoken else "care", _THURSDAY)
        chat.inbound(move, 2)
        await chat.advance(615)
        assert await chat.select("SELECT status FROM public.memory_jobs WHERE kind = 'digest'") == [
            ("applied",)
        ]
        [(moved_promise, moved_kind, moved_due, moved_key)] = await chat.select(appointments)
        saturday = _THURSDAY + timedelta(days=2)
        assert (moved_promise, moved_kind, moved_due) == (original_promise, kind, saturday)
        assert moved_key != before_key
        assert await chat.select(_NEXT_DUE) == [(saturday,)]
        assert await chat.select(
            """
            SELECT s.promise_id, s.original_due_world_time
            FROM public.promise_message_sources s JOIN public.messages m
                ON m.character_id = s.character_id AND m.message_id = s.source_message_id
            WHERE m.content = %s
            """,
            (original,),
        ) == [(original_promise, _THURSDAY)]
        assert await chat.select(
            "SELECT original_topic FROM public.promise_message_sources WHERE promise_id = %s "
            "AND original_topic = %s",
            (original_promise, topic),
        ) == [(topic,)] * (2 if spoken else 1)

        chat.inbound(additional, 3)
        await chat.advance(15)
        [(added, added_kind, added_due, added_key), still_moved] = await chat.select(
            appointments + " ORDER BY due_world_time"
        )
        assert added != original_promise
        assert (added_kind, added_due, added_key) == ("care", _THURSDAY, before_key)
        assert still_moved == (original_promise, kind, saturday, moved_key)
        assert await chat.select(_NEXT_DUE + " ORDER BY due_world_time") == [
            (_THURSDAY,),
            (saturday,),
        ]


@pytest.mark.parametrize("same_message", [False, True], ids=["later-message", "same-message"])
async def test_digest_moves_original_appointment_before_registering_later_same_date_source(
    sandbox_database: Config, same_message: bool
) -> None:
    topic = "医院复诊"
    move = "原来周四那次医院复诊改到周六"
    additional = "另外又新约了一次周四医院复诊"
    if same_message:
        move = additional = f"{move}，{additional}"

    def digest(request: Request) -> DigestOutput:
        payload = loads(_context(request))
        assert payload["active_commitments"]["A1"]["run_seq"] == 1
        ids = {row["text"]: UUID(row["message_id"]) for row in payload["messages"]}
        return DigestOutput(
            commitments=(
                CommitmentDraft(
                    source_message_id=ids[additional],
                    topic=topic,
                    when_text="周四晚上",
                    kind="care",
                ),
            ),
            commitment_updates=(
                CommitmentChangeDraft(
                    handle="A1",
                    source_message_id=ids[move],
                    action="reschedule",
                    when_text="周六晚上",
                ),
            ),
        )

    async with _scenario(
        sandbox_database,
        provider_factory=lambda clock: _PromisesProvider(
            clock, [_promise(topic), _without_reply()], digest
        ),
    ) as chat:
        chat.inbound("周四晚上要去医院复诊", 1)
        await chat.advance(15)
        [(original_promise,)] = await chat.select("SELECT promise_id FROM public.promises")
        chat.inbound(move, 2)
        if not same_message:
            chat.inbound(additional, 3)
        await chat.advance(615)
        [(new_promise, kind, due), moved] = await chat.select(
            "SELECT promise_id, kind, due_world_time FROM public.promises ORDER BY due_world_time"
        )
        assert new_promise != original_promise
        assert (kind, due) == ("care", _THURSDAY)
        assert moved == (original_promise, "promise", _THURSDAY + timedelta(days=2))
        assert await chat.select(_UPDATE_EVIDENCE) == [(move, "reschedule", 1, 2)]
        assert await chat.select(_NEXT_DUE + " ORDER BY due_world_time") == [
            (_THURSDAY,),
            (_THURSDAY + timedelta(days=2),),
        ]


async def test_digest_orders_two_reschedules_of_one_frozen_run_by_message_ingestion(
    sandbox_database: Config,
) -> None:
    later = "刚确认，还是周六晚上再问我吧"
    supplied: list[UUID] = []

    def digest(request: Request) -> DigestOutput:
        payload = loads(_context(request))
        source_ids = {item["text"]: UUID(item["message_id"]) for item in payload["messages"]}
        assert payload["active_commitments"]["A1"]["run_seq"] == 1
        supplied.extend((source_ids[later], source_ids[_RESCHEDULE]))
        # Models need not preserve source order in their output.
        return DigestOutput(
            commitment_updates=tuple(
                CommitmentChangeDraft(
                    handle="A1",
                    source_message_id=source_ids[text],
                    action="reschedule",
                    when_text=when,
                )
                for text, when in ((later, "周六晚上"), (_RESCHEDULE, "周五晚上"))
            )
        )

    async with _scenario(
        sandbox_database,
        provider_factory=lambda clock: _PromisesProvider(
            clock, [_promise(), _without_reply()], digest
        ),
    ) as chat:
        await _register(chat)
        chat.inbound(_RESCHEDULE, 2)
        chat.inbound(later, 3)
        await chat.advance(15)
        assert await chat.select(_STATE) == [("promise", "pending", 1, None, 0)]
        await chat.advance(615)
        assert len(supplied) == 2
        assert await chat.select("SELECT status FROM public.memory_jobs WHERE kind = 'digest'") == [
            ("applied",)
        ]
        assert await chat.select(_STATE) == [("promise", "pending", 3, None, 0)]
        assert await chat.select(_NEXT_DUE) == [(_THURSDAY + timedelta(days=2),)]
        assert await chat.select(_UPDATE_EVIDENCE) == [
            (_RESCHEDULE, "reschedule", 1, 2),
            (later, "reschedule", 2, 3),
        ]


@pytest.mark.parametrize("starting_status", ["pending", "asking", "awaiting"])
async def test_reschedule_replaces_every_active_round_and_preserves_old_receipt(
    sandbox_database: Config, starting_status: str
) -> None:
    question = "对了你今天下午去面试感觉发挥得怎么样"
    rescheduled_due = _THURSDAY + timedelta(days=1)
    outputs: list[ChatScript] = [_promise()]
    if starting_status != "pending":
        outputs.append(_response(question, asks={"P1": 0}))
    outputs.extend(
        (
            lambda request: _changed(request, _RESCHEDULE, "reschedule", when_text="周五晚上"),
            _response("改期后的面试还顺利吗", asks={"P1": 0}),
        )
    )
    send_steps = (
        (SendStep(), SendStep(outcome="uncertain")) if starting_status == "awaiting" else ()
    )
    async with _scenario(
        sandbox_database,
        provider_factory=lambda clock: _PromisesProvider(clock, outputs),
        send_steps=send_steps,
    ) as chat:
        await _register(chat)
        if starting_status != "pending":
            await chat.clock.advance_to(
                _THURSDAY + timedelta(seconds=20 if starting_status == "awaiting" else 0)
            )
        assert await chat.select(_STATE) == [
            ("promise", starting_status, 1, None if starting_status == "pending" else 1, 0)
        ]
        chat.inbound(_RESCHEDULE, 2)
        await chat.advance(5)
        assert await chat.select(_STATE) == [("promise", "pending", 2, None, 0)]
        assert await chat.select(_NEXT_DUE) == [(rescheduled_due,)]
        await chat.advance(120)
        expected_old = (
            []
            if starting_status == "pending"
            else [(1, "cancelled" if starting_status == "asking" else "sent")]
        )
        assert (
            await chat.select(
                """
            SELECT fulfills_promise_run_seq, status FROM public.outbox
            WHERE fulfills_promise_id IS NOT NULL
            """
            )
            == expected_old
        )
        assert await chat.select(_STATE) == [("promise", "pending", 2, None, 0)]
        assert await _receive(chat) == (
            [_PROMISE, question] if starting_status == "awaiting" else [_PROMISE]
        )
        await chat.clock.advance_to(rescheduled_due + timedelta(minutes=1))
        assert await chat.select(_STATE) == [("promise", "fulfilled", 2, 2, 0)]
        assert (await _receive(chat)).count("改期后的面试还顺利吗") == 1


def _digest_evidence(request: Request) -> DigestOutput:
    payload = loads(_context(request))
    messages = payload["messages"]
    inbound = next((row for row in messages if row["direction"] == "inbound"), None)
    if inbound is None:
        return DigestOutput()
    if inbound["text"] == "周四面试，周五复诊":
        assert [(row["direction"], row["text"]) for row in messages] == [
            ("inbound", "周四面试，周五复诊"),
            ("outbound", _PROMISE),
        ]
        return DigestOutput(
            commitments=(
                CommitmentDraft(
                    source_message_id=inbound["message_id"],
                    topic="面试",
                    when_text="周四晚上",
                    kind="care",
                ),
                CommitmentDraft(
                    source_message_id=inbound["message_id"],
                    topic="复诊",
                    when_text="周五晚上",
                    kind="care",
                ),
                CommitmentDraft(
                    source_message_id=messages[1]["message_id"],
                    topic="面试",
                    when_text="周四晚上",
                    kind="promise",
                ),
            )
        )
    if inbound["text"] in ("周四 A 公司面试，周五 B 公司面试", "周四 A 公司和 B 公司都要终面"):
        same_day = inbound["text"].endswith("终面")
        topic_suffix = "产品岗位设计师终面" if same_day else "面试"
        return DigestOutput(
            commitments=tuple(
                CommitmentDraft(
                    source_message_id=inbound["message_id"],
                    topic=f"{company} 公司{topic_suffix}",
                    when_text=day,
                    kind="care",
                )
                for company, day in (
                    ("A", "周四晚上"),
                    ("B", "周四晚上" if same_day else "周五晚上"),
                )
            )
        )
    if inbound["text"] == _CANCEL:
        assert payload["active_commitments"]["A1"]["topic"] == "问面试结果"
        return DigestOutput(
            commitment_updates=(
                CommitmentChangeDraft(
                    source_message_id=inbound["message_id"], handle="A1", action="cancel"
                ),
            )
        )
    return DigestOutput()


async def test_one_sentence_registers_two_events_and_digest_merges_only_matching_evidence(
    sandbox_database: Config,
) -> None:
    async with _scenario(
        sandbox_database,
        provider_factory=lambda clock: _PromisesProvider(
            clock, [_promise("面试"), _without_reply(), _without_reply()], _digest_evidence
        ),
    ) as chat:
        chat.inbound("周四面试，周五复诊", 1)
        await chat.advance(15)
        # Startup replays historical sleep alarms, which cannot force a new inbound into Digest.
        assert all(request.route != "digest" for request in chat.provider.requests)
        assert await _receive(chat) == [_PROMISE]
        assert await chat.select(
            "SELECT p.topic, p.kind, e.source_kind FROM public.promises p "
            "JOIN public.promise_evidences e USING (character_id, promise_id)"
        ) == [("面试", "promise", "reservation")]
        await chat.advance(600)
        assert await chat.select(
            "SELECT topic, kind FROM public.promises ORDER BY due_world_time"
        ) == [("面试", "promise"), ("复诊", "care")]
        assert await chat.select(
            """
            SELECT count(DISTINCT p.promise_id), count(DISTINCT e.event_fingerprint)
            FROM public.promise_evidences e JOIN public.promises p USING (character_id,promise_id)
            JOIN public.messages m ON e.source_id = m.message_id
            WHERE m.content = '周四面试，周五复诊'
            """
        ) == [(2, 2)]
        assert await chat.select(
            """
            SELECT e.source_kind, count(*) FROM public.promise_evidences e
            JOIN public.promises p USING (character_id,promise_id) WHERE p.kind = 'promise'
            GROUP BY e.source_kind ORDER BY e.source_kind
            """
        ) == [("message", 2), ("reservation", 1)]
        chat.inbound("周四 A 公司面试，周五 B 公司面试", 1, peer="小林")
        await chat.advance(615)
        assert await chat.select(
            """
            SELECT p.topic, p.kind, p.due_world_time
            FROM public.promises p JOIN public.people e USING (character_id,person_id)
            WHERE e.display_name = '小林' ORDER BY due_world_time
            """
        ) == [
            ("A 公司面试", "care", _THURSDAY),
            ("B 公司面试", "care", _THURSDAY + timedelta(days=1)),
        ]
        assert await _receive(chat) == [_PROMISE]
        assert await _receive(chat, "小林") == []
        chat.inbound("周四 A 公司和 B 公司都要终面", 1, peer="小李")
        await chat.advance(615)
        assert await chat.select(
            """
            SELECT p.topic FROM public.promises p JOIN public.people e USING (character_id,person_id)
            WHERE e.display_name = '小李' ORDER BY p.topic
            """
        ) == [("A 公司产品岗位设计师终面",), ("B 公司产品岗位设计师终面",)]


async def test_digest_cancels_after_seen_no_reply(sandbox_database: Config) -> None:
    async with _scenario(
        sandbox_database,
        provider_factory=lambda clock: _PromisesProvider(
            clock, [_promise(), _without_reply()], _digest_evidence
        ),
    ) as chat:
        await _register(chat)
        await chat.advance(610)
        chat.inbound(_CANCEL, 2)
        await chat.advance(5)
        assert await chat.select(_STATE) == [("promise", "pending", 1, None, 0)]
        await chat.advance(610)
        assert await chat.select(_STATE) == [("promise", "cancelled", 1, None, 0)]
        assert await chat.select(_NEXT_DUE) == []
        assert await _receive(chat) == [_PROMISE]
        assert any(
            req.route == "digest" and _CANCEL in _context(req) for req in chat.provider.requests
        )
        assert chat.clock.now() < _MONDAY + timedelta(hours=1)


async def test_friday_thursday_reference_is_next_week(sandbox_database: Config) -> None:
    friday = _THURSDAY + timedelta(days=1)
    response = ChatOutput(
        reply="now",
        inner_thought="到下个周四问问",
        messages=[MessageDraft(key="m1", text=_PROMISE)],
        promises=[PromiseDraft(topic="问面试结果", when_text="周四", message_key="m1")],
    )
    async with _scenario(sandbox_database, Response(response.model_dump_json(), "stop")) as chat:
        await chat.clock.advance_to(friday)
        await _register(chat)
        assert await chat.select(_NEXT_DUE) == [(_THURSDAY + timedelta(days=7),)]
        assert await _receive(chat) == [_PROMISE]


async def test_private_commitment_never_enters_a_group_request(sandbox_database: Config) -> None:
    group_key = "m4:promise-group"

    def group_reply(request: Request) -> Response:
        prompt = "\n".join(
            message["content"]
            for message in request.messages
            if isinstance(message["content"], str)
        )
        assert "问面试结果" not in prompt and _PROMISE not in prompt
        assert "[A1]" not in prompt
        result = _response("群里知道了", topics=("问群里的比赛结果",))
        assert isinstance(result, Response)
        return result

    async with _scenario(
        sandbox_database,
        provider_factory=lambda clock: _PromisesProvider(clock, [_promise(), group_reply]),
    ) as chat:
        await _register(chat)

        async def create() -> UUID:
            async with chat.runtime.store.transaction(chat.clock, "布置私聊群聊隔离测试") as tx:
                [person] = await (
                    await tx.conn.execute(
                        "SELECT person_id FROM public.people WHERE origin = 'chat'"
                    )
                ).fetchall()
                group_id = await create_group(tx, group_key, "同学群")
                await add_group_member(tx, group_id, person[0], tx.now)
                return UUID(str(person[0]))

        person = await chat._probe(create())
        chat.runtime.submit(
            Inbound(
                "小周",
                "周四有场比赛",
                channel_conversation_key=group_key,
                conversation_kind="group",
                sender_person_id=person,
                channel_seq=1,
            )
        )
        await chat.advance(20)
        assert await chat.select(
            """
            SELECT c.kind, p.topic FROM public.promises p
            JOIN public.conversations c USING (character_id, conversation_id)
            """
        ) == [("private", "问面试结果")]
        assert await _receive(chat, group_key) == ["群里知道了"]
        assert await _receive(chat) == [_PROMISE]


async def test_restart_reconciles_an_old_receipt_before_forgetting_other_pending_care(
    sandbox_database: Config,
) -> None:
    care = "周五还有复诊"

    def register_later_care(request: Request) -> Response:
        return _without_reply(
            cares=[
                CareDraft(
                    source_message_id=_source(request, care), topic="复诊", when_text="周五晚上"
                )
            ]
        )

    provider: _PromisesProvider | None = None
    async with _scenario(
        sandbox_database,
        provider_factory=lambda clock: _PromisesProvider(
            clock, [_promise(), register_later_care, _response("面试咋样", asks={"P1": 0})]
        ),
        send_steps=(SendStep(), SendStep(outcome="uncertain")),
    ) as chat:
        await _register(chat)
        chat.inbound(care, 2)
        await chat.advance(15)
        await chat.select(
            "UPDATE public.people SET relationship_tier = 'friend' WHERE origin = 'chat' RETURNING person_id"
        )
        await chat.clock.advance_to(_THURSDAY + timedelta(seconds=20))
        assert await chat.select(_STATE) == [
            ("promise", "awaiting", 1, 1, 0),
            ("care", "pending", 1, None, 0),
        ]
        assert await _receive(chat) == [_PROMISE, "面试咋样"]
        config = chat.config

    def recovery_provider(clock: Clock) -> FakeProvider:
        nonlocal provider
        provider = _PromisesProvider(clock, [])
        return provider

    restarted = await start_runtime(
        config, start_at=_THURSDAY + timedelta(days=4), provider_factory=recovery_provider
    )
    try:
        assert isinstance(restarted.clock, SimClock)
        await restarted.clock.advance(timedelta(minutes=1))
        assert await _rows(config, _STATE) == [
            ("promise", "fulfilled", 1, 1, 0),
            ("care", "forgotten", 1, None, 0),
        ]
        assert await _rows(config, _NEXT_DUE) == []
        assert await _rows(
            config,
            """
            SELECT o.status, m.content FROM public.outbox o
            JOIN public.messages m USING (character_id, outbox_id)
            WHERE o.fulfills_promise_run_seq = 1
            """,
        ) == [("sent", "面试咋样")]
        assert provider is not None and provider.requests == []
    finally:
        await restarted.stop()


async def test_sigkill_within_ten_minutes_of_registration_keeps_m4_promise(
    database_factory: DatabaseFactory, tmp_path: Path
) -> None:
    sandbox = await _monday_sandbox(database_factory)
    launcher = _STOP_HOOK + "\nTARGET = 'after_promise_registration'\n" + _COMMIT_CRASH
    marker = tmp_path / "m4-promise-commit"
    async with _chat_at_crash_hook(sandbox.path, marker, launcher, "周四我有个面试\n/time +10m\n"):
        assert marker.read_text(encoding="utf-8") == "after_promise_registration"
        [(received, sent, version)] = await _rows(
            sandbox.config,
            """
            SELECT m.received_world_time, o.sent_world_time, d.prompt_version
            FROM public.outbox o
            JOIN public.decision_records d ON d.decision_id = o.decision_id
                AND d.character_id = o.character_id
            JOIN public.messages m ON m.conversation_id = o.conversation_id
                AND m.character_id = o.character_id
            WHERE m.direction = 'inbound'
            """,
        )
        assert timedelta() <= sent - received < timedelta(minutes=10)
        assert version == "m4-chat"
        assert await _rows(sandbox.config, _STATE) == [("promise", "pending", 1, None, 0)]

    await _invoke_cli(sandbox.path, *_CHAT_ARGS, launcher=_RECOVERY_CLI)
    assert await _rows(sandbox.config, _STATE) == [("promise", "pending", 1, None, 0)]
    await _invoke_cli(
        sandbox.path, *_CHAT_ARGS, launcher=_FAKE_CLI, inputs=b"/time 2026-12-03 20:05\n"
    )
    assert await _rows(sandbox.config, _STATE) == [("promise", "fulfilled", 1, 1, 0)]
    assert [row.content for row in await _simulated_deliveries(sandbox.config)] == [
        _PROMISE,
        "在吗",
        "面试咋样",
    ]


async def test_outbound_care_is_registered_only_after_confirmed_delivery(
    sandbox_database: Config,
) -> None:
    outcome = Response(
        dumps(
            {
                "reply": "now",
                "inner_thought": "先给小周打打气",
                "messages": [{"key": "m1", "text": "周四下午复诊顺利呀"}],
                "cares": [{"message_key": "m1", "topic": "复诊", "when_text": "周四晚上"}],
            },
            ensure_ascii=False,
        ),
        "stop",
    )
    async with _scenario(sandbox_database, outcome) as chat:
        chat.inbound("这周要去医院看看", 1)
        await chat.advance(1)
        assert await chat.select("SELECT kind FROM public.promises") == []
        await chat.advance(30)
        assert await _receive(chat) == ["周四下午复诊顺利呀"]
        assert await chat.select(
            """
            SELECT p.kind, p.status, r.kind, r.status FROM public.promises p
            JOIN public.promise_evidences e USING (character_id, promise_id)
            JOIN public.reservations r ON r.reservation_id = e.source_reservation_id
            """
        ) == [("care", "pending", "care", "committed")]


@pytest.mark.parametrize("same_day", [False, True], ids=["different-day", "same-day"])
async def test_moved_outbound_care_deduplicates_original_inbound_digest(
    sandbox_database: Config, same_day: bool
) -> None:
    original_when = "周四上午" if same_day else "周四晚上"
    updated_when = "周四晚上" if same_day else "周六晚上"
    original_due = _THURSDAY.replace(hour=10) if same_day else _THURSDAY
    updated_due = _THURSDAY if same_day else _THURSDAY + timedelta(days=2)
    original = f"{original_when}要去医院复诊"
    moved = f"原来{original_when}的复诊改到{updated_when}了"
    spoken = "周四复诊顺利呀"
    reply = Response(
        ChatOutput(
            reply="now",
            inner_thought="之后再问问复诊的情况",
            messages=[MessageDraft(key="m1", text=spoken)],
            cares=[CareDraft(message_key="m1", topic="复诊", when_text=original_when)],
        ).model_dump_json(),
        "stop",
    )

    def digest(request: Request) -> DigestOutput:
        payload = loads(_context(request))
        assert payload["active_commitments"]["A1"]["run_seq"] == 2
        source = next(row for row in payload["messages"] if row["text"] == original)
        return DigestOutput(
            commitments=(
                CommitmentDraft(
                    source_message_id=source["message_id"],
                    topic="复诊结果",
                    when_text=original_when,
                    kind="care",
                ),
            )
        )

    async with _scenario(
        sandbox_database,
        provider_factory=lambda clock: _PromisesProvider(
            clock,
            [reply, lambda request: _changed(request, moved, "reschedule", when_text=updated_when)],
            digest,
        ),
    ) as chat:
        chat.inbound(original, 1)
        await chat.advance(30)
        assert await _receive(chat) == [spoken]
        [(care_id,)] = await chat.select("SELECT promise_id FROM public.promises WHERE kind='care'")
        assert await chat.select(
            """
            SELECT m.direction, m.content, s.original_topic, s.original_due_world_time
            FROM public.promise_message_sources s JOIN public.messages m
                ON m.character_id=s.character_id AND m.message_id=s.source_message_id
            WHERE s.promise_id=%s ORDER BY m.ingest_seq
            """,
            (care_id,),
        ) == [
            ("inbound", original, "复诊", original_due),
            ("outbound", spoken, "复诊", original_due),
        ]

        chat.inbound(moved, 2)
        await chat.advance(615)
        assert await chat.select("SELECT status FROM public.memory_jobs WHERE kind='digest'") == [
            ("applied",)
        ]
        assert await chat.select(
            "SELECT promise_id,kind,run_seq,due_world_time FROM public.promises"
        ) == [(care_id, "care", 2, updated_due)]
        assert await chat.select(_NEXT_DUE) == [(updated_due,)]
        assert await chat.select(
            """
            SELECT e.promise_id FROM public.promise_evidences e JOIN public.messages m
                ON m.character_id=e.character_id AND m.message_id=e.source_message_id
            WHERE m.direction='inbound' AND m.content=%s
            """,
            (original,),
        ) == [(care_id,)]


@pytest.mark.parametrize(
    "start_hour", [12, 19], ids=["midday", "rescheduled-to-original-inbound-time"]
)
async def test_relative_care_sources_keep_their_own_original_due_time(
    database_factory: DatabaseFactory,
    start_hour: int,
) -> None:
    started_at = _MONDAY.replace(hour=start_hour) + timedelta(days=2)
    delivered_at = started_at + timedelta(seconds=3)
    evening = started_at.replace(hour=20)
    original, spoken, moved = "今天复诊", "复诊顺利", "复诊改到今天晚上了"
    config = (await database_factory(as_of=started_at)).config
    reply = Response(
        ChatOutput(
            reply="now",
            inner_thought="之后再问问复诊的情况",
            messages=[MessageDraft(key="m1", text=spoken)],
            cares=[CareDraft(message_key="m1", topic="复诊", when_text="今天")],
        ).model_dump_json(),
        "stop",
    )

    def digest(request: Request) -> DigestOutput:
        payload = loads(_context(request))
        original_message = next(row for row in payload["messages"] if row["text"] == original)
        return DigestOutput(
            commitments=(
                CommitmentDraft(
                    source_message_id=original_message["message_id"],
                    topic="复诊结果",
                    when_text="今天",
                    kind="care",
                ),
            )
        )

    async with _scenario(
        config,
        provider_factory=lambda clock: _PromisesProvider(
            clock,
            [reply, lambda request: _changed(request, moved, "reschedule", when_text="今天晚上")],
            digest,
        ),
    ) as chat:
        assert chat.clock.now() == started_at
        # Make the fixed one-second read quiet period and two-second reply typing deterministic.
        assert (
            len(
                await chat.select(
                    """
            UPDATE public.schedule_blocks SET data = jsonb_set(data, '{phone_availability}', '"free"')
            WHERE start_at <= %s AND end_at > %s AND superseded_at IS NULL AND NOT provisional
            RETURNING block_id
            """,
                    (started_at, delivered_at),
                )
            )
            == 1
        )
        chat.inbound(original, 1)
        await chat.advance(10)
        assert await _receive(chat) == [spoken]
        [(care_id,)] = await chat.select("SELECT promise_id FROM public.promises WHERE kind='care'")
        assert await chat.select(
            """
            SELECT m.direction, m.sent_world_time, s.original_due_world_time
            FROM public.promise_message_sources s JOIN public.messages m
                ON m.character_id = s.character_id AND m.message_id = s.source_message_id
            WHERE s.promise_id = %s ORDER BY m.ingest_seq
            """,
            (care_id,),
        ) == [
            ("inbound", started_at, started_at + timedelta(hours=1)),
            ("outbound", delivered_at, delivered_at + timedelta(hours=1)),
        ]
        chat.inbound(moved, 2)
        await chat.advance(615)
        assert await chat.select("SELECT status FROM public.memory_jobs WHERE kind='digest'") == [
            ("applied",)
        ]
        assert await chat.select(
            "SELECT promise_id, kind, run_seq, due_world_time FROM public.promises"
        ) == [
            (care_id, "care", 2, evening),
        ]
        assert await chat.select(_NEXT_DUE) == [(evening,)]
        assert await chat.select(
            "SELECT action, previous_run_seq, result_run_seq FROM public.promise_update_evidences WHERE promise_id = %s",
            (care_id,),
        ) == [("reschedule", 1, 2)]
        assert await chat.select(
            """
            SELECT e.promise_id FROM public.promise_evidences e JOIN public.messages m
                ON m.character_id = e.character_id AND m.message_id = e.source_message_id
            WHERE e.source_kind = 'message' AND m.content = %s
            """,
            (original,),
        ) == [(care_id,)]


@pytest.mark.parametrize("cancelled", [False, True], ids=["active-care", "terminal-care"])
async def test_outbound_care_source_upgrades_to_promise_for_stranger(
    sandbox_database: Config,
    cancelled: bool,
) -> None:
    spoken = "周四我一定问你复诊结果"
    reply = Response(
        ChatOutput(
            reply="now",
            inner_thought="之后再问问复诊的情况",
            messages=[MessageDraft(key="m1", text=spoken)],
            cares=[CareDraft(message_key="m1", topic="复诊", when_text="周四晚上")],
        ).model_dump_json(),
        "stop",
    )

    def digest(request: Request) -> DigestOutput:
        payload = loads(_context(request))
        source = next((row for row in payload["messages"] if row["text"] == spoken), None)
        if source is None:
            return DigestOutput()
        assert source["direction"] == "outbound"
        return DigestOutput(
            commitments=(
                CommitmentDraft(
                    source_message_id=source["message_id"],
                    topic="复诊",
                    when_text="周四晚上",
                    kind="promise",
                ),
            )
        )

    def ask(request: Request) -> Response:
        assert '[P1] 你之前答应过："复诊"' in _context(request)
        return _response(_QUESTION, asks={"P1": 0})

    followup = (lambda request: _changed(request, _CANCEL, "cancel")) if cancelled else ask
    async with _scenario(
        sandbox_database,
        provider_factory=lambda clock: _PromisesProvider(clock, [reply, followup], digest),
    ) as chat:
        chat.inbound(_TOPIC, 1)
        await chat.advance(30)
        assert await _receive(chat) == [spoken]
        [(promise_id,)] = await chat.select(
            "SELECT p.promise_id FROM public.promises p JOIN public.people USING (character_id, person_id) "
            "WHERE p.kind = 'care' AND p.status = 'pending' AND relationship_tier = 'stranger'"
        )
        assert await chat.select(_NEXT_DUE) == [(_THURSDAY,)]
        if cancelled:
            chat.inbound(_CANCEL, 2)
        await chat.advance(615)
        assert await chat.select("SELECT status FROM public.memory_jobs WHERE kind='digest'") == [
            ("applied",)
        ]
        assert await chat.select("SELECT promise_id, kind, status FROM public.promises") == [
            (promise_id, "care", "cancelled") if cancelled else (promise_id, "promise", "pending"),
        ]
        assert await chat.select(_NEXT_DUE) == ([] if cancelled else [(_THURSDAY,)])
        await chat.clock.advance_to(_THURSDAY + timedelta(seconds=30))
        assert await _receive(chat) == ([spoken] if cancelled else [spoken, _QUESTION])


async def test_ambiguous_same_day_commitments_do_not_bind_independent_evidence(
    sandbox_database: Config,
) -> None:
    first = "周四预约了医院复诊"
    second = "周六另外还有一次医院复诊"
    moved = "周四那一次医院复诊也改到周六"
    independent = "周六还有一个新的医院复诊预约"

    def care(request: Request, text: str, when: str) -> Response:
        return _without_reply(
            cares=[
                CareDraft(
                    source_message_id=_source(request, text), topic="医院复诊", when_text=when
                )
            ]
        )

    async with _scenario(
        sandbox_database,
        provider_factory=lambda clock: _PromisesProvider(
            clock,
            [
                lambda request: care(request, first, "周四晚上"),
                lambda request: care(request, second, "周六晚上"),
                lambda request: _changed(request, moved, "reschedule", when_text="周六晚上"),
                lambda request: care(request, independent, "周六晚上"),
            ],
        ),
    ) as chat:
        for seq, content in enumerate((first, second, moved), 1):
            chat.inbound(content, seq)
            await chat.advance(5)
        saturday = _THURSDAY + timedelta(days=2)
        assert await chat.select(_NEXT_DUE) == [(saturday,), (saturday,)]
        evidence = """
            SELECT e.promise_id, m.content FROM public.promise_evidences e JOIN public.messages m
                ON m.character_id=e.character_id AND m.message_id=e.source_message_id
            ORDER BY m.ingest_seq
        """
        [(first_promise, first_body), (second_promise, second_body)] = await chat.select(evidence)
        assert first_promise != second_promise
        assert (first_body, second_body) == (first, second)
        chat.inbound(independent, 4)
        await chat.advance(5)
        assert await chat.select(evidence) == [(first_promise, first), (second_promise, second)]
        assert await chat.select(_NEXT_DUE) == [(saturday,), (saturday,)]
        assert await chat.select(
            """
            SELECT m.content FROM public.domain_events e JOIN public.messages m
                ON m.character_id=e.character_id AND m.message_id::text=e.payload->>'source_id'
            WHERE e.event_type='life.promise_deduplication_ambiguous'
            """
        ) == [(independent,)]


async def test_same_digest_promotes_inbound_care_with_outbound_promise_for_stranger(
    sandbox_database: Config,
) -> None:
    spoken = "周四我一定问你复诊结果"

    def digest(request: Request) -> DigestOutput:
        sources = {
            row["text"]: row
            for row in loads(_context(request))["messages"]
            if row["text"] in (_TOPIC, spoken)
        }
        if not sources:
            return DigestOutput()
        assert sources[_TOPIC]["direction"] == "inbound"
        assert sources[spoken]["direction"] == "outbound"
        return DigestOutput(
            commitments=(
                CommitmentDraft(
                    source_message_id=sources[_TOPIC]["message_id"],
                    topic="复诊",
                    when_text="周四晚上",
                    kind="care",
                ),
                CommitmentDraft(
                    source_message_id=sources[spoken]["message_id"],
                    topic="复诊",
                    when_text="周四晚上",
                    kind="promise",
                ),
            )
        )

    def ask(request: Request) -> Response:
        assert '[P1] 你之前答应过："复诊"' in _context(request)
        return _response(_QUESTION, asks={"P1": 0})

    async with _scenario(
        sandbox_database,
        provider_factory=lambda clock: _PromisesProvider(clock, [_response(spoken), ask], digest),
    ) as chat:
        chat.inbound(_TOPIC, 1)
        await chat.advance(30)
        assert await _receive(chat) == [spoken]
        assert await chat.select("SELECT promise_id FROM public.promises") == []
        await chat.advance(615)
        [(promise_id,)] = await chat.select(
            "SELECT p.promise_id FROM public.promises p JOIN public.people USING (character_id, person_id) "
            "WHERE p.kind = 'promise' AND p.status = 'pending' AND relationship_tier = 'stranger'"
        )
        assert await chat.select("SELECT status FROM public.memory_jobs WHERE kind = 'digest'") == [
            ("applied",)
        ]
        assert await chat.select(
            """
            SELECT e.promise_id, m.direction FROM public.promise_evidences e
            JOIN public.messages m ON m.character_id = e.character_id AND m.message_id = e.source_message_id
            ORDER BY m.ingest_seq
            """
        ) == [(promise_id, "inbound"), (promise_id, "outbound")]
        assert await chat.select(_NEXT_DUE) == [(_THURSDAY,)]
        await chat.clock.advance_to(_THURSDAY + timedelta(seconds=30))
        assert await _receive(chat) == [spoken, _QUESTION]


@pytest.mark.parametrize(
    "first_path",
    ["chat", "digest", "chat-then-digest", "receipt-then-digest", "promise-receipt-then-digest"],
)
async def test_one_source_registers_interview_and_mock_interview_separately(
    sandbox_database: Config,
    first_path: str,
) -> None:
    original = "周四既有技术面试也有一场模拟技术面试"
    topics = ("技术面试", "模拟技术面试")
    promise_receipt = first_path == "promise-receipt-then-digest"
    receipt = first_path == "receipt-then-digest" or promise_receipt
    spoken = "周四晚上我会问你技术面试的结果" if promise_receipt else "技术面试顺利呀"

    def register(request: Request) -> Response:
        if receipt:
            return Response(
                ChatOutput(
                    reply="now",
                    inner_thought="之后再问面试的情况",
                    messages=[MessageDraft(key="m1", text=spoken)],
                    promises=[PromiseDraft(message_key="m1", topic=topics[0], when_text="周四晚上")]
                    if promise_receipt
                    else [],
                    cares=[]
                    if promise_receipt
                    else [CareDraft(message_key="m1", topic=topics[0], when_text="周四晚上")],
                ).model_dump_json(),
                "stop",
            )
        source = _source(request, original)
        chat_topics = topics[:1] if first_path == "chat-then-digest" else topics
        return _without_reply(
            cares=[
                CareDraft(source_message_id=source, topic=topic, when_text="周四晚上")
                for topic in chat_topics
            ]
        )

    def digest(request: Request) -> DigestOutput:
        messages = loads(_context(request))["messages"]
        source = next(row for row in messages if row["text"] == original)
        return DigestOutput(commitments=commitments(source["message_id"]))

    def commitments(source_id: UUID) -> tuple[CommitmentDraft, ...]:
        return tuple(
            CommitmentDraft(
                source_message_id=source_id, topic=topic, when_text="周四晚上", kind="care"
            )
            # The unmatched draft comes before the exact match in the model's output.
            for topic in reversed(topics)
        )

    async with _scenario(
        sandbox_database,
        provider_factory=lambda clock: _PromisesProvider(
            clock, [_without_reply() if first_path == "digest" else register], digest
        ),
    ) as chat:
        chat.inbound(original, 1)
        await chat.advance(615 if first_path == "digest" else 15)
        if first_path == "chat-then-digest" or receipt:
            [(original_id, original_topic)] = await chat.select(
                "SELECT promise_id,topic FROM public.promises"
            )
            assert original_topic == topics[0]
            assert await chat.select(_NEXT_DUE) == [(_THURSDAY,)]
            if receipt:
                assert await _receive(chat) == [spoken]
                assert await chat.select(
                    """
                    SELECT s.promise_id, s.original_topic, s.original_due_world_time
                    FROM public.promise_message_sources s JOIN public.messages m
                        ON m.character_id = s.character_id AND m.message_id = s.source_message_id
                    WHERE m.direction = 'inbound' AND m.content = %s
                    """,
                    (original,),
                ) == [(original_id, topics[0], _THURSDAY)]
                assert await chat.select(
                    "SELECT source_kind FROM public.promise_evidences WHERE promise_id = %s",
                    (original_id,),
                ) == [("reservation",)]
            await chat.advance(615)
            assert await chat.select(
                "SELECT status FROM public.memory_jobs WHERE kind = 'digest'"
            ) == [("applied",)]
            assert await chat.select(
                "SELECT promise_id FROM public.promises WHERE topic = %s",
                (topics[0],),
            ) == [(original_id,)]
        assert set(await chat.select("SELECT topic,kind,status FROM public.promises")) == {
            (topics[0], "promise" if promise_receipt else "care", "pending"),
            (topics[1], "care", "pending"),
        }
        assert await chat.select(_NEXT_DUE) == [(_THURSDAY,), (_THURSDAY,)]
        initial = await chat.select("SELECT promise_id,topic FROM public.promises ORDER BY topic")
        if first_path != "chat":
            [(room_id, source_id)] = await chat.select(
                "SELECT conversation_id,message_id FROM public.messages WHERE content=%s",
                (original,),
            )

            async def replay() -> None:
                async with chat.runtime.store.transaction(chat.clock, "重放同一批约定证据") as tx:
                    await apply_digest_commitments(
                        tx,
                        room_id,
                        commitments(source_id),
                        (),
                        (source_id,),
                        {},
                    )

            task = chat.clock.spawn(replay(), name="m4-replay-appointment-batch")
            await chat.advance()
            task.result()
        else:
            await chat.advance(615)
            assert any(request.purpose == "digest" for request in chat.provider.requests)
        assert (
            await chat.select("SELECT promise_id,topic FROM public.promises ORDER BY topic")
            == initial
        )
        assert await chat.select(_NEXT_DUE) == [(_THURSDAY,), (_THURSDAY,)]
        assert await chat.select(
            """
            SELECT count(DISTINCT e.promise_id),count(DISTINCT e.event_fingerprint)
            FROM public.promise_evidences e JOIN public.messages m
                ON m.character_id=e.character_id AND m.message_id=e.source_message_id
            WHERE m.content=%s
            """,
            (original,),
        ) == [(2, 2)]
