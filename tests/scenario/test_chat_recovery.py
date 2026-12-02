from asyncio import sleep, timeout
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timedelta

import pytest
import pytest_asyncio
from psycopg.rows import TupleRow

from human.channels.base import Conversation
from human.channels.cli_sim import CliSim
from human.config import Config, DurationRange, RuntimeConfig
from human.core.clock import TZ, SimClock, TaskCancelled
from human.core.events import EventType
from human.llm.provider import FakeProvider, FakeStep, Response
from human.mind.chat import ChatOutput, MessageDraft
from human.runtime.life import Life, start_runtime, switch_mode
from human.store.chat import Inbound
from human.store.db import connect

pytestmark = pytest.mark.asyncio


class InjectedCrash(RuntimeError):
    pass


def _crash_at(target: str) -> Callable[[str], None]:
    def hook(point: str) -> None:
        if point == target:
            raise InjectedCrash(point)

    return hook


def _reply() -> Response:
    return Response(
        ChatOutput(
            reply="now",
            inner_thought="看到消息了",
            messages=[MessageDraft(key="m1", text="我刚看到")],
        ).model_dump_json(),
        "stop",
    )


@pytest_asyncio.fixture
async def recovery_config(sandbox_database: Config) -> Config:
    settings = RuntimeConfig(
        free_glance_seconds=DurationRange(minimum=60, maximum=60),
        thinking_seconds=DurationRange(minimum=10, maximum=10),
        typing_jitter_seconds=0,
    )
    config = sandbox_database.model_copy(update={"runtime": settings})
    await switch_mode(config, "normal")
    return config


@asynccontextmanager
async def _runtime(
    config: Config,
    *replies: Response | FakeStep,
    hook: Callable[[str], None] | None = None,
    expected_exit: type[Exception] | None = None,
    start_at: datetime | None = None,
) -> AsyncIterator[Life]:
    life = await start_runtime(
        config,
        provider_factory=lambda clock: FakeProvider(clock, replies),
        hook=hook,
        start_at=start_at,
    )
    try:
        yield life
    finally:
        if expected_exit is not None:
            with pytest.raises(expected_exit) as failure:
                await life.stop()
            if expected_exit is ExceptionGroup:
                assert isinstance(failure.value, ExceptionGroup)
                assert len(failure.value.exceptions) == 1
                (worker_failure,) = failure.value.exceptions
                assert isinstance(worker_failure, InjectedCrash)
                assert str(worker_failure) == "before_thought_wake"
        else:
            await life.stop()


async def _advance(life: Life, seconds: float = 0) -> None:
    assert isinstance(life.clock, SimClock)
    await life.clock.advance(timedelta(seconds=seconds))


async def _rows(config: Config, query: str, params: tuple[object, ...] = ()) -> list[TupleRow]:
    async with connect(config) as conn:
        return await (await conn.execute(query, params)).fetchall()


async def _phone(life: Life) -> list[tuple[str, str | int | None]]:
    assert isinstance(life.channel, CliSim)
    phone = Conversation(life.store.character_id, "cli_sim", "jiang-haiyi", "小周")
    probe = life.clock.spawn(life.channel.history(phone), name="phone-receipts")
    await _advance(life)
    return [
        (item.kind, item.content if item.kind == "message" else item.up_to_seq)
        for item in probe.result()
    ]


async def _assert_db_connections_released(config: Config) -> None:
    async with connect(config) as conn:
        remaining: list[TupleRow] = []
        try:
            async with timeout(2):
                while True:
                    remaining = await (
                        await conn.execute(
                            """
                            SELECT pid, state FROM pg_catalog.pg_stat_activity
                            WHERE datname = current_database() AND pid <> pg_backend_pid()
                            """
                        )
                    ).fetchall()
                    if not remaining:
                        return
                    # Client close can return before PostgreSQL removes the backend.
                    await sleep(0.02)
        except TimeoutError:
            pytest.fail(f"恢复前仍有 PostgreSQL 会话未释放：{remaining}", pytrace=False)


_INBOUND = Inbound(peer_name="小周", content="刚到图书馆", channel_seq=1)
_RECEIVED = [("read", 1), ("message", "我刚看到")]


async def test_restarts_after_ingress_before_any_read(recovery_config: Config) -> None:
    async with _runtime(
        recovery_config, hook=_crash_at("after_inbound"), expected_exit=InjectedCrash
    ) as life:
        life.submit(_INBOUND)
        await _advance(life)
        assert life.handle.done()
        assert await _phone(life) == []
    await _assert_db_connections_released(recovery_config)
    assert await _rows(recovery_config, "SELECT content FROM public.messages") == [("刚到图书馆",)]

    async with _runtime(recovery_config, _reply()) as life:
        await _advance(life, 90)
        assert await _phone(life) == _RECEIVED
    assert await _rows(recovery_config, "SELECT count(*) FROM public.thoughts") == [(1,)]


async def test_rolls_back_thought_done_and_resumes_without_a_second_call(
    recovery_config: Config,
) -> None:
    async with _runtime(
        recovery_config,
        _reply(),
        hook=_crash_at("before_thought_done_commit"),
        expected_exit=InjectedCrash,
    ) as life:
        life.submit(_INBOUND)
        await _advance(life, 60)
        assert life.handle.done()
        assert await _phone(life) == [("read", 1)]
    await _assert_db_connections_released(recovery_config)
    assert await _rows(
        recovery_config,
        """
        SELECT (SELECT count(*) FROM public.decision_records),
               (SELECT count(*) FROM public.batches),
               (SELECT count(*) FROM public.outbox),
               (SELECT count(*) FROM public.domain_events WHERE event_type = %s)
        """,
        (str(EventType.CHAT_DECIDED),),
    ) == [(0, 0, 0, 0)]

    async with _runtime(recovery_config) as life:
        await _advance(life, 30)
        assert await _phone(life) == _RECEIVED
    assert await _rows(
        recovery_config,
        """
        SELECT (SELECT count(*) FROM public.llm_calls),
               (SELECT count(*) FROM public.decision_records),
               (SELECT count(*) FROM public.outbox),
               (SELECT count(*) FROM public.domain_events WHERE event_type = %s)
        """,
        (str(EventType.CHAT_DECIDED),),
    ) == [(1, 1, 1, 1)]


async def test_recovers_thought_result_committed_without_a_wake(recovery_config: Config) -> None:
    async with _runtime(
        recovery_config,
        FakeStep(_reply(), delay_seconds=5),
        hook=_crash_at("before_thought_wake"),
        expected_exit=ExceptionGroup,
    ) as life:
        life.submit(_INBOUND)
        await _advance(life, 65)
        assert not life.handle.done()
        assert await _phone(life) == [("read", 1)]
        life.handle.cancel()
        await _advance(life)
    await _assert_db_connections_released(recovery_config)
    assert await _rows(
        recovery_config,
        """
        SELECT t.status, t.result IS NOT NULL, m.status
        FROM public.thoughts t JOIN public.mailbox m ON m.ref = t.thought_id::text
        WHERE m.kind = 'thought_done'
        """,
    ) == [("done", True, "pending")]

    async with _runtime(recovery_config) as life:
        await _advance(life, 30)
        assert await _phone(life) == _RECEIVED
    assert await _rows(recovery_config, "SELECT count(*) FROM public.llm_calls") == [(1,)]


async def test_abandoned_model_call_reuses_same_thought_after_restart(
    recovery_config: Config,
) -> None:
    async with _runtime(
        recovery_config, FakeStep(_reply(), delay_seconds=50), expected_exit=TaskCancelled
    ) as life:
        life.submit(_INBOUND)
        await _advance(life, 60)
        old_thought = await _rows(
            recovery_config,
            "SELECT thought_id, trigger_ref FROM public.thoughts WHERE status = 'running'",
        )
        assert len(old_thought) == 1
        assert await _rows(recovery_config, "SELECT status FROM public.llm_calls") == [
            ("in_flight",)
        ]
        life.handle.cancel()
        await _advance(life)
    await _assert_db_connections_released(recovery_config)
    assert await _rows(recovery_config, "SELECT status FROM public.llm_calls") == [("abandoned",)]

    async with _runtime(recovery_config, _reply()) as life:
        await _advance(life, 30)
        assert await _phone(life) == _RECEIVED
    assert (
        await _rows(recovery_config, "SELECT thought_id, trigger_ref FROM public.thoughts")
        == old_thought
    )
    assert await _rows(
        recovery_config, "SELECT status FROM public.llm_calls ORDER BY world_time, call_id"
    ) == [("abandoned",), ("ok",)]


async def test_startup_sends_pending_read_receipt_without_new_ingress(
    recovery_config: Config,
) -> None:
    async with _runtime(
        recovery_config, hook=_crash_at("after_read"), expected_exit=InjectedCrash
    ) as life:
        life.submit(_INBOUND)
        await _advance(life, 60)
        assert life.handle.done()
        assert await _phone(life) == []
    await _assert_db_connections_released(recovery_config)
    state = "SELECT read_watermark_seq, read_receipt_sent_seq FROM public.conversations"
    assert await _rows(recovery_config, state) == [(1, 0)]
    assert await _rows(
        recovery_config, "SELECT status FROM public.mailbox WHERE kind = 'read_receipt'"
    ) == [("pending",)]

    async with _runtime(recovery_config, _reply()) as life:
        await _advance(life)
        assert await _phone(life) == [("read", 1)]
        await _advance(life, 30)
        assert await _phone(life) == _RECEIVED
    assert await _rows(recovery_config, state) == [(1, 1)]


async def test_clean_stop_persists_ordinary_clock_advances(recovery_config: Config) -> None:
    runtime = recovery_config.runtime.model_copy(update={"sim_idle_seconds": 3 * 24 * 3600})
    config = recovery_config.model_copy(update={"runtime": runtime})
    async with _runtime(config) as life:
        await _advance(life, 2 * 24 * 3600)
        day_three = life.clock.now()
        assert await _rows(
            config,
            "SELECT life_progress_at < %s FROM public.character_state",
            (day_three,),
        ) == [(True,)]

    async with _runtime(config) as restarted:
        assert restarted.clock.now() >= day_three
        assert await _phone(restarted) == []


async def test_overdue_read_waits_until_wake_after_restart(database_factory) -> None:
    before_bed = datetime(2026, 11, 30, 1, 28, tzinfo=TZ)
    database = await database_factory(as_of=before_bed)
    immediate = DurationRange(minimum=0, maximum=0)
    before = database.config.model_copy(
        update={
            "runtime": RuntimeConfig(
                free_glance_seconds=immediate, class_glance_seconds=immediate, read_quiet_seconds=60
            )
        }
    )
    await switch_mode(before, "normal")
    read_mail = (
        "SELECT mailbox_id, due_world_time FROM public.mailbox"
        " WHERE kind = 'read' AND status = 'pending'"
    )
    async with _runtime(before, start_at=before_bed) as life:
        life.submit(_INBOUND)
        await _advance(life)
        ((mail_id, due),) = await _rows(before, read_mail)
        assert due == before_bed.replace(minute=29)

    sleeping = before_bed.replace(hour=3, minute=0)
    wake = sleeping.replace(hour=10)
    marks = "SELECT read_watermark_seq, read_receipt_sent_seq FROM public.conversations"
    async with _runtime(before, _reply(), start_at=sleeping) as life:
        await _advance(life)
        assert await _rows(before, read_mail) == [(mail_id, wake)]
        assert await _rows(before, marks) == [(0, 0)]
        assert await _phone(life) == []
        assert isinstance(life.clock, SimClock)
        await life.clock.advance_to(wake - timedelta(seconds=1))
        assert await _phone(life) == []
        await life.clock.advance_to(wake)
        assert await _rows(before, marks) == [(1, 1)]
        assert await _phone(life) == [("read", 1)]
