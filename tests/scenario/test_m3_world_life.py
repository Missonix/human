"""M3b through Life, the simulated phone, and real process termination."""

import asyncio
import signal
import sys
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
from json import dumps, loads
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from conftest import DatabaseFactory
from psycopg.rows import TupleRow

from human.config import Config, DurationRange
from human.core.clock import TZ, Clock, SimClock
from human.core.errors import LifeProgressChanged
from human.llm.provider import FakeProvider, FakeStep, Request, Response
from human.runtime.life import Life, ModeChange, start_runtime, switch_mode
from human.store.chat import Inbound
from human.store.db import connect
from human.store.llm_ledger import LLMLedger
from human.store.world_timeline import read_timeline
from human.world.director import WorldEvent, event_allowed
from human.world.schedule import ScheduleBlock, active_block

pytestmark = pytest.mark.asyncio

_ORIGIN = datetime(2026, 11, 26, tzinfo=TZ)
_WAKE = _ORIGIN.replace(hour=8)
_MODEL_TITLE = "在书架边整理明信片"
_OLD_DETAIL = "刚把明信片按颜色排好"
_NEW_DETAIL = "饭碗里还有最后一口饭"
_BROWSE = "刷到讨论城市夜校的帖子，觉得陶艺课有点意思"


def _reply(text: str) -> Response:
    return Response(
        dumps(
            {
                "reply": "now",
                "inner_thought": "就简单说一句",
                "messages": [{"key": "m1", "text": text}],
            },
            ensure_ascii=False,
        ),
        "stop",
    )


def _response(**payload: object) -> Response:
    return Response(dumps(payload, ensure_ascii=False), "stop")


class WorldProvider(FakeProvider):
    def __init__(
        self,
        clock: Clock,
        replies: Iterable[Response],
        *,
        schedule: bool,
        hold_schedule: bool,
        hold_detail: bool,
        details: tuple[str, ...],
        block_summaries: tuple[FakeStep | Response, ...],
        hold_chat_count: int,
        hold_detail_at: int,
    ) -> None:
        super().__init__(
            clock,
            replies,
            by_request={
                **(
                    {
                        ("life_detail", "elaborate_block"): [
                            _response(detail_text=text) for text in details
                        ]
                    }
                    if details
                    else {}
                ),
                **({("life_detail", "block_summary"): block_summaries} if block_summaries else {}),
                ("browse", "browse"): [_response(summary=_BROWSE)] * 3,
            },
        )
        self.schedule_enabled = schedule
        self.schedule_gate = clock.event()
        self.detail_gate = clock.event()
        self.chat_gate = clock.event()
        self.hold_chat_count = hold_chat_count
        self.hold_detail_at = hold_detail_at
        self.chat_started = 0
        self.details_started = 0
        if not hold_schedule:
            self.schedule_gate.set()
        if not hold_detail:
            self.detail_gate.set()

    def has_script(self, route: str | None, purpose: str | None) -> bool:
        return (self.schedule_enabled and (route, purpose) == ("schedule", "schedule")) or (
            super().has_script(route, purpose)
        )

    async def complete(self, request: Request) -> Response:
        if (request.route, request.purpose) == ("schedule", "schedule"):
            self.requests.append(request)
            await self.schedule_gate.wait()
            data = _input(request)
            blocks = [ScheduleBlock.model_validate(value) for value in data["blocks"]]
            index = next(i for i, block in enumerate(blocks) if block.can_elaborate)
            blocks[index] = blocks[index].model_copy(
                update={"title": _MODEL_TITLE, "key": "breakfast"}
            )
            return _response(blocks=[block.model_dump(mode="json") for block in blocks])
        result = await super().complete(request)
        if request.purpose == "elaborate_block":
            self.details_started += 1
            if self.details_started == self.hold_detail_at:
                await self.detail_gate.wait()
        elif request.purpose == "chat":
            self.chat_started += 1
            if self.chat_started <= self.hold_chat_count:
                await self.chat_gate.wait()
        return result


def _input(request: Request) -> dict[str, Any]:
    return cast(dict[str, Any], loads(_content(request)))


def _content(request: Request) -> str:
    content = request.messages[1]["content"]
    assert isinstance(content, str)
    return content


def _weather(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "daily": {
                "time": [request.url.params["start_date"]],
                "temperature_2m_mean": [-4],
                "precipitation_sum": [6],
            }
        },
    )


def _feeds(request: httpx.Request) -> httpx.Response:
    assert request.url.path == "/zhihu/hot"
    return httpx.Response(
        200,
        text=(
            '<rss version="2.0"><channel><item><title>杭州城市夜校</title>'
            "<description>周末增开陶艺班 https://example.test</description>"
            "</item></channel></rss>"
        ),
    )


@asynccontextmanager
async def _run(
    config: Config,
    *replies: Response,
    schedule: bool = False,
    hold_schedule: bool = False,
    hold_detail: bool = False,
    details: tuple[str, ...] = (),
    block_summaries: tuple[FakeStep | Response, ...] = (),
    perception: bool = False,
    glance: float = 0,
    hold_chat_count: int = 0,
    hold_detail_at: int = 1,
) -> AsyncIterator[tuple[Life, SimClock, WorldProvider]]:
    interval = DurationRange(minimum=glance, maximum=glance)
    runtime = config.runtime.model_copy(
        update={
            "class_glance_seconds": interval,
            "free_glance_seconds": interval,
            "read_quiet_seconds": 1,
            "thinking_seconds": DurationRange(minimum=0, maximum=0),
            "typing_jitter_seconds": 0,
        }
    )
    config = config.model_copy(update={"runtime": runtime})
    provider: WorldProvider | None = None

    def make_provider(clock: Clock) -> WorldProvider:
        nonlocal provider
        provider = WorldProvider(
            clock,
            replies,
            schedule=schedule,
            hold_schedule=hold_schedule,
            hold_detail=hold_detail,
            details=details,
            block_summaries=block_summaries,
            hold_chat_count=hold_chat_count,
            hold_detail_at=hold_detail_at,
        )
        return provider

    await switch_mode(config, "normal")
    life = await start_runtime(
        config,
        provider_factory=make_provider,
        weather_transport=httpx.MockTransport(_weather) if perception else None,
        feed_transport=httpx.MockTransport(_feeds) if perception else None,
    )
    try:
        assert isinstance(life.clock, SimClock) and provider is not None
        yield life, life.clock, provider
    finally:
        await life.stop()


async def _rows(config: Config, query: str, params: tuple[object, ...] = ()) -> list[TupleRow]:
    async with connect(config) as conn:
        return await (await conn.execute(query, params)).fetchall()


async def _stage_delivery(
    life: Life, clock: SimClock, due: datetime, *, glance_seconds: float = 1
) -> None:
    life.submit(Inbound("见习同事", "有空回一句吗"))
    await clock.advance(timedelta(seconds=glance_seconds))
    async with connect(life.store.config) as conn:
        row = await conn.execute(
            "UPDATE public.outbox SET planned_world_time = %s WHERE status = 'planned'",
            (due,),
        )
        assert row.rowcount == 1


async def _delivered(life: Life) -> list[TupleRow]:
    return await _rows(
        life.store.config,
        """
        SELECT channel_conversation_key, content FROM public.cli_sim_deliveries
        WHERE kind = 'message' ORDER BY sim_seq
        """,
    )


async def test_three_wake_days_use_model_forecast_and_feed(
    database_factory: DatabaseFactory,
) -> None:
    db = await database_factory(as_of=_ORIGIN)
    async with _run(db.config, _reply("夜校陶艺看着有点意思"), schedule=True, perception=True) as (
        life,
        clock,
        provider,
    ):
        await clock.advance_to(_ORIGIN + timedelta(days=2, hours=22))
        rows = await _rows(
            db.config,
            """
            SELECT wake_date, schedule_source, weather FROM public.world_days
            WHERE planned_world_time >= %s ORDER BY wake_date
            """,
            (_ORIGIN,),
        )
        rows = [row for row in rows if row[0] >= _ORIGIN.date()]
        assert [row[:2] for row in rows] == [
            (_ORIGIN.date() + timedelta(days=offset), "model") for offset in range(3)
        ]
        assert all(row[2]["temperature_c"] == -4 for row in rows)
        blocks = [
            ScheduleBlock.model_validate(data)
            for (data,) in await _rows(
                db.config, "SELECT data FROM public.schedule_blocks ORDER BY start_at"
            )
        ]
        assert blocks[0].start_at == _ORIGIN
        assert all(left.end_at == right.start_at for left, right in zip(blocks, blocks[1:]))
        for day, *_ in rows:
            scheduled = [block for block in blocks if block.wake_date == day]
            assert 6 <= len(scheduled) <= 9 and scheduled[-1].kind == "sleep"
            assert _MODEL_TITLE in [block.title for block in scheduled]
        [(cold,)] = await _rows(
            db.config,
            "SELECT data->>'cold' FROM public.body_states ORDER BY effective_at DESC LIMIT 1",
        )
        assert int(cold) >= 50
        director = [
            WorldEvent.model_validate(data)
            for (data,) in await _rows(
                db.config,
                "SELECT data FROM public.world_events WHERE source='director' ORDER BY effective_at, effect_key",
            )
        ]
        assert all(event_allowed(event, director[:index]) for index, event in enumerate(director))
        for day, *_ in rows:
            assert (
                1
                <= sum(event.at.date() == day and event.severity == "minor" for event in director)
                <= 3
            )
        life.submit(Inbound("同学", "你刚才刷到什么好玩的"))
        await clock.advance(timedelta(seconds=12))
        assert await _delivered(life) == [("同学", "夜校陶艺看着有点意思")]
        schedule_calls = [request for request in provider.requests if request.purpose == "schedule"]
        assert len(schedule_calls) == 3
        assert all(_input(request)["weather"]["temperature_c"] == -4 for request in schedule_calls)
        browse_calls = [request for request in provider.requests if request.purpose == "browse"]
        assert browse_calls and "杭州城市夜校" in _content(browse_calls[-1])
        assert "https://example.test" not in _content(browse_calls[-1])
        [chat] = [request for request in provider.requests if request.purpose == "chat"]
        assert _BROWSE in _content(chat) and "-4°C" in _content(chat)
        assert await _rows(
            db.config, "SELECT summary FROM public.world_events WHERE source='browse'"
        )


@pytest.mark.parametrize(
    ("arrived", "earliest", "availability"),
    [
        (_ORIGIN.replace(minute=30), _ORIGIN.replace(minute=31), "brief"),
        (_ORIGIN.replace(hour=2, minute=30), _WAKE, "unavailable"),
        (datetime(2026, 12, 5, 3, tzinfo=TZ), datetime(2026, 12, 5, 11, tzinfo=TZ), "unavailable"),
        (
            datetime(2026, 12, 12, 15, 30, tzinfo=TZ),
            datetime(2026, 12, 12, 17, 25, tzinfo=TZ),
            "unavailable",
        ),
    ],
    ids=["origin-rest", "origin-sleep", "delayed-wake", "cet6"],
)
async def test_phone_waits_for_committed_availability(
    database_factory: DatabaseFactory, arrived: datetime, earliest: datetime, availability: str
) -> None:
    db = await database_factory(as_of=arrived)
    async with _run(db.config, _reply("刚看到"), glance=60) as (life, clock, provider):
        assert await _rows(
            db.config,
            "SELECT data->>'phone_availability' FROM public.schedule_blocks WHERE start_at <= %s AND end_at > %s",
            (arrived, arrived),
        ) == [(availability,)]
        life.submit(Inbound("同学", "醒了没"))
        await clock.advance_to(earliest - timedelta(seconds=1))
        assert provider.requests == []
        assert await _rows(db.config, "SELECT * FROM public.cli_sim_deliveries") == []
        await clock.advance_to(earliest)
        assert await _rows(
            db.config,
            "SELECT kind, delivered_world_time FROM public.cli_sim_deliveries",
        ) == [("read", earliest)]


@pytest.mark.parametrize("day", [16, 17])
async def test_period_pain_slows_phone_glance(database_factory: DatabaseFactory, day: int) -> None:
    at = datetime(2026, 12, day, 12, tzinfo=TZ)
    db = await database_factory(as_of=at)
    async with _run(db.config, _reply("刚看到你消息"), glance=60) as (life, clock, provider):
        life.submit(Inbound("同学", "方便说话吗"))
        await clock.advance(timedelta(seconds=89))
        assert provider.requests == []
        assert await _rows(db.config, "SELECT * FROM public.cli_sim_deliveries") == []
        await clock.advance(timedelta(seconds=60))
        assert await _delivered(life) == [("同学", "刚看到你消息")]
        [request] = provider.requests
        assert "生理期头两天" in _content(request)


async def test_shared_elaboration_does_not_block_due_outbox(
    database_factory: DatabaseFactory,
) -> None:
    db = await database_factory(as_of=_ORIGIN.replace(minute=30))
    async with _run(
        db.config,
        _reply("稍晚再聊"),
        _reply("整理明信片呢"),
        _reply("在整理卡片"),
        details=(_OLD_DETAIL,),
        hold_detail=True,
    ) as (life, clock, provider):
        await _stage_delivery(life, clock, _WAKE + timedelta(seconds=8))
        await clock.advance_to(_WAKE + timedelta(seconds=1))
        life.submit(Inbound("小顾", "你在干嘛"))
        life.submit(Inbound("小周", "现在干嘛呢"))
        await clock.advance(timedelta(seconds=10))
        assert await _delivered(life) == [("见习同事", "稍晚再聊")]
        assert provider.details_started == 1
        assert await _rows(
            db.config,
            "SELECT count(*), count(DISTINCT waiting_job_id) FROM public.thoughts WHERE status='waiting_world'",
        ) == [(2, 1)]
        provider.detail_gate.set()
        await clock.advance(timedelta(seconds=12))
        contexts = [_content(request) for request in provider.requests if request.purpose == "chat"]
        assert len(contexts) == 3 and all(_OLD_DETAIL in content for content in contexts[1:])
        delivered = [row for row in await _delivered(life) if row[0] != "见习同事"]
        assert sorted(room for room, _ in delivered) == ["小周", "小顾"]
        assert {content for _, content in delivered} == {"整理明信片呢", "在整理卡片"}
        assert await _rows(
            db.config, "SELECT detail_text FROM public.schedule_blocks WHERE detail_status='ready'"
        ) == [(_OLD_DETAIL,)]


async def test_elaboration_finishing_after_boundary_is_archived_in_original_block(
    database_factory: DatabaseFactory,
) -> None:
    boundary = _ORIGIN.replace(hour=12)
    db = await database_factory(as_of=boundary - timedelta(seconds=25))
    async with _run(
        db.config,
        _reply("在吃饭"),
        details=(_OLD_DETAIL, _NEW_DETAIL),
        hold_detail=True,
    ) as (life, clock, provider):
        life.submit(Inbound("小周", "在干嘛"))
        await clock.advance_to(boundary + timedelta(seconds=5))
        assert provider.details_started == 1
        assert await _delivered(life) == []
        provider.detail_gate.set()
        await clock.advance(timedelta(seconds=12))
        assert await _delivered(life) == [("小周", "在吃饭")]
        [chat] = [request for request in provider.requests if request.purpose == "chat"]
        assert _NEW_DETAIL in _content(chat) and _OLD_DETAIL not in _content(chat)
        rows = await _rows(
            db.config,
            "SELECT detail_text FROM public.schedule_blocks WHERE detail_status='ready' ORDER BY start_at",
        )
        assert rows == [(_OLD_DETAIL,), (_NEW_DETAIL,)]


async def test_pending_schedule_keeps_watermark_and_allows_due_outbox(
    database_factory: DatabaseFactory,
) -> None:
    db = await database_factory(as_of=_ORIGIN.replace(minute=30))
    async with _run(
        db.config,
        _reply("别等我了"),
        _reply("刚拿起手机"),
        schedule=True,
        hold_schedule=True,
        glance=2,
    ) as (life, clock, provider):
        await _stage_delivery(life, clock, _WAKE + timedelta(seconds=8), glance_seconds=2)
        await clock.advance_to(_WAKE + timedelta(seconds=9))
        assert await _delivered(life) == [("见习同事", "别等我了")]
        assert await _rows(
            db.config,
            "SELECT provisional FROM public.schedule_blocks WHERE start_at <= %s AND end_at > %s",
            (clock.now(), clock.now()),
        ) == [(True,)]
        assert await _rows(
            db.config, "SELECT status FROM public.world_jobs WHERE kind='schedule'"
        ) == [("running",)]
        [(watermark,)] = await _rows(
            db.config, "SELECT world_progress_at FROM public.character_state"
        )
        assert watermark <= _WAKE
        life.submit(Inbound("同学", "醒了吗"))
        await clock.advance(timedelta())
        provider.schedule_gate.set()
        await clock.advance(timedelta(seconds=1))
        assert (
            await _rows(
                db.config,
                "SELECT kind FROM public.cli_sim_deliveries WHERE channel_conversation_key = '同学'",
            )
            == []
        )
        assert await _rows(
            db.config,
            "SELECT schedule_source FROM public.world_days WHERE wake_date=%s",
            (_WAKE.date(),),
        ) == [("model",)]
        [(after,)] = await _rows(db.config, "SELECT world_progress_at FROM public.character_state")
        assert after > _WAKE
        await clock.advance(timedelta(seconds=8))
        assert await _delivered(life) == [("见习同事", "别等我了"), ("同学", "刚拿起手机")]


async def test_old_day_model_does_not_expose_uncovered_current_day(
    database_factory: DatabaseFactory,
) -> None:
    db = await database_factory(as_of=_ORIGIN.replace(minute=30))
    now = _ORIGIN + timedelta(days=2, hours=12)
    async with _run(
        db.config,
        _reply("稍晚联系"),
        _reply("看到啦"),
        schedule=True,
        hold_schedule=True,
    ) as (life, clock, provider):
        await _stage_delivery(life, clock, now + timedelta(seconds=4))
        # Park the world while keeping the independent, already durable outbox fixture.
        async with connect(db.config) as conn:
            await conn.execute("UPDATE public.character_state SET mode = 'paused'")
        life.wake()
        await clock.advance_to(now)
        life.submit(ModeChange("normal"))
        await clock.advance(timedelta())
        [schedule] = [request for request in provider.requests if request.purpose == "schedule"]
        assert _input(schedule)["day"] == _ORIGIN.date().isoformat()
        assert (
            await _rows(
                db.config,
                "SELECT block_id FROM public.schedule_blocks WHERE start_at <= %s AND end_at > %s AND superseded_at IS NULL",
                (now, now),
            )
            == []
        )

        life.submit(Inbound("同学", "现在方便说话吗"))
        await clock.advance(timedelta(seconds=8))
        assert await _delivered(life) == [("见习同事", "稍晚联系")]
        assert (
            await _rows(
                db.config,
                "SELECT kind FROM public.cli_sim_deliveries WHERE channel_conversation_key = '同学'",
            )
            == []
        )
        assert provider.chat_started == 1

        provider.schedule_gate.set()
        await clock.advance(timedelta(seconds=12))
        assert await _delivered(life) == [("见习同事", "稍晚联系"), ("同学", "看到啦")]
        assert (
            await _rows(
                db.config,
                """
            SELECT wake_date, provisional FROM public.schedule_blocks
            WHERE start_at <= %s AND end_at > %s AND superseded_at IS NULL
            """,
                (now, now),
            )
        ) == [(now.date(), False)]


async def test_thought_slot_waiter_elaborates_the_new_block_before_calling_chat(
    database_factory: DatabaseFactory,
) -> None:
    boundary = _ORIGIN.replace(hour=12)
    db = await database_factory(as_of=boundary - timedelta(seconds=25))
    async with _run(
        db.config,
        *([_reply("看到了")] * 3),
        _reply("在吃饭"),
        details=(_OLD_DETAIL, _NEW_DETAIL),
        hold_chat_count=3,
        hold_detail=True,
        hold_detail_at=2,
    ) as (life, clock, provider):
        for peer in ("甲", "乙", "丙", "丁"):
            life.submit(Inbound(peer, "在干嘛"))
        await clock.advance_to(boundary - timedelta(seconds=1))
        assert provider.chat_started == 3 and provider.details_started == 1
        assert await _rows(
            db.config,
            "SELECT status, count(*) FROM public.thoughts GROUP BY status ORDER BY status",
        ) == [("queued", 1), ("running", 3)]
        assert await _rows(
            db.config, "SELECT count(*) FROM public.cli_sim_deliveries WHERE kind='read'"
        ) == [(4,)]

        await clock.advance_to(boundary + timedelta(seconds=1))
        provider.chat_gate.set()
        await clock.advance(timedelta())
        assert provider.chat_started == 3 and provider.details_started == 2
        assert await _rows(
            db.config,
            """
            SELECT count(*) FROM public.thoughts t JOIN public.world_jobs j ON waiting_job_id=job_id
            WHERE t.status='waiting_world' AND j.kind='elaborate_block'
              AND (j.payload->'block'->>'start_at')::timestamptz = %s
            """,
            (boundary,),
        ) == [(1,)]

        provider.detail_gate.set()
        await clock.advance(timedelta(seconds=12))
        chat = [request for request in provider.requests if request.purpose == "chat"]
        assert len(chat) == 4
        assert _NEW_DETAIL in _content(chat[-1]) and _OLD_DETAIL not in _content(chat[-1])
        assert [text for _, text in await _delivered(life)].count("在吃饭") == 1


async def test_chat_waits_for_world_model_slot_and_snapshots_the_new_block(
    database_factory: DatabaseFactory,
) -> None:
    boundary = _ORIGIN.replace(hour=12)
    start = boundary - timedelta(seconds=2)
    released = boundary + timedelta(seconds=2)
    db = await database_factory(as_of=start)
    config = db.config.model_copy(
        update={
            "llm": db.config.llm.model_copy(
                update={
                    "provider": db.config.llm.provider.model_copy(update={"max_concurrency": 1})
                }
            )
        }
    )
    async with connect(config) as conn:
        previous = await conn.execute(
            """
            UPDATE public.schedule_blocks SET detail_status = 'ready', detail_text = %s
            WHERE start_at <= %s AND end_at = %s AND NOT provisional AND superseded_at IS NULL
            """,
            (_OLD_DETAIL, start, boundary),
        )
        assert previous.rowcount == 1
        queued = await conn.execute(
            """
            INSERT INTO public.world_jobs (
                job_id, character_id, kind, dedupe_key, status, due_world_time,
                created_world_time, payload
            )
            SELECT gen_random_uuid(), character_id, 'block_summary', 'earlier-block-summary',
                   'queued', %s, %s,
                   jsonb_build_object('block_id', b.block_id, 'block', b.data)
            FROM public.schedule_blocks b
            WHERE b.end_at <= %s AND NOT b.provisional AND b.superseded_at IS NULL
            ORDER BY b.end_at DESC LIMIT 1
            """,
            (start, start, start),
        )
        assert queued.rowcount == 1

    async with _run(
        config,
        _reply("在吃饭"),
        details=(_NEW_DETAIL,),
        block_summaries=(
            FakeStep(_response(summary="早前那段活动结束了"), delay_seconds=4),
            _response(summary="上午的活动结束了"),
        ),
    ) as (life, clock, provider):
        life.submit(Inbound("小周", "在干嘛"))
        await clock.advance_to(boundary - timedelta(seconds=1))
        assert [request.purpose for request in provider.requests] == ["block_summary"]
        assert await _rows(config, "SELECT status, input_snapshot FROM public.thoughts") == [
            ("queued", None)
        ]
        await clock.advance_to(released - timedelta(microseconds=1))
        assert provider.chat_started == provider.details_started == 0

        await clock.advance_to(released)
        [detail] = [
            request for request in provider.requests if request.purpose == "elaborate_block"
        ]
        assert datetime.fromisoformat(_input(detail)["block"]["start_at"]) == boundary
        [chat] = [request for request in provider.requests if request.purpose == "chat"]
        assert _NEW_DETAIL in _content(chat) and _OLD_DETAIL not in _content(chat)
        assert await _rows(
            config,
            "SELECT (input_snapshot->>'world_time')::timestamptz FROM public.thoughts",
        ) == [(released,)]
        await clock.advance(timedelta(seconds=10))
        assert await _delivered(life) == [("小周", "在吃饭")]


async def test_pausing_a_promise_waiting_for_details_restarts_its_round_for_free(
    database_factory: DatabaseFactory,
) -> None:
    boundary = _ORIGIN.replace(hour=12)
    db = await database_factory(as_of=boundary - timedelta(minutes=2))
    promise_text = "今天中午来问你面试结果"
    question_text = "面试结果怎么样？"
    promise = _response(
        reply="now",
        inner_thought="中午问一问",
        messages=[{"key": "m1", "text": promise_text}],
        promises=[{"topic": "问面试结果", "when_text": "今天中午", "message_key": "m1"}],
    )
    question = _response(
        reply="now",
        inner_thought="到时间了",
        messages=[{"key": "m1", "text": question_text}],
        due_promises=[{"handle": "P1", "asked": True, "message_key": "m1"}],
    )
    promise_state = "SELECT status, run_seq, chances_used, interrupts FROM public.promises"
    thought_rounds = """
        SELECT split_part(trigger_ref, ':', 2)::int, status, skip_reason,
               waiting_job_id IS NOT NULL, result->>'was_paused'
        FROM public.thoughts WHERE trigger_kind = 'promise'
        ORDER BY thought_seq
    """
    async with _run(
        db.config,
        promise,
        question,
        details=(_OLD_DETAIL, _NEW_DETAIL),
        hold_detail=True,
        hold_detail_at=2,
    ) as (life, clock, provider):
        life.submit(Inbound("小周", "我今天去面试"))
        await clock.advance_to(boundary)
        assert await _delivered(life) == [("小周", promise_text)]
        assert provider.chat_started == 1 and provider.details_started == 2
        assert await _rows(db.config, promise_state) == [("pending", 1, 0, 0)]
        assert await _rows(db.config, thought_rounds) == [(1, "waiting_world", None, True, None)]

        life.submit(ModeChange("paused"))
        await clock.advance(timedelta())
        assert await _rows(db.config, promise_state) == [("pending", 2, 0, 0)]
        discarded = (1, "discarded", "paused", False, "true")
        assert await _rows(db.config, thought_rounds) == [discarded]

        provider.detail_gate.set()
        await clock.advance(timedelta(seconds=1))
        assert await _rows(
            db.config,
            "SELECT detail_status, detail_text FROM public.schedule_blocks WHERE start_at = %s",
            (boundary,),
        ) == [("ready", _NEW_DETAIL)]
        assert await _rows(db.config, thought_rounds) == [discarded]
        assert provider.chat_started == 1

        life.submit(ModeChange("normal"))
        await clock.advance(timedelta(seconds=10))
        assert await _rows(db.config, promise_state) == [("fulfilled", 2, 0, 0)]
        assert await _rows(db.config, thought_rounds) == [
            discarded,
            (2, "done", None, False, "false"),
        ]
        assert len([request for request in provider.requests if request.purpose == "chat"]) == 2
        assert await _delivered(life) == [("小周", promise_text), ("小周", question_text)]


_CHILD = """
import asyncio
import os
import signal
import sys
from datetime import timedelta
from pathlib import Path

from human.config import load_config
from human.core.clock import SimClock
from human.llm.provider import FakeProvider
from human.runtime.life import start_runtime

async def main():
    config_path, marker_path, target = sys.argv[1:]
    marker = Path(marker_path)

    def hook(point):
        if point == target:
            temporary = marker.with_suffix('.tmp')
            temporary.write_text(point, encoding='utf-8')
            temporary.replace(marker)
            os.kill(os.getpid(), signal.SIGSTOP)

    config = load_config(Path(config_path), read_dotenv=False, for_test=True)
    runtime = await start_runtime(config, provider_factory=FakeProvider, hook=hook)
    assert isinstance(runtime.clock, SimClock)
    await runtime.clock.advance(timedelta(seconds=5))
    await runtime.stop()

asyncio.run(main())
"""


async def _kill_child(config: Path, marker: Path, point: str) -> None:
    child = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        _CHILD,
        str(config),
        str(marker),
        point,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(20):
            while not marker.exists():
                if child.returncode is not None:
                    output, errors = await child.communicate()
                    pytest.fail((output + errors).decode())
                await asyncio.sleep(0.02)
    finally:
        if child.returncode is None:
            child.kill()
        await child.communicate()
    assert child.returncode == -signal.SIGKILL
    assert marker.read_text(encoding="utf-8") == point


async def _pending_core(config: Config) -> list[TupleRow]:
    return await _rows(
        config,
        """
        SELECT kind, dedupe_key, due_world_time FROM public.alarms
        WHERE status = 'pending' AND payload->>'core' = 'true'
        ORDER BY due_world_time, dedupe_key
        """,
    )


@pytest.mark.parametrize(
    ("point", "job_state"),
    [
        ("after_world_job_claim", "running"),
        ("before_world_result_commit", "running"),
        ("after_world_result_commit", "done"),
        ("before_world_apply_commit", "done"),
    ],
)
async def test_sigkill_restarts_world_jobs_without_duplicate_effects(
    database_factory: DatabaseFactory, tmp_path: Path, point: str, job_state: str
) -> None:
    db = await database_factory(as_of=_WAKE - timedelta(seconds=1))
    await switch_mode(db.config, "normal")
    await _kill_child(db.path, tmp_path / "child-stopped", point)
    jobs = await _rows(db.config, "SELECT job_id, status FROM public.world_jobs")
    assert any(status == job_state for _, status in jobs)
    [(watermark,)] = await _rows(db.config, "SELECT world_progress_at FROM public.character_state")
    assert watermark <= _WAKE
    async with _run(db.config) as (_, clock, _):
        await clock.advance_to(_WAKE + timedelta(seconds=10))
        key = f"plan_day:{date(2026, 11, 26)}"
        assert await _rows(
            db.config, "SELECT count(*) FROM public.world_effects WHERE effect_key=%s", (key,)
        ) == [(1,)]
        assert await _rows(
            db.config, "SELECT status FROM public.alarms WHERE dedupe_key=%s", (key,)
        ) == [("fired",)]
        applied = {
            job_id
            for (job_id,) in await _rows(
                db.config, "SELECT job_id FROM public.world_jobs WHERE status='applied'"
            )
        }
        assert {job_id for job_id, _ in jobs} <= applied
        assert (
            await _rows(
                db.config,
                "SELECT dedupe_key FROM public.world_jobs GROUP BY dedupe_key HAVING count(*) <> 1",
            )
            == []
        )
        assert (
            await _rows(
                db.config,
                "SELECT dedupe_key FROM public.alarms WHERE status='pending' GROUP BY dedupe_key HAVING count(*) > 1",
            )
            == []
        )
        assert await _pending_core(db.config) == [
            ("director", "director:2026-11-26", _ORIGIN.replace(hour=12)),
        ]
        next_wake = (_ORIGIN + timedelta(days=1)).replace(hour=10)
        await clock.advance_to(next_wake + timedelta(seconds=10))
        assert await _rows(
            db.config,
            "SELECT kind, due_world_time, status FROM public.alarms WHERE dedupe_key = 'plan_day:2026-11-27'",
        ) == [("plan_day", next_wake, "fired")]
        assert await _pending_core(db.config) == [
            ("director", "director:2026-11-27", next_wake.replace(hour=12)),
        ]


async def test_sigkill_after_core_commit_resumes_at_the_committed_world_time(
    database_factory: DatabaseFactory,
    tmp_path: Path,
) -> None:
    boundary = _ORIGIN.replace(hour=13, minute=30)
    db = await database_factory(as_of=boundary - timedelta(seconds=1), seed=1)
    await switch_mode(db.config, "normal")
    await _kill_child(db.path, tmp_path / "meal-committed", "after_world_alarm_commit")

    [(continuous, committed)] = await _rows(
        db.config,
        "SELECT world_progress_at, world_committed_at FROM public.character_state",
    )
    assert continuous < boundary and committed == boundary
    assert await _rows(
        db.config,
        "SELECT status, due_world_time FROM public.world_jobs WHERE kind='block_summary'",
    ) == [("queued", boundary)]
    assert await _rows(
        db.config,
        "SELECT (data->>'last_meal_at')::timestamptz FROM public.body_states WHERE effective_at=%s",
        (boundary,),
    ) == [(boundary,)]

    async with _run(db.config) as (_, clock, _):
        assert clock.now() >= committed
        await clock.advance(timedelta(seconds=10))
        assert await _pending_core(db.config) == [
            ("block_end", "block_end:routine:2026-11-26T17:30:00+08:00", _ORIGIN.replace(hour=19)),
        ]
        next_wake = (_ORIGIN + timedelta(days=1)).replace(hour=11)
        await clock.advance_to(next_wake + timedelta(seconds=10))
        assert await _rows(
            db.config,
            "SELECT kind, due_world_time, status FROM public.alarms WHERE dedupe_key = 'plan_day:2026-11-27'",
        ) == [("plan_day", next_wake, "fired")]
        assert await _pending_core(db.config) == [
            ("director", "director:2026-11-27", next_wake.replace(hour=12)),
        ]


@pytest.mark.parametrize("explicit_start", [False, True], ids=["automatic", "explicit"])
async def test_runner_handoff_rechecks_world_commit_after_the_initial_read(
    database_factory: DatabaseFactory,
    monkeypatch: pytest.MonkeyPatch,
    explicit_start: bool,
) -> None:
    boundary = _ORIGIN.replace(hour=13, minute=30)
    before_commit = boundary - timedelta(seconds=1)
    db = await database_factory(as_of=before_commit, seed=1)
    await switch_mode(db.config, "normal")
    lock_runner = LLMLedger._lock_runner

    async def lock_after_world_commit(ledger: LLMLedger, config: Config) -> None:
        async with connect(config) as conn:
            await conn.execute(
                "UPDATE public.character_state SET world_committed_at = %s",
                (boundary,),
            )
        await lock_runner(ledger, config)

    monkeypatch.setattr(LLMLedger, "_lock_runner", lock_after_world_commit)
    if explicit_start:
        with pytest.raises(LifeProgressChanged, match="另一个实例刚运行过"):
            await start_runtime(db.config, provider_factory=FakeProvider, start_at=before_commit)
        assert await _rows(
            db.config,
            "SELECT life_progress_at, world_progress_at, world_committed_at FROM public.character_state",
        ) == [(before_commit, before_commit, boundary)]

    life = await start_runtime(
        db.config, provider_factory=FakeProvider, start_at=boundary if explicit_start else None
    )
    try:
        assert isinstance(life.clock, SimClock) and life.clock.now() == boundary
        await life.clock.advance(timedelta())
        assert not life.handle.done()
        assert await _rows(db.config, "SELECT life_progress_at FROM public.character_state") == [
            (boundary,)
        ]
    finally:
        await life.stop()


async def test_repeated_model_block_key_keeps_each_days_detail_anchor_and_alarm(
    database_factory: DatabaseFactory,
) -> None:
    db = await database_factory(as_of=_WAKE - timedelta(seconds=1))
    async with _run(
        db.config,
        _reply("我在图书馆"),
        _reply("我在食堂"),
        schedule=True,
        details=(_OLD_DETAIL, _NEW_DETAIL),
    ) as (life, clock, _):
        await clock.advance_to(_WAKE)
        life.submit(Inbound("甲", "在干嘛"))
        await clock.advance(timedelta(seconds=12))
        query = """
            SELECT b.block_id, b.block_key, b.wake_date, b.detail_text, an.state_value, a.status
            FROM public.schedule_blocks b
            JOIN public.world_anchors an USING (character_id, block_id)
            JOIN public.alarms a ON a.character_id = b.character_id
                AND a.dedupe_key = 'block_end:' || b.block_key
            WHERE b.data->>'title' = %s AND b.superseded_at IS NULL
            ORDER BY b.wake_date
        """
        [first] = await _rows(db.config, query, (_MODEL_TITLE,))
        assert first[1:] == (
            f"routine:{_WAKE.isoformat()}",
            _WAKE.date(),
            _OLD_DETAIL,
            "图书馆",
            "pending",
        )
        [(second_wake,)] = await _rows(
            db.config,
            """
            SELECT end_at FROM public.schedule_blocks
            WHERE wake_date = %s AND superseded_at IS NULL AND data->>'kind' = 'sleep'
            """,
            (_WAKE.date(),),
        )
        await clock.advance_to(second_wake)
        life.submit(Inbound("乙", "在干嘛"))
        await clock.advance(timedelta(seconds=12))
        after_first, second = await _rows(db.config, query, (_MODEL_TITLE,))
        assert after_first == (*first[:-1], "fired")
        assert second[0] != first[0] and second[1] != first[1]
        assert second[2:] == ((_WAKE + timedelta(days=1)).date(), _NEW_DETAIL, "食堂", "pending")
        [(second_end,)] = await _rows(
            db.config, "SELECT end_at FROM public.schedule_blocks WHERE block_id = %s", (second[0],)
        )
        await clock.advance_to(second_end)
        assert await _rows(db.config, query, (_MODEL_TITLE,)) == [
            after_first,
            (*second[:-1], "fired"),
        ]


async def test_historical_timeline_keeps_the_schedule_before_afternoon_receipt(
    database_factory: DatabaseFactory,
) -> None:
    morning = _ORIGIN.replace(hour=9)
    afternoon = morning.replace(hour=16)
    evening = morning.replace(hour=18, minute=30)
    db = await database_factory(as_of=morning)
    runtime = db.config.runtime
    rules = runtime.promise_dates.model_copy(update={"evening_minute_of_day": 18 * 60})
    config = db.config.model_copy(
        update={"runtime": runtime.model_copy(update={"promise_dates": rules})}
    )
    plan_text = "去市场买菜"
    sent_text = "今天晚上去市场买菜"
    reply = _response(
        reply="now",
        inner_thought="就告诉她原定的安排",
        messages=[{"key": "m1", "text": sent_text}],
        future_plans=[
            {
                "message_key": "m1",
                "when_text": "今天晚上",
                "plan_text": plan_text,
                "location_hint": "市场",
            }
        ],
    )
    async with connect(config) as conn:
        original = await read_timeline(conn, config.character, morning)
    old_evening = active_block(original.blocks, evening)
    assert old_evening is not None and old_evening.kind == "meal"

    async with _run(config, reply) as (life, clock, _):
        await clock.advance_to(afternoon)
        life.submit(Inbound("甲", "你今晚去哪里"))
        await clock.advance(timedelta(seconds=12))
        assert await _delivered(life) == [("甲", sent_text)]
        [(published_at, status)] = await _rows(
            config, "SELECT confirmed_at, status FROM public.planned_intentions"
        )
        assert status == "scheduled" and published_at > afternoon
        async with connect(config) as conn:
            historical = await read_timeline(conn, config.character, morning)
            published = await read_timeline(conn, config.character, published_at)
        assert historical.blocks == original.blocks
        new_evening = active_block(published.blocks, evening)
        assert new_evening is not None and new_evening.title == plan_text
        revisions = await _rows(
            config,
            """
            SELECT valid_from, superseded_at FROM public.schedule_blocks
            WHERE block_key = %s ORDER BY valid_from
            """,
            (old_evening.key,),
        )
        assert revisions == [(_WAKE, published_at), (published_at, None)]
