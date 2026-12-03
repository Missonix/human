"""Exercise durable memory work through Life, PostgreSQL and the simulated channel."""

import asyncio
import signal
import sys
from collections.abc import AsyncIterator, Iterable, Sequence
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
from json import dumps, loads
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from conftest import DatabaseFactory
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from human.channels.cli_sim import CliSim, SendStep
from human.config import Config, DurationRange
from human.core.clock import TZ, Clock, SimClock
from human.core.errors import ConfigError
from human.llm.embedder import Embedder, FakeEmbedder
from human.llm.provider import FakeOutcome, FakeProvider, FakeResponseMissing, FakeStep, Response
from human.memory.models import AudiencePolicy, SourceScene, VisibilityScope
from human.memory.privacy import SELF_AUDIENCE
from human.runtime.life import Life, start_runtime, switch_mode
from human.store.chat import Inbound
from human.store.db import connect
from human.store.memory import vector_literal
from human.store.memory_jobs import record_episode_source

pytestmark = pytest.mark.asyncio
_AT = datetime(2026, 12, 12, 10, tzinfo=TZ)
_SEEN = {"reply": "seen_no_reply", "inner_thought": "看过了"}


def _reply(**data: object) -> Response:
    return Response(dumps(data, ensure_ascii=False), "stop")


def _episode(text: str, *, at: datetime = _AT) -> Response:
    return _reply(episodes=[{"text": text, "occurred_at": at.isoformat(), "importance": 0.8}])


def _fast(config: Config) -> Config:
    zero = DurationRange(minimum=0, maximum=0)
    runtime = config.runtime.model_copy(
        update={
            "free_glance_seconds": zero,
            "class_glance_seconds": zero,
            "read_quiet_seconds": 0,
            "thinking_seconds": zero,
            "typing_jitter_seconds": 0,
        },
    )
    return config.model_copy(update={"runtime": runtime})


@asynccontextmanager
async def _running(
    config: Config,
    *,
    digest: Iterable[FakeOutcome] = (),
    consolidate: Iterable[FakeOutcome] = (),
    schedule: Iterable[FakeOutcome] = (),
    block_summary: Iterable[FakeOutcome] = (),
    chat: Iterable[Response] | None = None,
    send_steps: list[SendStep] | None = None,
    enable_embeddings: bool = True,
    embedder: Embedder | None = None,
) -> AsyncIterator[tuple[Life, SimClock, FakeProvider]]:
    captured: list[FakeProvider] = []

    def provider_factory(clock: Clock) -> FakeProvider:
        provider = FakeProvider(
            clock,
            chat if chat is not None else [_reply(**_SEEN)] * 80,
            by_request={
                key: outcomes
                for key, outcomes in (
                    (("digest", "digest"), digest),
                    (("consolidate", "consolidate"), consolidate),
                    (("schedule", "schedule"), schedule),
                    (("life_detail", "block_summary"), block_summary),
                )
                if outcomes
            },
        )
        captured.append(provider)
        return provider

    life = await start_runtime(
        config,
        provider_factory=provider_factory,
        embedder=(embedder or FakeEmbedder()) if enable_embeddings else None,
        channel_factory=lambda clock: CliSim(config, clock, send_steps=send_steps or ()),
    )
    try:
        assert isinstance(life.clock, SimClock)
        yield life, life.clock, captured[0]
    finally:
        await life.stop()


async def _rows(config: Config, sql: str, params: tuple[object, ...] = ()) -> list[TupleRow]:
    async with connect(config) as conn:
        return await (await conn.execute(sql, params)).fetchall()


def _payloads(provider: FakeProvider, route: str) -> list[dict[str, Any]]:
    result = []
    for request in provider.requests:
        if request.route == route and request.purpose == route:
            content = request.messages[1]["content"]
            assert isinstance(content, str)
            result.append(loads(content))
    return result


_DIGEST_JOBS = """
    SELECT status,due_world_time,attempt_count,
           (payload->>'expected_prev_seq')::bigint,(payload->>'to_ingest_seq')::bigint
    FROM public.memory_jobs WHERE kind = 'digest' ORDER BY created_world_time,job_id
"""


async def test_idle_alarm_moves_and_cap_still_uses_last_digest_time(
    database_factory: DatabaseFactory,
) -> None:
    config = _fast((await database_factory(as_of=_AT - timedelta(minutes=10))).config)
    await switch_mode(config, "normal")
    async with _running(
        config, digest=[_episode("最初的聊后经历"), _episode("后来的聊后经历")]
    ) as (
        life,
        clock,
        provider,
    ):
        life.submit(Inbound("小周", "早上的话题"))
        await clock.advance_to(_AT - timedelta(seconds=1))
        assert _payloads(provider, "digest") == []
        await clock.advance_to(_AT)
        [first] = _payloads(provider, "digest")
        assert first["messages"][0]["sent_world_time"] == (_AT - timedelta(minutes=10)).isoformat()

        next_arrival = _AT + timedelta(minutes=25)
        await clock.advance_to(next_arrival)
        life.submit(Inbound("小周", "新的话题"))
        await clock.advance(timedelta())
        assert await _rows(config, "SELECT due_world_time FROM public.memory_alarms") == [
            (_AT + timedelta(minutes=30),),
        ]
        await clock.advance_to(_AT + timedelta(minutes=30, seconds=-1))
        assert len(_payloads(provider, "digest")) == 1
        await clock.advance(timedelta(seconds=1))
        assert [
            [msg["text"] for msg in payload["messages"]]
            for payload in _payloads(provider, "digest")
        ] == [["早上的话题"], ["新的话题"]]
        assert await _rows(
            config,
            "SELECT text FROM public.memory_episodes WHERE source_effect_key LIKE %s"
            " ORDER BY source_effect_key",
            ("digest:%",),
        ) == [
            ("最初的聊后经历",),
            ("后来的聊后经历",),
        ]


async def test_first_cap_beats_reset_10_minute_idle_alarm(
    database_factory: DatabaseFactory,
) -> None:
    config = _fast((await database_factory(as_of=_AT)).config)
    await switch_mode(config, "normal")
    async with _running(config, digest=[_episode("超过半小时的聊天")]) as (
        life,
        clock,
        provider,
    ):
        for minute in (0, 9, 18, 27):
            await clock.advance_to(_AT + timedelta(minutes=minute))
            life.submit(Inbound("小周", f"从十点算起的第 {minute} 分钟"))
            await clock.advance(timedelta())
        await clock.advance_to(_AT + timedelta(minutes=30, seconds=-1))
        assert _payloads(provider, "digest") == []
        await clock.advance(timedelta(seconds=1))
        [request] = _payloads(provider, "digest")
        assert len(request["messages"]) == 4
        assert (await _rows(config, _DIGEST_JOBS))[0][:2] == (
            "applied",
            _AT + timedelta(minutes=30),
        )


async def test_thirty_messages_freeze_a_batch_while_thirty_first_arrives(
    database_factory: DatabaseFactory,
) -> None:
    config = _fast((await database_factory(as_of=_AT)).config)
    await switch_mode(config, "normal")
    async with _running(
        config,
        digest=[FakeStep(_episode("前 30 条的经历"), delay_seconds=8), _episode("第 31 条的经历")],
    ) as (life, clock, provider):
        for index in range(30):
            life.submit(Inbound("小周", f"这是第 {index + 1} 条"))
        await clock.advance(timedelta(seconds=1))
        [first] = _payloads(provider, "digest")
        assert len(first["messages"]) == 30
        [(status, due, attempts, previous, through)] = await _rows(config, _DIGEST_JOBS)
        assert (status, due, attempts, previous) == ("running", _AT, 1, 0)
        life.submit(Inbound("小周", "这是第 31 条"))
        await clock.advance(timedelta(seconds=2))
        assert len(_payloads(provider, "digest")) == 1
        assert await _rows(
            config, "SELECT pending_count FROM public.conversation_digest_cursors"
        ) == [(31,)]
        await clock.advance_to(_AT + timedelta(minutes=11))
        first, second = _payloads(provider, "digest")
        assert [item["text"] for item in second["messages"]] == ["这是第 31 条"]
        assert first["messages"][-1]["message_id"] != second["messages"][0]["message_id"]
        rows = await _rows(config, _DIGEST_JOBS)
        assert [row[0] for row in rows] == ["applied", "applied"]
        assert rows[0][4] == rows[1][3] == through < rows[1][4]


async def test_five_failures_preserve_the_frozen_batch_for_six_hours(
    database_factory: DatabaseFactory,
) -> None:
    config = _fast((await database_factory(as_of=_AT)).config)
    await switch_mode(config, "normal")
    failures = [FakeResponseMissing("测试提炼服务不可用")] * 5
    async with _running(config, digest=[*failures, _episode("从同一个批次恢复")]) as (
        life,
        clock,
        provider,
    ):
        life.submit(Inbound("小周", "不能丢的原始消息"))
        await clock.advance_to(_AT + timedelta(minutes=26))
        [failed] = await _rows(config, _DIGEST_JOBS)
        assert failed[0] == "failed" and failed[2:4] == (5, 0)
        [(blocked, retry_after, last_digested)] = await _rows(
            config,
            "SELECT blocked_at_seq,retry_after_world_time,last_digested_ingest_seq FROM public.conversation_digest_cursors",
        )
        assert blocked == last_digested == 0
        [(finished,)] = await _rows(
            config, "SELECT finished_world_time FROM public.memory_jobs WHERE kind='digest'"
        )
        assert retry_after == finished + timedelta(hours=6)

        life.submit(Inbound("小周", "冷却期间的新来信"))
        await clock.advance_to(retry_after - timedelta(seconds=1))
        assert await _rows(config, _DIGEST_JOBS) == [failed]
        assert await _rows(config, "SELECT due_world_time FROM public.memory_alarms") == [
            (retry_after,)
        ]
        await clock.advance(timedelta(seconds=1))
        [resumed, *_] = await _rows(config, _DIGEST_JOBS)
        assert resumed[0] == "applied" and resumed[2:] == (1, 0, failed[4])
        requests = _payloads(provider, "digest")
        assert len(requests) >= 6
        assert [message["text"] for message in requests[5]["messages"]] == ["不能丢的原始消息"]


async def test_late_channel_receipt_gets_a_new_ingest_slot(
    database_factory: DatabaseFactory,
) -> None:
    start = _AT.replace(hour=14)
    config = _fast((await database_factory(as_of=start)).config)
    config = config.model_copy(
        update={
            "runtime": config.runtime.model_copy(
                update={"reconcile_seconds": 20 * 60},
            )
        }
    )
    await switch_mode(config, "normal")
    async with _running(
        config,
        digest=[_episode("先收到原话", at=start), _episode("补录送达的回复", at=start)],
        chat=[
            _reply(reply="now", inner_thought="回一句", messages=[{"key": "m1", "text": "知道啦"}])
        ],
        send_steps=[SendStep(outcome="uncertain")],
    ) as (life, clock, provider):
        life.submit(Inbound("小周", "晚点你跟我说一声"))
        await clock.advance_to(start + timedelta(minutes=12))
        [first] = _payloads(provider, "digest")
        assert [item["direction"] for item in first["messages"]] == ["inbound"]
        assert await _rows(config, "SELECT status FROM public.outbox") == [("unverified",)]
        await clock.advance_to(start + timedelta(minutes=36))
        [(sent_at, received_at, out_seq)] = await _rows(
            config,
            "SELECT sent_world_time,received_world_time,ingest_seq FROM public.messages WHERE direction='outbound'",
        )
        assert sent_at < start + timedelta(minutes=10) < received_at
        _, second = _payloads(provider, "digest")
        assert [item["text"] for item in second["messages"]] == ["知道啦"]
        rows = await _rows(config, _DIGEST_JOBS)
        assert rows[-1][3] == rows[0][4] and rows[-1][4] == out_seq


_CHILD = """
import asyncio
import os
import signal
import sys
from datetime import timedelta
from pathlib import Path

from human.config import load_config
from human.core.clock import SimClock
from human.llm.provider import FakeProvider, Response
from human.runtime.life import start_runtime
from human.store.chat import Inbound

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
    digest = Response('{"episodes":[{"text":"SIGKILL 前已冻结的记忆","occurred_at":"2026-12-12T10:00:00+08:00"}]}', 'stop')
    # Seeded world episodes can queue backfill before the Digest deadline.
    # Keep backfill idle so the generic memory hook describes this conversation's Digest.
    runtime = await start_runtime(
        config, hook=hook,
        provider_factory=lambda clock: FakeProvider(
            clock,
            [Response('{"reply":"seen_no_reply","inner_thought":"先不回"}','stop')] * 80,
            by_request={("digest", "digest"): [digest]},
        ),
    )
    assert isinstance(runtime.clock, SimClock)
    runtime.submit(Inbound("小周", "崩溃前已入账"))
    await runtime.clock.advance(timedelta(minutes=11))
    await runtime.stop()

asyncio.run(main())
"""


async def _kill_at(config: Path, marker: Path, point: str) -> None:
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
        async with asyncio.timeout(30):
            while not marker.exists():
                if child.returncode is not None:
                    output, errors = await child.communicate()
                    pytest.fail(
                        f"Child exited with {child.returncode} before hook {point}.\n"
                        f"{(output + errors).decode()}"
                    )
                await asyncio.sleep(0.02)
    finally:
        if child.returncode is None:
            child.kill()
        await child.communicate()
    assert child.returncode == -signal.SIGKILL
    assert marker.read_text(encoding="utf-8") == point


@pytest.mark.parametrize(
    ("point", "state"),
    [
        ("before_memory_job_save", "running"),
        ("memory_job_saved", "done"),
        ("before_memory_job_apply", "done"),
        ("memory_job_applied", "applied"),
    ],
)
async def test_sigkill_preserves_batch_results_at_commit_boundaries(
    database_factory: DatabaseFactory,
    tmp_path: Path,
    point: str,
    state: str,
) -> None:
    db = await database_factory(as_of=_AT)
    await switch_mode(db.config, "normal")
    await _kill_at(db.path, tmp_path / "memory-stop", point)
    [(job_id, current, messages)] = await _rows(
        db.config,
        "SELECT job_id,status,payload->'messages' FROM public.memory_jobs WHERE kind='digest'",
    )
    assert current == state
    assert [(item["direction"], item["text"]) for item in messages] == [("inbound", "崩溃前已入账")]
    async with _running(
        db.config, digest=[_episode("SIGKILL 前已冻结的记忆")], enable_embeddings=False
    ) as (
        _,
        clock,
        provider,
    ):
        await clock.advance(timedelta(minutes=1))
        assert await _rows(
            db.config, "SELECT job_id,status FROM public.memory_jobs WHERE kind='digest'"
        ) == [(job_id, "applied")]
        assert await _rows(
            db.config,
            "SELECT text,count(*) FROM public.memory_episodes WHERE source_effect_key LIKE %s"
            " GROUP BY text",
            ("digest:%",),
        ) == [("SIGKILL 前已冻结的记忆", 1)]
        assert len(_payloads(provider, "digest")) == int(state == "running")
        assert await _rows(
            db.config,
            """
            SELECT c.last_digested_ingest_seq = m.ingest_seq FROM public.conversation_digest_cursors c
            JOIN public.messages m USING (character_id,conversation_id)
            """,
        ) == [(True,)]


async def test_sunday_validity_and_thursday_knowledge_survive_friday_revision(
    database_factory: DatabaseFactory,
) -> None:
    wednesday = datetime(2026, 12, 2, 10, tzinfo=TZ)
    friday = wednesday + timedelta(days=2)
    friday_morning = friday.replace(hour=8)
    monday = wednesday - timedelta(days=9)
    sunday = monday - timedelta(days=1)
    config = _fast((await database_factory(as_of=wednesday)).config)
    await switch_mode(config, "normal")
    async with _running(
        config,
        digest=[
            _reply(
                facts=[
                    {
                        "subject": "对方",
                        "fact_key": "job",
                        "value": "甲公司",
                        "valid_from": (sunday - timedelta(days=20)).isoformat(),
                    }
                ]
            ),
            _reply(
                facts=[
                    {
                        "subject": "对方",
                        "fact_key": "job",
                        "value": "丙公司",
                        "valid_from": friday_morning.isoformat(),
                    },
                    {
                        "subject": "对方",
                        "fact_key": "job",
                        "value": "乙公司",
                        "valid_from": monday.isoformat(),
                    },
                    {
                        "subject": " 室友 ",
                        "fact_key": "job",
                        "value": "丁公司",
                        "valid_from": monday.isoformat(),
                    },
                ]
            ),
        ],
    ) as (life, clock, provider):
        life.submit(Inbound("小周", "我在甲公司上班"))
        await clock.advance_to(wednesday + timedelta(minutes=12))
        await clock.advance_to(friday)
        life.submit(Inbound("小周", "上周一换到乙公司，这周五早上又去了丙公司。室友在丁公司工作。"))
        await clock.advance_to(friday + timedelta(minutes=12))
        assert len(_payloads(provider, "digest")) == 2
        query = """
            SELECT value FROM public.memory_facts WHERE fact_key='job'
              AND subject_person_id = (SELECT sender_person_id FROM public.messages
                                      WHERE direction='inbound' ORDER BY ingest_seq LIMIT 1)
              AND valid_from <= %s AND (valid_until IS NULL OR %s < valid_until)
              AND recorded_world_time <= %s
              AND (superseded_world_time IS NULL OR %s < superseded_world_time)
        """
        thursday = friday - timedelta(days=1)
        assert await _rows(config, query, (thursday, thursday, thursday, thursday)) == [("甲公司",)]
        assert await _rows(config, query, (sunday, sunday, clock.now(), clock.now())) == [
            ("甲公司",)
        ]
        assert await _rows(config, query, (monday, monday, clock.now(), clock.now())) == [
            ("乙公司",)
        ]
        assert await _rows(config, query, (friday, friday, clock.now(), clock.now())) == [
            ("丙公司",)
        ]
        assert await _rows(
            config,
            """
            SELECT value,valid_from,valid_until,recorded_world_time
            FROM public.memory_facts WHERE value IN ('"乙公司"'::jsonb, '"丙公司"'::jsonb)
            ORDER BY valid_from
            """,
        ) == [
            ("乙公司", monday, friday_morning, friday + timedelta(minutes=10)),
            ("丙公司", friday_morning, None, friday + timedelta(minutes=10)),
        ]
        assert await _rows(
            config,
            "SELECT subject,subject_person_id FROM public.memory_facts WHERE value = %s",
            (Jsonb("丁公司"),),
        ) == [("室友", None)]
        assert await _rows(
            config, "SELECT count(*),count(embedding) FROM public.memory_facts WHERE fact_key='job'"
        ) == [(5, 5)]


async def test_bedtime_tail_digest_late_episode_is_consolidated_next_night(
    database_factory: DatabaseFactory,
) -> None:
    start = datetime(2026, 12, 4, 18, tzinfo=TZ)
    config = _fast((await database_factory(as_of=start)).config)
    await switch_mode(config, "normal")
    # The published sleep block is the producer's normal entry point.
    [(bedtime, wake, wake_date)] = await _rows(
        config,
        """
        SELECT start_at,end_at,wake_date FROM public.schedule_blocks
        WHERE data->>'kind' = 'sleep' AND start_at > %s
        ORDER BY start_at LIMIT 1
        """,
        (start,),
    )
    assert isinstance(wake_date, date)
    nighttime = bedtime - timedelta(minutes=1)
    async with _running(
        config,
        digest=[FakeStep(_episode("睡前入账但迟到提炼", at=nighttime), delay_seconds=30)],
        consolidate=[_reply(self_notes=["睡前留一笔"], tomorrow_notes="明天收拾书桌")] * 40,
    ) as (life, clock, provider):
        await clock.advance_to(nighttime)
        life.submit(Inbound("小周", "睡前最后一句"))
        await clock.advance_to(bedtime + timedelta(minutes=2))
        assert len(_payloads(provider, "digest")) == 1
        assert await _rows(
            config,
            "SELECT text,consolidated_at,base_strength FROM public.memory_episodes WHERE text = '睡前入账但迟到提炼'",
        ) == [("睡前入账但迟到提炼", None, 0.6)]
        assert await _rows(
            config,
            "SELECT source_effect_key FROM public.memory_episodes WHERE source_effect_key LIKE %s"
            " LIMIT 1",
            ("block:%",),
        )
        assert await _rows(
            config,
            "SELECT consolidate_notes FROM public.world_days WHERE wake_date=%s",
            (wake_date + timedelta(days=1),),
        ) == [("明天收拾书桌",)]

        await clock.advance_to(wake + timedelta(minutes=2))
        [(next_bedtime,)] = await _rows(
            config,
            """
            SELECT start_at FROM public.schedule_blocks WHERE data->>'kind'='sleep' AND start_at > %s
            ORDER BY start_at LIMIT 1
            """,
            (wake,),
        )
        await clock.advance_to(next_bedtime + timedelta(minutes=2))
        [(consolidated_at, strength)] = await _rows(
            config,
            "SELECT consolidated_at,base_strength FROM public.memory_episodes WHERE text = '睡前入账但迟到提炼'",
        )
        assert consolidated_at >= next_bedtime and strength == pytest.approx(0.8)


async def test_slow_consolidation_keeps_next_wake_and_world_watermark_moving(
    database_factory: DatabaseFactory,
) -> None:
    start = datetime(2026, 12, 4, 18, tzinfo=TZ)
    config = _fast((await database_factory(as_of=start)).config)
    [(bedtime, wake)] = await _rows(
        config,
        """
        SELECT start_at,end_at FROM public.schedule_blocks
        WHERE data->>'kind'='sleep' AND start_at > %s ORDER BY start_at LIMIT 1
        """,
        (start,),
    )
    delay = (wake - bedtime) + timedelta(minutes=5)
    routes = dict(config.llm.routes)
    routes["consolidate"] = routes["consolidate"].model_copy(
        update={"deadline_seconds": delay.total_seconds() + 60},
    )
    config = config.model_copy(
        update={
            "llm": config.llm.model_copy(
                update={
                    "routes": routes,
                    "provider": config.llm.provider.model_copy(update={"max_concurrency": 1}),
                }
            )
        }
    )
    async with connect(config) as conn:
        row = await (
            await conn.execute("SELECT character_id FROM public.character_state")
        ).fetchone()
        assert row is not None
        await record_episode_source(
            conn,
            row[0],
            effect_key="m4-slow-private",
            text="私聊桶单独整理",
            occurred_at=start,
            audience=AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (uuid4(),)),
            now=start,
        )
    await switch_mode(config, "normal")
    async with _running(
        config,
        enable_embeddings=False,
        schedule=[_reply(blocks=[])],
        block_summary=[_reply(summary="这个时段结束了")] * 80,
        chat=[_reply(reply="now", inner_thought="刚看到", messages=["我在呢"])],
        consolidate=[
            FakeStep(_reply(tomorrow_notes="醒后来不及读到"), delay_seconds=delay.total_seconds()),
            FakeStep(_reply(episodes=[]), delay_seconds=600),
            *([_reply(episodes=[])] * 8),
        ],
    ) as (life, clock, provider):
        await clock.advance_to(wake + timedelta(minutes=1))
        # Sample the continuous watermark at the new time even if the mailbox is idle.
        life.wake()
        await clock.advance(timedelta())
        assert len(_payloads(provider, "consolidate")) == 1
        assert not _payloads(provider, "schedule")
        assert await _rows(
            config, "SELECT status FROM public.memory_jobs WHERE kind='consolidate'"
        ) == [("running",)]
        [(planned, notes)] = await _rows(
            config,
            "SELECT planned_world_time,consolidate_notes FROM public.world_days WHERE wake_date=%s",
            (wake.astimezone(TZ).date(),),
        )
        assert planned == wake and notes is None
        assert await _rows(
            config,
            "SELECT status, result FROM public.world_jobs "
            "WHERE kind='block_summary' AND due_world_time=%s",
            (wake,),
        ) == [("applied", {})]
        [(world_progress,)] = await _rows(
            config, "SELECT world_progress_at FROM public.character_state"
        )
        assert world_progress > wake
        life.submit(Inbound("小周", "起床了吗"))
        await clock.advance_to(wake + timedelta(minutes=6))
        assert len(_payloads(provider, "consolidate")) >= 2
        assert await _rows(
            config, "SELECT status FROM public.memory_jobs WHERE kind='consolidate'"
        ) == [("running",)]
        second_bucket = [
            index
            for index, request in enumerate(provider.requests)
            if request.purpose == "consolidate"
        ][1]
        assert any(request.purpose == "chat" for request in provider.requests[:second_bucket])
        assert await _rows(
            config, "SELECT content FROM public.cli_sim_deliveries WHERE kind='message'"
        ) == [("我在呢",)]
        await clock.advance_to(wake + timedelta(minutes=17))
        assert await _rows(
            config, "SELECT status FROM public.memory_jobs WHERE kind='consolidate'"
        ) == [("applied",)]
        [(next_end,)] = await _rows(
            config,
            "SELECT min(end_at) FROM public.schedule_blocks "
            "WHERE end_at > %s AND superseded_at IS NULL AND NOT provisional",
            (clock.now(),),
        )
        await clock.advance_to(next_end + timedelta(seconds=5))
        assert await _rows(
            config,
            "SELECT status, result->>'summary' FROM public.world_jobs "
            "WHERE kind='block_summary' AND due_world_time=%s",
            (next_end,),
        ) == [("applied", "这个时段结束了")]


async def test_second_bedtime_refreezes_only_remaining_episodes_after_first_applies(
    database_factory: DatabaseFactory,
) -> None:
    start = datetime(2026, 12, 4, 18, tzinfo=TZ)
    config = _fast((await database_factory(as_of=start)).config)
    [(bedtime, wake)] = await _rows(
        config,
        """
        SELECT start_at,end_at FROM public.schedule_blocks
        WHERE data->>'kind'='sleep' AND start_at > %s ORDER BY start_at LIMIT 1
        """,
        (start,),
    )
    delay = timedelta(hours=30)
    routes = dict(config.llm.routes)
    routes["consolidate"] = routes["consolidate"].model_copy(
        update={"deadline_seconds": delay.total_seconds() + 60},
    )
    config = config.model_copy(update={"llm": config.llm.model_copy(update={"routes": routes})})
    async with connect(config) as conn, conn.transaction():
        character = await (await conn.execute("SELECT id FROM public.characters")).fetchone()
        assert character is not None
        await record_episode_source(
            conn,
            character[0],
            effect_key="test:first-night",
            text="第一晚专属输入",
            occurred_at=start,
            audience=SELF_AUDIENCE,
            now=start,
        )
    await switch_mode(config, "normal")
    async with _running(
        config,
        digest=[_episode("第二晚新经历", at=wake)],
        consolidate=[
            FakeStep(
                _reply(episodes=[{"text": "第一晚整理输出", "occurred_at": bedtime.isoformat()}]),
                delay_seconds=delay.total_seconds(),
            ),
            *[_reply(episodes=[])] * 12,
        ],
        enable_embeddings=False,
    ) as (life, clock, provider):
        await clock.advance_to(wake + timedelta(minutes=2))
        [first] = _payloads(provider, "consolidate")
        [episode] = [row for row in first["episodes"] if row["text"] == "第一晚专属输入"]
        assert episode["occurred_at"] == start.isoformat()
        first_key = f"consolidate:{wake.astimezone(TZ).date()}"
        assert await _rows(
            config,
            "SELECT payload->>'triggered_at' FROM public.memory_jobs WHERE dedupe_key = %s",
            (first_key,),
        ) == [(bedtime.astimezone(TZ).isoformat(),)]
        life.submit(Inbound("小周", "这条在第一晚结束以后才到"))
        [(next_bedtime, next_wake)] = await _rows(
            config,
            """
            SELECT start_at,end_at FROM public.schedule_blocks
            WHERE data->>'kind'='sleep' AND start_at > %s ORDER BY start_at LIMIT 1
            """,
            (wake,),
        )
        next_wake_day = next_wake.astimezone(TZ).date()
        await clock.advance_to(next_bedtime + timedelta(minutes=1))
        assert _payloads(provider, "consolidate") == [first]
        assert await _rows(
            config, "SELECT dedupe_key,status FROM public.memory_jobs WHERE kind = 'consolidate'"
        ) == [(first_key, "running")]
        assert await _rows(
            config, "SELECT wake_day,triggered_at FROM public.pending_consolidations"
        ) == [(next_wake_day, next_bedtime)]
        assert await _rows(
            config,
            "SELECT text FROM public.memory_episodes WHERE text = '第二晚新经历' "
            "AND consolidated_at IS NULL",
        ) == [("第二晚新经历",)]

        await clock.advance_to(bedtime + delay + timedelta(minutes=2))
        later_inputs = _payloads(provider, "consolidate")[1:]
        assert later_inputs and all(
            payload["wake_day"] == str(next_wake_day) for payload in later_inputs
        )
        later_text = {row["text"] for payload in later_inputs for row in payload["episodes"]}
        assert "第二晚新经历" in later_text
        assert {"第一晚专属输入", "第一晚整理输出"}.isdisjoint(later_text)
        assert await _rows(
            config,
            """
            SELECT dedupe_key,status FROM public.memory_jobs
            WHERE kind = 'consolidate' ORDER BY dedupe_key
            """,
        ) == [(first_key, "applied"), (f"consolidate:{next_wake_day}", "applied")]
        assert await _rows(config, "SELECT wake_day FROM public.pending_consolidations") == []
        assert await _rows(
            config,
            """
            SELECT j.payload->>'text', j.status, e.embedding IS NULL
            FROM public.memory_jobs j JOIN public.memory_episodes e
              ON e.character_id = j.character_id AND e.episode_id = (j.payload->>'episode_id')::uuid
            WHERE j.kind='embed_backfill' AND e.text = ANY(%s)
            ORDER BY e.source_effect_key
            """,
            (["第一晚整理输出", "第二晚新经历"],),
        ) == [("第一晚整理输出", "queued", True), ("第二晚新经历", "queued", True)]

    async with _running(config) as (_, clock, _):
        await clock.advance(timedelta(seconds=1))
        assert await _rows(
            config,
            """
            SELECT j.payload->>'text', j.status, e.embedding IS NOT NULL
            FROM public.memory_jobs j JOIN public.memory_episodes e
              ON e.character_id = j.character_id AND e.episode_id = (j.payload->>'episode_id')::uuid
            WHERE j.kind='embed_backfill' AND e.text = ANY(%s)
            ORDER BY e.source_effect_key
            """,
            (["第一晚整理输出", "第二晚新经历"],),
        ) == [("第一晚整理输出", "applied", True), ("第二晚新经历", "applied", True)]


class _OtherEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.fingerprint = "fake:other-1024"

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await super().embed_documents([f"other:{text}" for text in texts])


@pytest.mark.parametrize("locked", [False, True], ids=["unpinned", "pinned"])
async def test_restart_fences_saved_vectors_before_applying_first_embedding(
    database_factory: DatabaseFactory, locked: bool
) -> None:
    config = _fast((await database_factory(as_of=_AT)).config)
    first = FakeEmbedder()
    second = _OtherEmbedder()
    body = "旧进程只保存结果，还没有提交第一条向量"
    [old_vector] = await first.embed_documents([body])
    [new_vector] = await second.embed_documents([body])
    assert old_vector != new_vector
    async with connect(config) as conn, conn.transaction():
        character = await (await conn.execute("SELECT id FROM public.characters")).fetchone()
        assert character is not None
        await record_episode_source(
            conn,
            character[0],
            effect_key="test:first-vector",
            text=body,
            occurred_at=_AT,
            audience=SELF_AUDIENCE,
            now=_AT,
        )
        saved = await (
            await conn.execute(
                """
                UPDATE public.memory_jobs SET status = 'done', attempt_count = 1, result = %s,
                    finished_world_time = %s
                WHERE kind = 'embed_backfill' AND payload ->> 'text' = %s RETURNING job_id
                """,
                (Jsonb({"embedding": old_vector, "fingerprint": first.fingerprint}), _AT, body),
            )
        ).fetchone()
        assert saved is not None
        if locked:
            await conn.execute(
                "UPDATE public.character_state SET embedding_fingerprint = %s",
                (second.fingerprint,),
            )
    await switch_mode(config, "normal")
    if locked:
        with pytest.raises(ConfigError, match="嵌入指纹不匹配"):
            async with _running(config, embedder=second) as (life, clock, _):
                await clock.advance(timedelta())
                assert life.handle.done()
    else:
        async with _running(config, embedder=second) as (_, clock, _):
            await clock.advance(timedelta(seconds=1))
    query = """
        SELECT e.embedding <=> %s::vector(1024), s.embedding_fingerprint,
               j.status, j.result->>'fingerprint'
        FROM public.memory_episodes e JOIN public.character_state s USING (character_id)
        JOIN public.memory_jobs j USING (character_id)
        WHERE e.source_effect_key = 'test:first-vector' AND j.job_id = %s
    """
    assert await _rows(config, query, (vector_literal(new_vector), saved[0])) == [
        (None, second.fingerprint, "done", first.fingerprint)
        if locked
        else (pytest.approx(0.0, abs=1e-6), second.fingerprint, "applied", second.fingerprint)
    ]
