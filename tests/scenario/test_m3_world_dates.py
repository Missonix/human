from datetime import datetime, timedelta

import pytest
from conftest import DatabaseFactory

from human.channels.cli_sim import CliSim
from human.config import DurationRange
from human.core.clock import TZ, Clock, SimClock
from human.llm.provider import FakeProvider, Request, Response
from human.mind.chat import ChatOutput, MessageDraft
from human.runtime.life import start_runtime, switch_mode
from human.store.chat import Inbound
from human.store.db import connect

pytestmark = pytest.mark.asyncio

_QUESTION = "六级考了几次，最近怎么样？"
_BEFORE = "考过两次六级，第三次还没考"
_AFTER = "考过三次六级了，成绩还没出来"
_RETURNED = "刚返校，现在大四下学期"
_THREE = "我已经考过三次六级了"


class _WorldAnswerer(FakeProvider):
    async def complete(self, request: Request) -> Response:
        if (request.route, request.purpose) != ("chat", "chat"):
            return await super().complete(request)
        self.requests.append(request)
        context = request.messages[1]["content"]
        assert isinstance(context, str)
        if "确认六级次数" in context:
            reply = _THREE
        elif _QUESTION not in context:
            reply = "我在听"
        elif "现在是大四下学期" in context and "你已返校" in context:
            reply = _RETURNED
        elif "你已经考过三次六级了" in context and "第三次的成绩还没出来" in context:
            reply = _AFTER
        elif "你考过两次六级" in context and "12 月 12 日第三次考" in context:
            reply = _BEFORE
        else:
            pytest.fail(f"模型没有从当前世界快照收到可用的事实：{context}")
        output = ChatOutput(
            reply="now",
            inner_thought="按实际近况回答",
            messages=[MessageDraft(key="a", text=reply)],
        )
        return Response(output.model_dump_json(), "stop")


@pytest.mark.parametrize(
    ("day", "reply", "stages"),
    [
        (
            "2026-12-10",
            _BEFORE,
            ("preparing", "testing_accepted", "submitted", "on_campus", "preparing"),
        ),
        (
            "2026-12-13",
            _AFTER,
            ("exam_completed", "testing_accepted", "submitted", "on_campus", "preparing"),
        ),
        (
            "2027-02-21",
            _RETURNED,
            (
                "exam_completed",
                "testing_accepted",
                "submitted",
                "returned_to_campus",
                "exam_completed",
            ),
        ),
    ],
)
async def test_independent_as_of_database_answers_from_actual_committed_facts(
    database_factory: DatabaseFactory, day: str, reply: str, stages: tuple[str, ...]
) -> None:
    cutoff = datetime.fromisoformat(f"{day}T08:00").replace(tzinfo=TZ)
    database = await database_factory(as_of=cutoff)
    zero = DurationRange(minimum=0, maximum=0)
    runtime = database.config.runtime.model_copy(
        update={
            "class_glance_seconds": zero,
            "free_glance_seconds": zero,
            "read_quiet_seconds": 0,
            "thinking_seconds": DurationRange(minimum=180, maximum=180),
            "typing_jitter_seconds": 0,
        }
    )
    config = database.config.model_copy(
        update={
            "runtime": runtime,
            "clock": database.config.clock.model_copy(update={"start": cutoff + timedelta(days=2)}),
        }
    )
    await switch_mode(config, "normal")
    model: _WorldAnswerer | None = None

    def provider_factory(clock: Clock) -> _WorldAnswerer:
        nonlocal model
        model = _WorldAnswerer(clock)
        return model

    life = await start_runtime(config, provider_factory=provider_factory)
    try:
        assert life.clock.now() == cutoff and cutoff != config.clock.start
        assert isinstance(life.clock, SimClock) and isinstance(life.channel, CliSim)
        life.submit(Inbound(peer_name="小周", content=_QUESTION, channel_seq=1))
        await life.clock.advance_to(cutoff.replace(hour=11))
        assert [a.content for a in life.channel.drain_activity() if a.kind == "message"] == [reply]
        async with connect(config) as conn:
            storylines = await (
                await conn.execute(
                    """
                    SELECT DISTINCT ON (storyline_key) storyline_key, data->>'stage', data->>'statement'
                    FROM public.world_storylines WHERE effective_at <= %s
                    ORDER BY storyline_key, effective_at DESC
                    """,
                    (cutoff,),
                )
            ).fetchall()
        assert tuple(key for key, _, _ in storylines) == (
            "cet6",
            "offer_decision",
            "thesis_proposal",
            "winter_home",
            "xiaoyu_kaoyan",
        )
        assert tuple(stage for _, stage, _ in storylines) == stages
        assert model is not None
        (first_request,) = [request for request in model.requests if request.route == "chat"]
        context = first_request.messages[1]["content"]
        assert isinstance(context, str)
        assert all(statement in context for _, _, statement in storylines)

        if reply == _RETURNED:
            return

        # Exercise the send-time guard independently of the earlier thought-result validation.
        life.submit(Inbound(peer_name="小赵", content="在吗", channel_seq=1))
        await life.clock.advance(timedelta(seconds=30))
        async with connect(config) as conn:
            pending = await (
                await conn.execute(
                    "UPDATE public.outbox SET content = %s WHERE status = 'planned' RETURNING outbox_id",
                    (_THREE,),
                )
            ).fetchall()
        assert len(pending) == 1
        await life.clock.advance(timedelta(minutes=5))
        delivered = [a.content for a in life.channel.drain_activity() if a.kind == "message"]
        assert delivered == ([] if reply == _BEFORE else [_THREE])
        async with connect(config) as conn:
            assert await (
                await conn.execute(
                    "SELECT status FROM public.outbox WHERE outbox_id = %s", pending[0]
                )
            ).fetchone() == (("cancelled",) if reply == _BEFORE else ("sent",))
            conflicts = await (
                await conn.execute(
                    """
                    SELECT payload->>'outbox_id', payload->>'thought_id', payload->'fact_keys'
                    FROM public.domain_events WHERE event_type = 'life.key_fact_conflict'
                    """
                )
            ).fetchall()
            assert conflicts == (
                [(str(pending[0][0]), None, ["cet6_attempts"])] if reply == _BEFORE else []
            )

        if reply == _BEFORE:
            life.submit(Inbound(peer_name="小吴", content="确认六级次数", channel_seq=1))
            await life.clock.advance(timedelta(minutes=5))
            assert not [a for a in life.channel.drain_activity() if a.kind == "message"]
            async with connect(config) as conn:
                rejected = await (
                    await conn.execute(
                        """
                        SELECT payload->>'outbox_id', payload->'fact_keys' FROM public.domain_events
                        WHERE event_type = 'life.key_fact_conflict' AND payload->>'thought_id' IS NOT NULL
                        """
                    )
                ).fetchall()
            assert rejected == [(None, ["cet6_attempts"])]
    finally:
        await life.stop()
