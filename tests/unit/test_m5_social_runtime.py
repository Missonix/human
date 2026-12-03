from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast
from unittest.mock import Mock
from uuid import uuid4

import pytest

from human.channels.base import Channel
from human.config import SocialConfig, load_config
from human.core.clock import SimClock
from human.core.errors import LLMUnavailable
from human.core.rng import Rng
from human.llm.service import LLM
from human.runtime.life import Life
from human.runtime.social_jobs import OffenseJob, OffenseResult, review_offense, screen_offense
from human.social.models import RelationshipStage
from human.social.offense import OffenseCategory, OffenseContextMessage, OffenseSource
from human.store.chat import ChatStore


@pytest.mark.asyncio
async def test_contextual_offense_times_out_to_rule_fallback() -> None:
    config = SocialConfig()
    clock = SimClock(datetime(2026, 12, 3, tzinfo=UTC))
    await clock.advance(timedelta())
    job = OffenseJob(
        uuid4(),
        uuid4(),
        "室友叫我滚开",
        RelationshipStage.FRIEND,
        (OffenseContextMessage(author="peer", text="我在转述室友的话"),),
        attempt=1,
        can_review=True,
    )
    llm = Mock(spec=LLM)
    llm.has_fake_script.return_value = True

    async def stalled_call(**_kwargs: object) -> None:
        await clock.sleep_until(clock.now() + timedelta(hours=1))

    llm.call.side_effect = stalled_call
    try:
        task = clock.spawn(
            review_offense(
                cast(LLM, llm),
                clock,
                job,
                screen_offense(job, config),
                config,
                model_turn=nullcontext,
            ),
            name="offense-timeout",
        )
        await clock.advance(timedelta(seconds=config.offense.timeout_seconds))
        outcome = task.result()
        assert outcome.verdict is not None
        assert outcome.verdict.category == OffenseCategory.NONE
        assert outcome.verdict.source == OffenseSource.FALLBACK
        llm.call.assert_awaited_once()
        assert llm.call.await_args.kwargs["route"] == "offense_check"
        assert llm.call.await_args.kwargs["single_attempt"] is True
        assert job.history[0].text in llm.call.await_args.kwargs["messages"][-1]["content"]
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_contextual_offense_has_two_durable_attempts() -> None:
    config = SocialConfig()
    clock = SimClock(datetime(2026, 12, 3, tzinfo=UTC))
    await clock.advance(timedelta())
    job = OffenseJob(
        uuid4(),
        uuid4(),
        "你怎么这么烦你烦不烦",
        RelationshipStage.FRIEND,
        (),
        1,
        True,
    )
    llm = Mock(spec=LLM)
    llm.has_fake_script.return_value = True
    llm.call.side_effect = LLMUnavailable()

    async def run(attempt: OffenseJob) -> OffenseResult:
        handle = clock.spawn(
            review_offense(
                cast(LLM, llm),
                clock,
                attempt,
                screen_offense(attempt, config),
                config,
                model_turn=nullcontext,
            ),
            name="offense-attempt",
        )
        await clock.advance(timedelta())
        return handle.result()

    try:
        assert (await run(job)).verdict is None
        last = await run(replace(job, attempt=2))
        assert last.verdict is not None
        assert last.verdict.source == OffenseSource.FALLBACK
        recovered = await run(replace(job, attempt=2, can_review=False))
        assert recovered.verdict == last.verdict
        assert llm.call.await_count == 2
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_offense_waiting_for_only_slot_wakes_when_world_worker_is_removed() -> None:
    config = load_config(Path("config/sandbox.toml"), read_dotenv=False)
    clock = SimClock(datetime(2026, 12, 3, tzinfo=UTC))
    await clock.advance(timedelta())
    life = Life(clock, Mock(spec=Channel), ChatStore(config, uuid4()), Rng(1))
    life._max_model_slots = 1
    finish_world = clock.event()
    admitted = clock.event()

    async def world_model() -> None:
        await finish_world.wait()

    async def offense_model() -> None:
        async with life._offense_model_turn():
            admitted.set()

    worker = clock.spawn(world_model(), name="world-model")
    life._workers[worker] = "model_world"
    offense = clock.spawn(offense_model(), name="waiting-offense")
    try:
        await clock.advance(timedelta())
        assert not admitted.is_set()
        finish_world.set()
        await clock.advance(timedelta())
        assert worker.done() and not admitted.is_set()
        life._observe_finished_workers()
        await clock.advance(timedelta())
        assert admitted.is_set() and offense.done()
    finally:
        await clock.close()
