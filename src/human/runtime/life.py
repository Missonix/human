"""Private-chat life process and its single mailbox participant."""

from collections import deque
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from importlib.util import find_spec
from typing import Literal, cast
from uuid import UUID

from httpx import MockTransport

from human.channels.base import (
    AudienceChangedRejected,
    Channel,
    Conversation,
    KeyFactChangedRejected,
    RomanticExclusivityRejected,
    SendFailed,
    SendUncertain,
)
from human.channels.cli_sim import CliSim
from human.config import Config
from human.core.clock import (
    Clock,
    ClockEvent,
    ClockQueue,
    RealClock,
    SimClock,
    TaskCancelled,
    TaskHandle,
)
from human.core.environment import ClockMode, Environment
from human.core.errors import ConfigError, EmbeddingFailure, LifeProgressChanged, LLMFailure
from human.core.events import EventType
from human.core.rng import Rng
from human.llm.embedder import Embedder, LocalOnnxEmbedder, run_embedding
from human.llm.provider import Message, Provider
from human.llm.service import LLM
from human.memory.models import AudiencePolicy
from human.memory.privacy import intersect_audiences, is_visible_to
from human.memory.tokenizer import ChineseTokenizer
from human.mind.chat import PromiseSnapshot, build_chat_prompt, chat_output_for, supports_m4
from human.persona import CharacterVoice
from human.promises.store import list_due
from human.runtime.memory_jobs import run_memory_job
from human.runtime.social_jobs import (
    OffenseJob,
    OffenseResult,
    apply_offense_result,
    dispatch_social_alarm,
    review_offense,
    screen_offense,
    take_offense_job,
)
from human.runtime.world_jobs import (
    Perception,
    open_perception,
    run_world_job,
    world_job_uses_model,
)
from human.social.offense import RuleOffenseCheck, resolve_offense_verdict
from human.store import memory, memory_guards, memory_jobs, social, world
from human.store.chat import (
    ChatStore,
    ChatTransaction,
    Inbound,
    Mail,
    Mode,
    Thought,
    ThoughtInput,
    complete_thought,
    deliver_read_receipt,
    discard_thought,
    next_work,
    prepare_thought,
    process_promise_due,
    queue_retry,
    read_character,
    read_inbound,
    read_recovery_times,
    reset_thoughts,
    restricted_source,
    room_audience,
    save_inbound,
    start_thought,
    visible_stickers,
)
from human.store.chat_outbox import (
    Delivery,
    begin_send,
    confirm_sent,
    fail_send,
    finish_reconcile,
    mark_reconcile_unmatched,
    matching_receipt,
    prepare_reconcile,
    process_thought_done,
    recover_outbox,
    reject_romantic_delivery,
)
from human.world.fast_forward import check_world_gap


@dataclass(frozen=True, slots=True)
class Stop:
    progress_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class TimeJump:
    target: datetime


@dataclass(frozen=True, slots=True)
class ModeChange:
    mode: Mode


@dataclass(frozen=True, slots=True)
class ReadReceipt:
    item: Mail
    conversation: Conversation


@dataclass(frozen=True, slots=True)
class Reconciliation:
    entry_id: UUID


@dataclass(frozen=True, slots=True)
class ThoughtRequest:
    intent: Thought
    prompt: list[Message]
    promises: PromiseSnapshot
    snapshot: dict[str, object]


type Input = Inbound | Stop | TimeJump | ModeChange
type Hook = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class ThoughtLookup:
    inputs: ThoughtInput
    query_text: str
    query_texts: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LookupResult:
    lookup: ThoughtLookup
    embeddings: list[list[float]]


type MailboxAction = (
    ThoughtRequest
    | ThoughtLookup
    | Delivery
    | ReadReceipt
    | Reconciliation
    | world.WorldJob
    | memory_jobs.MemoryWork
    | OffenseJob
)
type WorkerKind = Literal[
    "thought", "lookup", "model_world", "local_world", "memory_model", "memory_local", "offense"
]


@dataclass(frozen=True, slots=True)
class MailboxStep:
    action: MailboxAction | None = None
    after_commit_hook: str | None = None
    idle: bool = False
    next_due: datetime | None = None
    admit_memory_call: bool = False


@dataclass(slots=True)
class _SimStartup:
    aligned: ClockEvent
    auto_align: bool
    floor: datetime | None = None


@dataclass
class Life:
    clock: Clock
    channel: Channel
    store: ChatStore
    rng: Rng
    hook: Hook | None = None
    embedder: Embedder | None = None
    voice: CharacterVoice = field(init=False)
    handle: TaskHandle[None] = field(init=False)

    def __post_init__(self) -> None:
        self.voice = self.store.config.character_pack.voice
        self._inputs: deque[Input] = deque()
        self._wake: ClockQueue[None] = self.clock.queue()
        self._max_model_slots = self.store.config.llm.provider.max_concurrency
        self._workers: dict[TaskHandle[None], WorkerKind] = {}
        self._lookups: deque[LookupResult] = deque()
        self._offense_results: deque[OffenseResult] = deque()
        self._memory_requests: deque[ClockEvent] = deque()
        self._active_memory_calls = 0
        self._active_world_model_calls = 0
        self._active_offense_calls = 0
        self._model_slot_released = self.clock.event()
        self._tokenizer = ChineseTokenizer()

    def submit(self, item: Input) -> None:
        self._inputs.append(item)
        self.wake()

    def wake(self) -> None:
        self._wake.put(None)

    async def stop(self, *, progress_at: datetime | None = None) -> None:
        try:
            if not self.handle.done():
                self.submit(Stop(progress_at))
            if isinstance(self.clock, SimClock):
                while not self.handle.done():
                    await self.clock.advance(timedelta(seconds=1))
                self.handle.result()
            else:
                await self.handle.join()
        finally:
            await self.clock.close()

    def _check(self, point: str) -> None:
        if self.hook is not None:
            self.hook(point)

    async def _run(
        self,
        provider: Provider | None,
        weather_transport: MockTransport | None,
        feed_transport: MockTransport | None,
        sim_startup: _SimStartup | None,
    ) -> None:
        llm = await LLM.open(self.store.config, self.clock, rng=self.rng, provider=provider)
        try:
            if sim_startup is not None:
                async with self.store.transaction(self.clock, "复核模拟启动时间") as tx:
                    if self.embedder is not None:
                        await memory.check_embedder(tx, self.embedder)
                    floor, _ = await read_recovery_times(tx.conn, tx.character_id)
                    if tx.now < floor and not sim_startup.auto_align:
                        raise LifeProgressChanged()
                    sim_startup.floor = floor
                # Keep the runner lock while the clock driver aligns to the durable floor.
                await sim_startup.aligned.wait()
            async with open_perception(
                self.store.config,
                self.clock,
                weather_transport=weather_transport,
                feed_transport=feed_transport,
            ) as perception:
                try:
                    await self._recover()
                    await self._loop(llm, perception)
                finally:
                    await self._drain_workers()
        finally:
            await llm.close()

    async def _recover(self) -> None:
        async with self.store.transaction(self.clock, "恢复私聊") as tx:
            floor, progress = await read_recovery_times(tx.conn, tx.character_id)
            if tx.now < floor:
                raise LifeProgressChanged()
            check_world_gap(progress, tx.now)
            compatible = await world.check_world_version(
                tx.conn, tx.character_id, tx.config.character_pack, tx.now
            )
            if compatible:
                if self.embedder is not None:
                    await memory.check_embedder(tx, self.embedder)
                await memory_jobs.recover_memory_jobs(
                    tx, embedding_fingerprint=self._embedding_fingerprint
                )
                await world.recover_jobs(
                    tx.conn, tx.character_id, tx.now, pack=tx.config.character_pack
                )
                await social.recover_social(tx)
                await reset_thoughts(tx)
                unresolved = await recover_outbox(tx)
                await tx.advance_progress()
        if not compatible:
            raise ConfigError("库内世界规则或角色数据版本与当前程序不一致。")
        for entry_id in unresolved:
            await self._reconcile(entry_id)
        async with self.store.transaction(self.clock, "复核恢复后的到期约定") as tx:
            if tx.mode == "normal":
                rooms = await (
                    await tx.conn.execute(
                        """
                        SELECT DISTINCT conversation_id FROM public.promises
                        WHERE character_id = %s AND status = 'pending' AND due_world_time <= %s
                        """,
                        (tx.character_id, tx.now),
                    )
                ).fetchall()
                for (room_id,) in rooms:
                    await list_due(tx, room_id)

    async def _drain_workers(self) -> None:
        for handle in self._workers:
            if not handle.done():
                handle.cancel()
        failures: list[Exception] = []
        for handle in self._workers:
            try:
                await handle.join()
            except TaskCancelled:
                pass
            except Exception as error:
                failures.append(error)
        if failures:
            raise ExceptionGroup("生命后台任务异常", failures)

    async def _loop(self, llm: LLM, perception: Perception) -> None:
        config = self.store.config.runtime
        idle = (
            config.sim_idle_seconds
            if isinstance(self.clock, SimClock)
            else config.real_idle_seconds
        )
        while True:
            if await self._handle_inputs():
                return
            self._observe_finished_workers()
            step = await self._step()
            if step.after_commit_hook is not None:
                self._check(step.after_commit_hook)
            action = step.action
            if isinstance(action, ThoughtLookup):
                worker = self.clock.spawn(
                    self._lookup(action), name=f"lookup-{action.inputs.thought.id}"
                )
                self._workers[worker] = "lookup"
            elif isinstance(action, ThoughtRequest):
                worker = self.clock.spawn(
                    self._think(llm, action), name=f"think-{action.intent.id}"
                )
                self._workers[worker] = "thought"
            elif isinstance(action, world.WorldJob):
                allow_model = not (
                    action.kind in ("schedule", "block_summary")
                    and self._active_memory_calls + self._active_offense_calls > 0
                    and not self._model_slot_available()
                )
                uses_model = allow_model and world_job_uses_model(llm, action, perception)
                worker = self.clock.spawn(
                    self._run_world_job(
                        llm, action, perception, allow_model=allow_model, uses_model=uses_model
                    ),
                    name=f"world-{action.job_id}",
                )
                self._workers[worker] = "model_world" if uses_model else "local_world"
            elif isinstance(action, memory_jobs.MemoryWork):
                worker = self.clock.spawn(
                    self._run_memory_job(llm, action), name=f"memory-{action.job.job_id}"
                )
                self._workers[worker] = (
                    "memory_local" if action.job.kind == "embed_backfill" else "memory_model"
                )
            elif isinstance(action, OffenseJob):
                rule = screen_offense(action, config.social)
                if rule.requires_model:
                    worker = self.clock.spawn(
                        self._review_offense(llm, action, rule), name=f"offense-{action.id}"
                    )
                    self._workers[worker] = "offense"
                else:
                    self._offense_results.append(
                        OffenseResult(action, resolve_offense_verdict(rule))
                    )
            elif isinstance(action, Delivery):
                await self._send(action)
            elif isinstance(action, ReadReceipt):
                await self._mark_read(action)
            elif isinstance(action, Reconciliation):
                await self._reconcile(action.entry_id)
            if step.admit_memory_call and self._memory_requests and not self._inputs:
                request = self._memory_requests.popleft()
                self._active_memory_calls += 1
                request.set()
                continue
            if step.idle:
                deadline = self.clock.now() + timedelta(seconds=idle)
                if step.next_due is not None:
                    deadline = min(deadline, step.next_due)
                try:
                    async with self.clock.timeout_at(deadline):
                        await self._wake.get()
                except TimeoutError:
                    pass

    def _observe_finished_workers(self) -> None:
        for handle in tuple(self._workers):
            if handle.done():
                if self._workers.pop(handle) in ("thought", "model_world"):
                    self._notify_model_slot_released()
                handle.result()

    def _notify_model_slot_released(self) -> None:
        released = self._model_slot_released
        self._model_slot_released = self.clock.event()
        released.set()

    @property
    def _embedding_fingerprint(self) -> str | None:
        return self.embedder.fingerprint if self.embedder is not None else None

    def _thought_slot_available(self) -> bool:
        active = sum(kind in ("thought", "lookup") for kind in self._workers.values())
        return active + len(self._lookups) < 3 and self._model_slot_available()

    def _model_slot_available(self) -> bool:
        return self._foreground_model_count() + self._active_memory_calls < self._max_model_slots

    def _foreground_model_count(self) -> int:
        return self._active_offense_calls + sum(
            kind in ("thought", "model_world") for kind in self._workers.values()
        )

    @asynccontextmanager
    async def _offense_model_turn(self) -> AsyncIterator[None]:
        # One contextual check can be in the provider while other rooms continue.
        while self._active_offense_calls or not self._model_slot_available():
            await self._model_slot_released.wait()
        self._active_offense_calls += 1
        try:
            yield
        finally:
            self._active_offense_calls -= 1
            self._notify_model_slot_released()

    async def _review_offense(self, llm: LLM, job: OffenseJob, rule: RuleOffenseCheck) -> None:
        self._offense_results.append(
            await review_offense(
                llm,
                self.clock,
                job,
                rule,
                self.store.config.runtime.social,
                model_turn=self._offense_model_turn,
            )
        )
        self.wake()

    async def _foreground_thought_pending(self, tx: ChatTransaction) -> bool:
        if self._lookups or "lookup" in self._workers.values():
            return True
        row = await (
            await tx.conn.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM public.thoughts
                    WHERE character_id = %s AND status IN ('queued', 'waiting_world')
                )
                """,
                (tx.character_id,),
            )
        ).fetchone()
        assert row is not None
        return bool(row[0])

    @asynccontextmanager
    async def _memory_model_turn(self) -> AsyncIterator[None]:
        # The actor admits a background model call only after ready foreground work.
        # LLM still owns and releases the shared provider semaphore per call.
        request = self.clock.event()
        self._memory_requests.append(request)
        self.wake()
        try:
            await request.wait()
            yield
        finally:
            if request.is_set():
                self._active_memory_calls -= 1
                self._notify_model_slot_released()
            else:
                self._memory_requests.remove(request)
            self.wake()

    async def _run_memory_job(self, llm: LLM, job: memory_jobs.MemoryWork) -> None:
        failure = None
        try:
            result = await run_memory_job(
                llm, self.embedder, job, model_turn=self._memory_model_turn
            )
        except (LLMFailure, EmbeddingFailure, ValueError) as error:
            result = None
            failure = type(error).__name__
        async with self.store.transaction(self.clock, "保存记忆作业结果") as tx:
            await memory_jobs.finish_memory_job(tx, job, result, error=failure)
            self._check("before_memory_job_save")
        self._check("memory_job_saved")
        self.wake()

    async def _run_world_job(
        self,
        llm: LLM,
        job: world.WorldJob,
        perception: Perception,
        *,
        allow_model: bool,
        uses_model: bool,
    ) -> None:
        # Wait outside the LLM so its deadline does not run behind the active memory bucket.
        if uses_model:
            while self._active_memory_calls + self._active_offense_calls > 0 and (
                self._active_world_model_calls
                + sum(kind == "thought" for kind in self._workers.values())
                + self._active_memory_calls
                + self._active_offense_calls
                >= self._max_model_slots
            ):
                await self._model_slot_released.wait()
            self._active_world_model_calls += 1
        try:
            result = await run_world_job(
                llm, self.store.config, job, perception, allow_model=allow_model
            )
        finally:
            if uses_model:
                self._active_world_model_calls -= 1
        async with self.store.transaction(self.clock, "保存世界作业结果") as tx:
            await world.finish_world_job(tx.conn, job.job_id, result, tx.now)
            self._check("before_world_result_commit")
        self._check("after_world_result_commit")
        self.wake()

    async def _handle_inputs(self) -> bool:
        while self._inputs:
            item = self._inputs.popleft()
            async with self.store.transaction(self.clock, "处理私聊输入") as tx:
                if isinstance(item, Inbound):
                    inserted = await save_inbound(tx, item, self.rng.stream("read-glance"))
                elif isinstance(item, ModeChange):
                    await tx.change_mode(item.mode, self.rng.stream("mode-read-glance"))
                elif isinstance(item, TimeJump):
                    await tx.advance_progress(item.target)
                else:
                    await tx.advance_progress(item.progress_at)
                    return True
            if isinstance(item, Inbound) and inserted:
                self._check("after_inbound")
        return False

    async def _step(self) -> MailboxStep:
        async with self.store.transaction(self.clock, "处理一件信箱事项") as tx:
            pack = tx.config.character_pack
            progress = await world.world_progress(tx.conn, tx.character_id)
            assert progress is not None
            # Checking on each iteration covers a clock jump while the process remains alive.
            if tx.now > progress:
                check_world_gap(progress, tx.now)
            if self._offense_results:
                await apply_offense_result(tx, self._offense_results.popleft())
                return MailboxStep(after_commit_hook="after_offense_apply")
            social_config = tx.config.runtime.social
            if await world.apply_world_job(
                tx.conn, tx.character_id, pack, tx.now, social_config=social_config
            ):
                self._check("before_world_apply_commit")
                return MailboxStep(after_commit_hook="after_world_apply_commit")
            next_world = None
            current = None
            if tx.mode != "paused":
                if await world.dispatch_world_alarm(
                    tx.conn, tx.character_id, pack, tx.now, social_config=social_config
                ):
                    self._check("before_world_alarm_commit")
                    return MailboxStep(after_commit_hook="after_world_alarm_commit")
                job = await world.claim_world_job(tx.conn, tx.character_id, tx.now, pack=pack)
                if job is not None:
                    return MailboxStep(action=job, after_commit_hook="after_world_job_claim")
                next_world = await world.next_world_due(tx.conn, tx.character_id)
                if tx.mode == "normal":
                    current = await world.active_schedule_block(tx.conn, tx.character_id, tx.now)
            await world.update_world_progress(tx.conn, tx.character_id, tx.now)
            if tx.mode == "normal":
                offense = await take_offense_job(tx)
                if offense is not None:
                    return MailboxStep(action=offense, after_commit_hook="after_offense_claim")
                alarm = await social.take_social_alarm(tx, include_proactive=False)
                if alarm is not None:
                    await dispatch_social_alarm(tx, alarm, current)
                    return MailboxStep(after_commit_hook="after_social_alarm_apply")
            work = await next_work(
                tx,
                world_ready=current is not None and not current.provisional,
                thought_slot_available=self._thought_slot_available(),
            )
            if self._lookups and (work is None or work.due > tx.now or work.kind == "thought"):
                if tx.mode != "normal" or self._model_slot_available():
                    result = self._lookups.popleft()
                    return MailboxStep(
                        action=await self._finish_thought_lookup(tx, result, current)
                    )
            if work is None or work.due > tx.now:
                next_social = None
                if tx.mode == "normal":
                    alarm = await social.take_social_alarm(tx)
                    if alarm is not None:
                        await dispatch_social_alarm(tx, alarm, current)
                        return MailboxStep(after_commit_hook="after_social_alarm_apply")
                    next_social = await social.next_social_due(tx)
                if tx.mode == "normal" and await memory_jobs.apply_memory_job(
                    tx,
                    embedding_fingerprint=self._embedding_fingerprint,
                    before_apply=lambda: self._check("before_memory_job_apply"),
                ):
                    return MailboxStep(after_commit_hook="memory_job_applied")
                memory_due = None
                can_dispatch_memory = (
                    tx.mode == "normal"
                    and self._model_slot_available()
                    and not await self._foreground_thought_pending(tx)
                )
                if can_dispatch_memory and (
                    sum(kind == "memory_model" for kind in self._workers.values())
                    < self._max_model_slots
                ):
                    enable_backfill = (
                        self.embedder is not None and "memory_local" not in self._workers.values()
                    )
                    memory_work = await memory_jobs.claim_memory_job(
                        tx, enable_backfill=enable_backfill
                    )
                    if memory_work is not None:
                        return MailboxStep(action=memory_work)
                    memory_due = await memory_jobs.next_memory_due(
                        tx, enable_backfill=enable_backfill
                    )
                deadlines = [
                    due
                    for due in (next_world, work.due if work else None, memory_due, next_social)
                    if due is not None
                ]
                return MailboxStep(
                    idle=True,
                    next_due=min(deadlines, default=None),
                    admit_memory_call=can_dispatch_memory,
                )
            if work.kind == "thought":
                assert current is not None and not current.provisional
                inputs = await start_thought(tx, work.id, mark_running=False)
                if inputs.room.version != inputs.thought.version:
                    await discard_thought(tx, inputs.thought, inputs.room, retry_ordinary=False)
                    return MailboxStep()
                if not world.schedule_block_view(
                    current, inputs.room.kind, inputs.members
                ).redacted and await world.queue_elaboration(
                    tx.conn, tx.character_id, work.id, current, tx.now
                ):
                    return MailboxStep()
                query = self._query_text(inputs)
                if self.embedder is not None and query:
                    await tx.conn.execute(
                        "UPDATE public.thoughts SET status = 'running' WHERE thought_id = %s",
                        (inputs.thought.id,),
                    )
                    await tx.advance_progress()
                    return MailboxStep(
                        action=ThoughtLookup(inputs, query, self._query_texts(inputs, query))
                    )
                return MailboxStep(action=await self._prepare_thought(tx, inputs, current, query))
            if work.kind == "outbox":
                return MailboxStep(action=await begin_send(tx, work.id))

            item = await tx.mail(work.id)
            if item.kind == "read":
                read = await read_inbound(tx, item, rng=self.rng.stream("read-glance"))
                return MailboxStep(after_commit_hook="after_read" if read else None)
            if item.kind == "read_receipt":
                room = await tx.room(item.conversation_id)
                if int(item.ref) <= room.read_receipt:
                    await tx.finish_mail(item)
                    return MailboxStep()
                return MailboxStep(action=ReadReceipt(item, room.channel))
            if item.kind == "reconcile":
                return MailboxStep(action=Reconciliation(UUID(item.ref)))
            if item.kind == "promise_due":
                queued = await process_promise_due(tx, item)
                return MailboxStep(after_commit_hook="after_promise_due" if queued else None)
            if item.kind == "thought_done":
                claimed = await process_thought_done(tx, item, self.rng)
                self._check("before_thought_done_commit")
                return MailboxStep(after_commit_hook="after_promise_claim" if claimed else None)
            await queue_retry(tx, item)
            return MailboxStep()

    @staticmethod
    def _trigger_texts(inputs: ThoughtInput) -> tuple[str, ...]:
        trigger_ids = frozenset(inputs.trigger_inbound_message_ids)
        texts = tuple(
            line.text
            for message_id, line in zip(inputs.message_ids, inputs.history, strict=False)
            if line.inbound_seq is not None and message_id in trigger_ids
        )
        return texts or next(
            ((line.text,) for line in reversed(inputs.history) if line.inbound_seq is not None), ()
        )

    @classmethod
    def _query_text(cls, inputs: ThoughtInput) -> str:
        return "\n".join(cls._trigger_texts(inputs))

    @classmethod
    def _query_texts(cls, inputs: ThoughtInput, query_text: str) -> tuple[str, ...]:
        recent = tuple(
            dict.fromkeys(text for text in reversed(cls._trigger_texts(inputs)) if text.strip())
        )
        return recent[:4][::-1] or (query_text,)

    async def _lookup(self, lookup: ThoughtLookup) -> None:
        assert self.embedder is not None
        try:
            embeddings = await run_embedding(self.embedder.embed_queries, list(lookup.query_texts))
            if len(embeddings) != len(lookup.query_texts):
                raise EmbeddingFailure()
        except EmbeddingFailure:
            embeddings = []
        self._lookups.append(LookupResult(lookup, embeddings))
        self.wake()

    async def _finish_thought_lookup(
        self,
        tx: ChatTransaction,
        result: LookupResult,
        current: world.ActiveBlock | None,
    ) -> ThoughtRequest | None:
        lookup = result.lookup
        inputs = await start_thought(tx, lookup.inputs.thought.id, mark_running=False)
        if inputs.thought.status != "running":
            return None
        if (
            tx.mode != "normal"
            or (inputs.thought.result or {}).get("was_paused")
            or inputs.room.version != inputs.thought.version
            or inputs.room.version != lookup.inputs.room.version
            or inputs.members != lookup.inputs.members
            or inputs.message_ids != lookup.inputs.message_ids
            or self._query_text(inputs) != lookup.query_text
            or self._query_texts(inputs, lookup.query_text) != lookup.query_texts
        ):
            await discard_thought(tx, inputs.thought, inputs.room)
            return None
        if current is None or current.provisional:
            await tx.conn.execute(
                "UPDATE public.thoughts SET status = 'queued' WHERE thought_id = %s",
                (inputs.thought.id,),
            )
            return None
        if not result.embeddings:
            await tx.event(EventType.EMBEDDING_QUERY_FAILED, thought_id=str(inputs.thought.id))
        return await self._prepare_thought(
            tx,
            inputs,
            current,
            lookup.query_text,
            result.embeddings[0] if result.embeddings else None,
            extra_embeddings=result.embeddings[1:],
        )

    async def _prepare_thought(
        self,
        tx: ChatTransaction,
        inputs: ThoughtInput,
        current: world.ActiveBlock,
        query_text: str,
        embedding: list[float] | None = None,
        *,
        extra_embeddings: Sequence[Sequence[float]] = (),
    ) -> ThoughtRequest | None:
        intent = inputs.thought
        if inputs.room.version != intent.version or not is_visible_to(
            inputs.audience, inputs.room.kind, inputs.members
        ):
            await discard_thought(tx, intent, inputs.room, retry_ordinary=False)
            return None
        await tx.conn.execute(
            "UPDATE public.thoughts SET status = 'running' WHERE thought_id = %s", (intent.id,)
        )
        await tx.advance_progress()
        view = world.schedule_block_view(current, inputs.room.kind, inputs.members)
        activity = view.block.title.removeprefix("在")
        prepared = await prepare_thought(tx, inputs, activity)
        if prepared is None:
            return None
        promises, snapshot = prepared
        scoped_text: list[tuple[str, AudiencePolicy]] = []
        context = await world.chat_world_context(
            tx.conn,
            tx.character_id,
            tx.config.character_pack,
            tx.now,
            active=view,
            scene=inputs.room.kind,
            members=inputs.members,
            restricted=scoped_text,
        )
        triggers = await memory_guards.inbound_triggers(
            tx, inputs.room.id, inputs.trigger_inbound_message_ids
        )
        recalled = await memory.retrieve_context(
            tx,
            inputs.room.id,
            inputs.room.kind,
            inputs.members,
            query_text,
            self._tokenizer,
            embedding=embedding,
            extra_embeddings=extra_embeddings,
            fingerprint=self._embedding_fingerprint,
        )
        stickers = await visible_stickers(tx, inputs.room.kind, inputs.members)
        disclosures = await memory_guards.disclosure_prompt(tx, inputs.room, triggers)
        conversation_audience = room_audience(inputs.room.kind, inputs.members)
        scoped_text.extend(
            (text, conversation_audience)
            for promise in (*promises.active_promises, *promises.due_promises)
            for text in (promise.topic, promise.when_text)
        )
        scoped_text.append((inputs.peer_name, conversation_audience))
        if disclosures:
            scoped_text.append((disclosures, conversation_audience))
        sources = [inputs.audience, view.audience, *(policy for _, policy in scoped_text)]
        if recalled.audience is not None:
            sources.append(recalled.audience)
        # Sticker descriptions are model inputs even when the model elects not to send one.
        sources.extend(asset.audience for asset in stickers)
        audience = intersect_audiences(sources)
        if audience is None or not is_visible_to(audience, inputs.room.kind, inputs.members):
            await discard_thought(tx, intent, inputs.room, retry_ordinary=False)
            return None
        restricted = [*cast(list[dict[str, object]], snapshot["restricted_sources"])]
        restricted.extend(
            restricted_source(text, policy)
            for text, policy in dict.fromkeys([*recalled.restricted_sources, *scoped_text])
        )
        for asset in stickers:
            if not asset.audience.is_general:
                restricted.append(restricted_source(asset.description, asset.audience))
        snapshot.update(
            restricted_sources=restricted,
            restricted_sources_version=memory_guards.RESTRICTED_SOURCES_VERSION,
            memory_episode_ids=[str(value) for value in recalled.episode_ids],
            memory_term_ids=[str(value) for value in recalled.term_ids],
            sticker_asset_ids=[str(asset.asset_id) for asset in stickers],
            required_visibility_scope=audience.visibility_scope,
            required_source_scene=audience.source_scene,
            required_audience_ids=[str(value) for value in audience.audience_person_ids],
        )
        await memory.recall_episodes(tx, intent.id, recalled.episode_ids)
        visible_history = frozenset(inputs.message_ids)
        prompt = build_chat_prompt(
            promises.validation_basis,
            activity,
            inputs.peer_name,
            inputs.history,
            read_watermark_seq=intent.watermark,
            due_promises=promises.due_promises,
            proactive=intent.promise_ref is not None or intent.proactive_impulse_id is not None,
            voice=self.voice,
            world_context=context,
            active_promises=promises.active_promises,
            memory_context=recalled.text,
            memory_sources=[
                (row.message_id, row.text) for row in triggers if row.message_id in visible_history
            ],
            disclosure_context=disclosures,
            stickers=[(asset.asset_id, asset.description) for asset in stickers],
            m4=supports_m4(promises.prompt_version),
            social_context=cast(str | None, snapshot.get("social_context")),
            proactive_cue=cast(str | None, snapshot.get("proactive_cue")),
            group=inputs.room.kind == "group",
        )
        return ThoughtRequest(intent, prompt, promises, snapshot)

    async def _think(self, llm: LLM, request: ThoughtRequest) -> None:
        intent = request.intent
        payload: dict[str, object] = {"persona_version": self.voice.persona_version}
        try:
            result = await llm.call(
                route="chat",
                purpose="chat",
                messages=request.prompt,
                output=chat_output_for(request.promises),
                trace_id=intent.trace_id,
            )
        except LLMFailure as error:
            payload["failure"] = type(error).__name__
        else:
            payload.update(
                output=result.output.model_dump(mode="json"),
                model=result.model,
                call_ids=[str(value) for value in result.call_ids],
            )
        async with self.store.transaction(self.clock, "提交私聊思考结果") as tx:
            await complete_thought(tx, intent, payload, request.snapshot)
        self._check("before_thought_wake")
        self.wake()

    def _send_deadline(self) -> datetime:
        seconds = self.store.config.runtime.send_timeout_seconds
        return self.clock.now() + timedelta(seconds=seconds)

    async def _mark_read(self, receipt: ReadReceipt) -> None:
        try:
            async with self.clock.timeout_at(self._send_deadline()):
                await self.channel.mark_read(receipt.conversation, int(receipt.item.ref))
        except (TimeoutError, SendFailed, SendUncertain):
            ok = False
        else:
            ok = True
        async with self.store.transaction(self.clock, "记录已读回执") as tx:
            await deliver_read_receipt(tx, receipt.item, ok=ok)

    async def _send(self, delivery: Delivery) -> None:
        try:
            async with self.clock.timeout_at(self._send_deadline()):
                receipt = await self.channel.send(
                    delivery.conversation,
                    delivery.entry.content,
                    client_ref=delivery.entry.id,
                )
        except RomanticExclusivityRejected:
            async with self.store.transaction(self.clock, "取消违反感情专一的投递") as tx:
                await reject_romantic_delivery(tx, delivery.entry)
        except (TimeoutError, SendFailed, SendUncertain) as error:
            async with self.store.transaction(self.clock, "记录发送失败") as tx:
                if isinstance(error, KeyFactChangedRejected):
                    await tx.event(
                        EventType.KEY_FACT_CONFLICT,
                        thought_id=None,
                        outbox_id=str(delivery.entry.id),
                        fact_keys=list(error.fact_keys),
                    )
                await fail_send(
                    tx,
                    delivery.entry,
                    uncertain=not isinstance(error, SendFailed),
                    audience_rejected=isinstance(error, AudienceChangedRejected),
                )
        else:
            registered = False
            async with self.store.transaction(self.clock, "确认发出") as tx:
                confirmation = await confirm_sent(tx, delivery.entry.id, receipt)
                if not confirmation:
                    await fail_send(tx, delivery.entry, uncertain=True)
                else:
                    registered = confirmation.registered_promise
            if registered:
                self._check("after_promise_registration")

    async def _reconcile(self, entry_id: UUID) -> None:
        async with self.store.transaction(self.clock, "核对发件箱条目") as tx:
            lookup_at = tx.now
            delivery = await prepare_reconcile(tx, entry_id)
            if delivery is None:
                await finish_reconcile(tx, entry_id, lookup_at=lookup_at)
                return
        try:
            async with self.clock.timeout_at(self._send_deadline()):
                receipts = await self.channel.find_sent(
                    delivery.conversation,
                    delivery.entry.content,
                    after=delivery.started_at,
                    client_ref=entry_id,
                )
        except SendFailed:
            async with self.store.transaction(self.clock, "确认未送达") as tx:
                await fail_send(tx, delivery.entry, uncertain=False)
                await finish_reconcile(tx, entry_id, lookup_at=lookup_at)
            return
        except (TimeoutError, SendUncertain):
            receipts = ()
            confirmed_missing = False
        else:
            # CliSim reads the durable delivery log. A successful empty lookup
            # is distinct from a failed lookup or ambiguous matching receipts.
            confirmed_missing = isinstance(self.channel, CliSim) and not receipts
        registered = False
        async with self.store.transaction(self.clock, "提交对账结果") as tx:
            receipt = await matching_receipt(
                tx, delivery, receipts, exact=self.channel.echo_client_ref
            )
            confirmation = (
                await confirm_sent(tx, entry_id, receipt) if receipt is not None else None
            )
            if confirmation is None:
                await mark_reconcile_unmatched(tx, entry_id)
            else:
                registered = confirmation.registered_promise
            await finish_reconcile(
                tx, entry_id, lookup_at=lookup_at, confirmed_missing=confirmed_missing
            )
        if registered:
            self._check("after_promise_registration")


async def start_runtime(
    config: Config,
    *,
    provider_factory: Callable[[Clock], Provider] | None = None,
    channel_factory: Callable[[Clock], Channel] | None = None,
    hook: Hook | None = None,
    start_at: datetime | None = None,
    weather_transport: MockTransport | None = None,
    feed_transport: MockTransport | None = None,
    embedder: Embedder | None = None,
    embedder_factory: Callable[[Clock], Embedder] | None = None,
) -> Life:
    if config.environment not in (Environment.SANDBOX, Environment.REHEARSAL):
        raise ConfigError(
            "模拟私聊只接受沙盒和排练环境，请用 config/sandbox.toml 或 config/rehearsal.toml。"
        )
    character_id, progress = await read_character(config, resume_thoughts=True)
    clock: Clock
    sim_startup = None
    if config.clock.mode == ClockMode.SIM:
        if provider_factory is None:
            raise ConfigError("模拟时钟需要显式传入假模型或回放。")
        if start_at is not None and (start_at.utcoffset() is None or start_at < progress):
            raise ConfigError("模拟启动时间必须带时区且不能早于库内进度。")
        clock = SimClock(start_at or progress)
        await clock.advance(timedelta(0))
        sim_startup = _SimStartup(clock.event(), auto_align=start_at is None)
    else:
        if start_at is not None:
            raise ConfigError("只有模拟时钟可指定启动时刻。")
        clock = RealClock()
    try:
        channel = channel_factory(clock) if channel_factory is not None else CliSim(config, clock)
        provider = provider_factory(clock) if provider_factory is not None else None
        if embedder is not None and embedder_factory is not None:
            raise ConfigError("只能配置一个嵌入器来源。")
        if embedder_factory is not None:
            embedder = embedder_factory(clock)
        if (
            embedder is None
            and isinstance(clock, RealClock)
            and provider_factory is None
            and find_spec("fastembed") is not None
        ):
            settings = config.llm.embedder
            embedder = LocalOnnxEmbedder(
                clock,
                cache_dir=settings.cache_dir,
                local_files_only=settings.local_files_only,
                specific_model_path=settings.specific_model_path,
            )
        life = Life(
            clock, channel, ChatStore(config, character_id), Rng(config.random.seed), hook, embedder
        )
        life.handle = clock.spawn(
            life._run(provider, weather_transport, feed_transport, sim_startup), name="life"
        )
        if sim_startup is not None:
            assert isinstance(clock, SimClock)
            await clock.advance(timedelta())
            if life.handle.done():
                life.handle.result()
            assert sim_startup.floor is not None
            if clock.now() < sim_startup.floor:
                await clock.advance_to(sim_startup.floor)
            sim_startup.aligned.set()
    except BaseException:
        await clock.close()
        raise
    return life


async def switch_mode(config: Config, mode: Mode) -> None:
    character_id, _ = await read_character(config)
    store = ChatStore(config, character_id)
    clock = RealClock()
    try:
        async with store.transaction(
            clock,
            "外部切换模式",
            use_persisted_time=config.clock.mode == ClockMode.SIM,
        ) as tx:
            await tx.change_mode(mode, Rng(config.random.seed).stream("mode-read-glance"))
    finally:
        await clock.close()
