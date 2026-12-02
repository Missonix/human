"""Private-chat life process and its single mailbox participant."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal
from uuid import UUID

from httpx import MockTransport

from human.channels.base import Channel, Conversation, SendFailed, SendUncertain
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
from human.core.errors import ConfigError, LifeProgressChanged, LLMFailure
from human.core.rng import Rng
from human.llm.provider import Message, Provider
from human.llm.service import LLM
from human.mind.chat import PromiseSnapshot, build_chat_prompt, chat_output_for
from human.persona import CharacterVoice
from human.runtime.world_jobs import (
    Perception,
    open_perception,
    run_world_job,
    world_job_uses_model,
)
from human.store import world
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
    next_work,
    prepare_thought,
    process_promise_due,
    queue_retry,
    read_character,
    read_inbound,
    read_recovery_times,
    reset_thoughts,
    save_inbound,
    start_thought,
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
type MailboxAction = ThoughtRequest | Delivery | ReadReceipt | Reconciliation | world.WorldJob
type WorkerKind = Literal["thought", "model_world", "local_world"]


@dataclass(frozen=True, slots=True)
class MailboxStep:
    action: MailboxAction | None = None
    after_commit_hook: str | None = None
    idle: bool = False
    next_due: datetime | None = None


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
    voice: CharacterVoice = field(init=False)
    handle: TaskHandle[None] = field(init=False)

    def __post_init__(self) -> None:
        self.voice = self.store.config.character_pack.voice
        self._inputs: deque[Input] = deque()
        self._wake: ClockQueue[None] = self.clock.queue()
        self._max_model_slots = self.store.config.llm.provider.max_concurrency
        self._workers: dict[TaskHandle[None], WorkerKind] = {}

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
                await world.recover_jobs(tx.conn, tx.character_id, tx.now)
                await reset_thoughts(tx)
                unresolved = await recover_outbox(tx)
                await tx.advance_progress()
        if not compatible:
            raise ConfigError("库内世界规则或角色数据版本与当前程序不一致。")
        for entry_id in unresolved:
            await self._reconcile(entry_id)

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
            if isinstance(action, ThoughtRequest):
                worker = self.clock.spawn(
                    self._think(llm, action), name=f"think-{action.intent.id}"
                )
                self._workers[worker] = "thought"
            elif isinstance(action, world.WorldJob):
                uses_model = world_job_uses_model(llm, action, perception)
                worker = self.clock.spawn(
                    self._run_world_job(llm, action, perception), name=f"world-{action.job_id}"
                )
                self._workers[worker] = "model_world" if uses_model else "local_world"
            elif isinstance(action, Delivery):
                await self._send(action)
            elif isinstance(action, ReadReceipt):
                await self._mark_read(action)
            elif isinstance(action, Reconciliation):
                await self._reconcile(action.entry_id)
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
                del self._workers[handle]
                handle.result()

    def _thought_slot_available(self) -> bool:
        active = self._workers.values()
        return (
            sum(kind == "thought" for kind in active) < 3
            and sum(kind != "local_world" for kind in active) < self._max_model_slots
        )

    async def _run_world_job(self, llm: LLM, job: world.WorldJob, perception: Perception) -> None:
        result = await run_world_job(llm, self.store.config, job, perception)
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
            if await world.apply_world_job(tx.conn, tx.character_id, pack, tx.now):
                self._check("before_world_apply_commit")
                return MailboxStep(after_commit_hook="after_world_apply_commit")
            next_world = None
            current = None
            if tx.mode != "paused":
                if await world.dispatch_world_alarm(tx.conn, tx.character_id, pack, tx.now):
                    self._check("before_world_alarm_commit")
                    return MailboxStep(after_commit_hook="after_world_alarm_commit")
                job = await world.claim_world_job(tx.conn, tx.character_id, tx.now)
                if job is not None:
                    return MailboxStep(action=job, after_commit_hook="after_world_job_claim")
                next_world = await world.next_world_due(tx.conn, tx.character_id)
                if tx.mode == "normal":
                    current = await world.active_schedule_block(tx.conn, tx.character_id, tx.now)
            await world.update_world_progress(tx.conn, tx.character_id, tx.now)
            work = await next_work(
                tx,
                world_ready=current is not None and not current.provisional,
                thought_slot_available=self._thought_slot_available(),
            )
            if work is None or work.due > tx.now:
                deadlines = [due for due in (next_world, work.due if work else None) if due]
                return MailboxStep(idle=True, next_due=min(deadlines, default=None))
            if work.kind == "thought":
                assert current is not None and not current.provisional
                if await world.queue_elaboration(
                    tx.conn, tx.character_id, work.id, current, tx.now
                ):
                    return MailboxStep()
                inputs = await start_thought(tx, work.id)
                return MailboxStep(action=await self._prepare_thought(tx, inputs, current))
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

    async def _prepare_thought(
        self, tx: ChatTransaction, inputs: ThoughtInput, current: world.ActiveBlock
    ) -> ThoughtRequest | None:
        activity = current.block.title.removeprefix("在")
        prepared = await prepare_thought(tx, inputs, activity)
        if prepared is None:
            return None
        promises, snapshot = prepared
        context = await world.chat_world_context(
            tx.conn, tx.character_id, tx.config.character_pack, tx.now
        )
        intent = inputs.thought
        prompt = build_chat_prompt(
            promises.validation_basis,
            activity,
            inputs.peer_name,
            inputs.history,
            read_watermark_seq=intent.watermark,
            due_promises=promises.due_promises,
            proactive=intent.trigger == "promise",
            voice=self.voice,
            world_context=context,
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
        except (TimeoutError, SendFailed, SendUncertain) as error:
            async with self.store.transaction(self.clock, "记录发送失败") as tx:
                await fail_send(tx, delivery.entry, uncertain=not isinstance(error, SendFailed))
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
            await finish_reconcile(tx, entry_id, lookup_at=lookup_at)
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
        life = Life(clock, channel, ChatStore(config, character_id), Rng(config.random.seed), hook)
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
