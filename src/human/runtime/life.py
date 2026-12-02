"""Private-chat life process and its single mailbox participant."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal
from uuid import UUID

from human.channels.base import Channel, Conversation, SendFailed, SendUncertain
from human.channels.cli_sim import CliSim
from human.config import Config
from human.core.clock import Clock, ClockQueue, RealClock, SimClock, TaskCancelled, TaskHandle
from human.core.environment import ClockMode, Environment
from human.core.errors import ConfigError, LifeProgressChanged, LLMFailure
from human.core.rng import Rng
from human.llm.provider import Provider
from human.llm.service import LLM
from human.mind.chat import build_chat_prompt, chat_output_for, origin_world_context
from human.persona import CharacterVoice
from human.runtime.schedule import character_activity_at
from human.store.chat import (
    ChatStore,
    Inbound,
    Mail,
    Mode,
    ThoughtInput,
    complete_thought,
    deliver_read_receipt,
    next_work,
    prepare_thought,
    process_promise_due,
    queue_retry,
    read_character,
    read_inbound,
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
from human.world.fast_forward import WorldState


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


type Input = Inbound | Stop | TimeJump | ModeChange
type Hook = Callable[[str], None]
type MailboxAction = ThoughtInput | Delivery | ReadReceipt | Reconciliation


@dataclass(frozen=True, slots=True)
class MailboxStep:
    action: MailboxAction | None = None
    after_commit_hook: Literal["after_read", "after_promise_due", "after_promise_claim"] | None = (
        None
    )
    idle: bool = False
    next_due: datetime | None = None


@dataclass
class Life:
    clock: Clock
    channel: Channel
    store: ChatStore
    rng: Rng
    hook: Hook | None = None
    voice: CharacterVoice = field(init=False)
    _origin_context: WorldState = field(init=False, repr=False)
    handle: TaskHandle[None] = field(init=False)

    def __post_init__(self) -> None:
        self.voice = self.store.config.character_pack.voice
        self._origin_context = origin_world_context(self.voice.slug, self.voice.character_root)
        self._inputs: deque[Input] = deque()
        self._wake: ClockQueue[None] = self.clock.queue()
        self._thought_slots = self.clock.semaphore(
            min(3, self.store.config.llm.provider.max_concurrency)
        )
        self._thoughts: set[TaskHandle[None]] = set()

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

    async def _run(self, provider: Provider | None) -> None:
        llm = await LLM.open(self.store.config, self.clock, rng=self.rng, provider=provider)
        try:
            await self._recover()
            await self._loop(llm)
        finally:
            try:
                await self._drain_thoughts()
            finally:
                await llm.close()

    async def _recover(self) -> None:
        async with self.store.transaction(self.clock, "恢复私聊") as tx:
            if tx.progress > tx.now:
                raise LifeProgressChanged()
            await reset_thoughts(tx)
            unresolved = await recover_outbox(tx)
            await tx.advance_progress()
        for entry_id in unresolved:
            await self._reconcile(entry_id)

    async def _drain_thoughts(self) -> None:
        for handle in self._thoughts:
            if not handle.done():
                handle.cancel()
        failures: list[Exception] = []
        for handle in self._thoughts:
            try:
                await handle.join()
            except TaskCancelled:
                pass
            except Exception as error:
                failures.append(error)
        if failures:
            raise ExceptionGroup("私聊思考任务异常", failures)

    async def _loop(self, llm: LLM) -> None:
        config = self.store.config.runtime
        idle = (
            config.sim_idle_seconds
            if isinstance(self.clock, SimClock)
            else config.real_idle_seconds
        )
        while True:
            if await self._handle_inputs():
                return
            self._observe_finished_thoughts()
            step = await self._step()
            action = step.action
            if isinstance(action, ThoughtInput):
                worker = self.clock.spawn(
                    self._think(llm, action), name=f"think-{action.thought.id}"
                )
                self._thoughts.add(worker)
            elif isinstance(action, Delivery):
                await self._send(action)
            elif isinstance(action, ReadReceipt):
                await self._mark_read(action)
            elif isinstance(action, Reconciliation):
                await self._reconcile(action.entry_id)
            if step.after_commit_hook is not None:
                self._check(step.after_commit_hook)
            if step.idle:
                deadline = self.clock.now() + timedelta(seconds=idle)
                if step.next_due is not None:
                    deadline = min(deadline, step.next_due)
                try:
                    async with self.clock.timeout_at(deadline):
                        await self._wake.get()
                except TimeoutError:
                    pass

    def _observe_finished_thoughts(self) -> None:
        for handle in tuple(self._thoughts):
            if handle.done():
                self._thoughts.remove(handle)
                handle.result()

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
            work = await next_work(tx)
            if work is None:
                return MailboxStep(idle=True)
            if work.due > tx.now:
                return MailboxStep(idle=True, next_due=work.due)
            if work.kind == "thought":
                return MailboxStep(action=await start_thought(tx, work.id))
            if work.kind == "outbox":
                return MailboxStep(action=await begin_send(tx, work.id))

            item = await tx.mail(work.id)
            if item.kind == "read":
                read = await read_inbound(tx, item)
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

    async def _think(self, llm: LLM, inputs: ThoughtInput) -> None:
        intent = inputs.thought
        async with self._thought_slots:
            async with self.store.transaction(self.clock, "拍摄私聊思考快照") as tx:
                activity = character_activity_at(tx.now, self.store.config.character_pack)
                prepared = await prepare_thought(tx, inputs, activity)
            if prepared is None:
                self.wake()
                return
            promises, snapshot = prepared
            voice = self.voice
            prompt = build_chat_prompt(
                promises.validation_basis,
                activity,
                inputs.peer_name,
                inputs.history,
                read_watermark_seq=intent.watermark,
                relationship=None,
                due_promises=promises.due_promises,
                proactive=intent.trigger == "promise",
                voice=voice,
                world_context=self._origin_context,
            )
            payload: dict[str, object] = {"persona_version": voice.persona_version}
            try:
                result = await llm.call(
                    route="chat",
                    messages=prompt,
                    output=chat_output_for(promises),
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
                await complete_thought(tx, intent, payload, snapshot)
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
        except (TimeoutError, SendFailed, SendUncertain):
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
            await finish_reconcile(
                tx, entry_id, lookup_at=lookup_at, confirmed=confirmation is not None
            )
        if registered:
            self._check("after_promise_registration")


async def start_runtime(
    config: Config,
    *,
    provider_factory: Callable[[Clock], Provider] | None = None,
    channel_factory: Callable[[Clock], Channel] | None = None,
    hook: Hook | None = None,
) -> Life:
    if config.environment not in (Environment.SANDBOX, Environment.REHEARSAL):
        raise ConfigError(
            "模拟私聊只接受沙盒和排练环境，请用 config/sandbox.toml 或 config/rehearsal.toml。"
        )
    character_id, progress = await read_character(config, resume_thoughts=True)
    clock: Clock
    if config.clock.mode == ClockMode.SIM:
        if provider_factory is None:
            raise ConfigError("模拟时钟需要显式传入假模型或回放。")
        clock = SimClock(max(config.clock.start or progress, progress))
        await clock.advance(timedelta(0))
    else:
        clock = RealClock()
    try:
        channel = channel_factory(clock) if channel_factory is not None else CliSim(config, clock)
        provider = provider_factory(clock) if provider_factory is not None else None
        life = Life(clock, channel, ChatStore(config, character_id), Rng(config.random.seed), hook)
        life.handle = clock.spawn(life._run(provider), name="life")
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
