"""Run independently branching, cross-day private-chat reviews."""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from itertools import groupby
from pathlib import Path
from re import IGNORECASE, Pattern, escape
from re import compile as compile_pattern
from string import ascii_uppercase
from typing import Annotated, Literal, NotRequired, Self, TypedDict
from urllib.parse import quote

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from human.config import Config
from human.core.clock import TZ, RealClock
from human.core.errors import ConfigError, LLMFailure
from human.core.ids import new_trace_id
from human.core.rng import Rng
from human.expression.chat import split_messages
from human.llm.provider import Message, Provider
from human.llm.service import LLM
from human.mind.chat import (
    ChatLine,
    MessageDraft,
    NonEmptyText,
    PromiseSnapshot,
    build_chat_prompt,
    chat_output_for,
    history_idle_note,
    history_time_separator,
    quote_inline,
)
from human.persona import CharacterVoice
from human.runtime.blind import (
    _HISTORICAL_CHARACTER,
    _Billing,
    _BlindScript,
    _load_script_models,
    _Metrics,
    _publish_results,
    _read_billing,
    _reserve_output_directory,
    _Round,
    _run_chain_workers,
    _script_voice,
    _ScriptTurn,
    _technical_result,
    _validate_models,
)
from human.runtime.schedule import character_activity_at

_ROOT = Path(__file__).resolve().parents[3]
_SCRIPTS = _ROOT / "tests" / "fixtures" / "blind_interactive"
_VAR_ROOT = _ROOT / "var" / "blind"
DEFAULT_PEER_MODEL = "deepseek-v4-pro"
_INTERACTIVE_HISTORY_LIMIT = 200
_WEEKDAYS = "一二三四五六日"
_PRIVATE_SENTENCE_BREAK = compile_pattern(r"[。！？.!?；;\n]+")

type _AttemptKind = Literal["initial", "reconsider"]
type _Role = Literal["candidate", "peer"]
type _PeerReply = Literal["now", "no_reply"]
type _ItemKind = Literal[
    "cue",
    "peer_message",
    "character_message",
    "character_decision",
    "gap",
    "skipped",
    "candidate_failed",
    "peer_failed",
]
type _SkipReason = Literal[
    "character_did_not_send",
    "peer_already_replied",
    "peer_did_not_send",
    "peer_already_handled",
    "aborted_after_peer_failure",
]


class _Beat(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: NonEmptyText
    label: NonEmptyText
    at: AwareDatetime | None = None
    advance_minutes: Annotated[int, Field(gt=0, strict=True)] | None = None

    @model_validator(mode="after")
    def _validate_time(self) -> Self:
        if (self.at is None) == (self.advance_minutes is None):
            raise ValueError("每拍必须在 at 和 advance_minutes 中选填一项。")
        return self

    @property
    def time(self) -> datetime:
        assert self.at is not None  # _Script resolves the complete timeline before a run.
        return self.at


class _CharacterBeat(_Beat):
    kind: Literal["character"]
    cue: NonEmptyText | None = None
    wait_for_beat: NonEmptyText | None = None
    expect_peer_reply_from: NonEmptyText | None = None


class _PeerBeat(_Beat):
    kind: Literal["peer"]
    situation: NonEmptyText
    reply_to_beat: NonEmptyText | None = None
    when_character_silent: Literal["skip", "initiate"] = "initiate"
    initiate_situation: NonEmptyText | None = None

    @model_validator(mode="after")
    def _validate_initiation(self) -> Self:
        if (
            self.reply_to_beat is not None
            and self.when_character_silent == "initiate"
            and self.initiate_situation is None
        ):
            raise ValueError("角色未发时由对方开场，需要填写 initiate_situation。")
        return self


type _ScriptBeat = Annotated[_CharacterBeat | _PeerBeat, Field(discriminator="kind")]


class _Script(_BlindScript):
    title: NonEmptyText
    peer: NonEmptyText
    relation: NonEmptyText
    peer_relation: NonEmptyText
    peer_persona: NonEmptyText
    shared_context: str | None = None
    beats: Annotated[list[_ScriptBeat], Field(min_length=4)]

    @model_validator(mode="after")
    def _resolve_timeline(self) -> Self:
        previous_utc: datetime | None = None
        seen: dict[str, str] = {}
        for beat in self.beats:
            if beat.id in seen:
                raise ValueError("节拍 ID 不得重复。")
            if isinstance(beat, _CharacterBeat):
                if beat.wait_for_beat is not None and seen.get(beat.wait_for_beat) != "character":
                    raise ValueError("wait_for_beat 必须指向之前的角色节拍。")
                ref = beat.expect_peer_reply_from
                if ref is not None and seen.get(ref) != "peer":
                    raise ValueError("expect_peer_reply_from 必须指向之前的对方节拍。")
            elif beat.reply_to_beat is not None and seen.get(beat.reply_to_beat) != "character":
                raise ValueError("reply_to_beat 必须指向之前的角色节拍。")
            try:
                if beat.at is not None:
                    at_utc = beat.at.astimezone(UTC)
                else:
                    if previous_utc is None:
                        raise ValueError("第一拍必须填写 at。")
                    assert beat.advance_minutes is not None
                    at_utc = previous_utc + timedelta(minutes=beat.advance_minutes)
                at = at_utc.astimezone(TZ)
            except OverflowError:
                raise ValueError("节拍时间超出有效范围。") from None
            if previous_utc is not None and at_utc <= previous_utc:
                raise ValueError("动态盲评脚本的节拍时间必须严格递增。")
            beat.at, beat.advance_minutes = at, None
            previous_utc = at_utc
            seen[beat.id] = beat.kind
        if self.beats[-1].time.date() <= self.beats[0].time.date():
            raise ValueError("动态盲评脚本至少要跨北京时间两天。")
        return self


class PeerOutput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {"reply": "now", "messages": [{"key": "m1", "text": "刚看到"}]}
        },
    )

    reply: _PeerReply
    messages: list[MessageDraft]

    @model_validator(mode="after")
    def _validate_messages(self) -> Self:
        if self.reply == "now" and not 1 <= len(self.messages) <= 3:
            raise ValueError("选择 now 时需要发 1–3 条消息。")
        if self.reply == "no_reply" and self.messages:
            raise ValueError("选择 no_reply 时不发消息。")
        return self


_PEER_SYSTEM_PROMPT = (
    "你在 QQ 私聊里扮演对方。按你此刻的处境和人设真实地接话或开场。"
    "用日常 QQ 口语短句，发 1–3 条，不加句号，不用书面腔，不替{display_name}做心理辅导。\n"
    "只能引用本段聊天里实际出现过的消息和双方共同知道的事实。"
    "绝不编造没发生过的共同往事，绝不替{display_name}断言她没说出口的话或情绪。"
    "绝不约线下见面、索要照片或自拍、要求打语音。"
    "你只需要演好对方，不替盲评评委判断好坏。不要复述人设和处境指令。\n"
    '这拍轮到你发消息，reply 选 "now"。messages 中每条用 key（m1、m2、m3）和 text。'
)


@dataclass(frozen=True, slots=True)
class _SentTurn:
    at: datetime
    messages: tuple[str, ...]


def _build_peer_prompt(
    script: _Script,
    at: datetime,
    situation: str,
    history: Sequence[ChatLine],
    target: _SentTurn | None,
) -> list[Message]:
    display_name = script.voice.display_name
    context = [
        f"你叫 {quote_inline(script.peer)}，和你聊天的人叫{display_name}。",
        f"你的身份、性格和说话风格：{script.peer_persona}",
        f"你所知道的关系：{script.peer_relation}",
    ]
    if script.shared_context:
        context.append(f"双方共同知道：{script.shared_context}")
    context.extend(
        (
            f"现在是北京时间 {at:%Y年%m月%d日} 星期{_WEEKDAYS[at.weekday()]} {at:%H:%M}。",
            f"你此刻的处境：{situation}",
        )
    )
    if target is not None:
        elapsed = at.astimezone(UTC) - target.at.astimezone(UTC)
        minutes, remainder = divmod(elapsed, timedelta(minutes=1))
        elapsed_text = f"{minutes} 分钟"
        if remainder:
            elapsed_text += f" {_duration(remainder)}"
        context.append(f"距{display_name}发出这些消息已过 {elapsed_text}。")
        context.append(
            f"你这次要回应的是{display_name}在 {target.at:%m月%d日 %H:%M:%S} 发的以下消息："
        )
        context.extend(quote_inline(text) for text in target.messages)
    context.append(
        "以下是本段实际发出的私聊记录。标为「我」的是你自己发的，"
        f"标为「{display_name}」的是和你聊天的人发的。"
    )
    if not history:
        context.append("目前还没有聊过。")
    previous_at: datetime | None = None
    for line in history[-_INTERACTIVE_HISTORY_LIMIT:]:
        if previous_at is not None:
            if (separator := history_time_separator(previous_at, line.world_time)) is not None:
                context.append(separator)
        local = line.world_time.astimezone(TZ)
        speaker = "我" if line.inbound_seq is not None else display_name
        context.append(
            f"{local:%m月%d日} 星期{_WEEKDAYS[local.weekday()]} "
            f"{local:%H:%M} {speaker}：{quote_inline(line.text)}"
        )
        previous_at = line.world_time
    if target is None and previous_at is not None:
        if (idle_note := history_idle_note(previous_at, at, subject="上一条消息")) is not None:
            context.append(idle_note)
    return [
        {"role": "system", "content": _PEER_SYSTEM_PROMPT.format(display_name=display_name)},
        {"role": "user", "content": "\n".join(context)},
    ]


class _Item(TypedDict):
    kind: _ItemKind
    beat_id: str
    at: str
    text: str
    attempt_kind: _AttemptKind
    id: NotRequired[str]
    index: NotRequired[int]
    reason: NotRequired[_SkipReason]


@dataclass(slots=True)
class _Attempt:
    beat_id: str
    at: datetime
    kind: _AttemptKind
    role: _Role
    result: _Round = field(default_factory=lambda: _Round(new_trace_id()))
    peer_reply: _PeerReply | None = None
    inbound: tuple[_ScriptTurn, ...] = ()
    proactive: bool = False
    waiting: bool = False


@dataclass(frozen=True, slots=True)
class _PendingLater:
    origin: _CharacterBeat
    due_at: datetime
    cue: str | None
    conversation_version: int
    is_proactive: bool
    inbound: tuple[_ScriptTurn, ...]


@dataclass(slots=True)
class _Chain:
    items: list[_Item] = field(default_factory=list)
    attempts: list[_Attempt] = field(default_factory=list)
    peer_aborted: bool = False
    # Store UTC instants so the shared prompt sorts correctly during a repeated local hour.
    history: list[ChatLine] = field(default_factory=list)
    sent_by_beat: dict[str, _SentTurn] = field(default_factory=dict)
    replied_beats: set[str] = field(default_factory=set)
    handled_peer_beats: set[str] = field(default_factory=set)
    conversation_version: int = 0
    pending_later: _PendingLater | None = None
    inbound_seq: int = 0
    unread_by_beat: dict[str, list[_ScriptTurn]] = field(default_factory=dict)
    last_item_at: datetime | None = None

    def add_item(
        self,
        kind: _ItemKind,
        beat_id: str,
        at: datetime,
        text: str,
        attempt_kind: _AttemptKind = "initial",
        *,
        index: int | None = None,
        reason: _SkipReason | None = None,
    ) -> None:
        previous = self.last_item_at
        if previous is not None and (
            elapsed := at.astimezone(UTC) - previous.astimezone(UTC)
        ) > timedelta(0):
            days = (at.date() - previous.date()).days
            if days == 0:
                label = f"{_duration(elapsed)}后"
            elif days == 1:
                label = "次日"
            else:
                label = f"{days} 天后"
            self.items.append(
                {
                    "kind": "gap",
                    "beat_id": beat_id,
                    "at": at.isoformat(),
                    "text": label,
                    "attempt_kind": attempt_kind,
                }
            )
        self.last_item_at = at
        item: _Item = {
            "kind": kind,
            "beat_id": beat_id,
            "at": at.isoformat(),
            "text": text,
            "attempt_kind": attempt_kind,
        }
        if index is not None:
            item["index"] = index
        if reason is not None:
            item["reason"] = reason
        self.items.append(item)


def _duration(elapsed: timedelta) -> str:
    minutes, seconds = divmod(elapsed // timedelta(seconds=1), 60)
    hours, minutes = divmod(minutes, 60)
    return (
        " ".join(
            f"{count} {unit}"
            for count, unit in ((hours, "小时"), (minutes, "分钟"), (seconds, "秒"))
            if count
        )
        or "不到 1 秒"
    )


def _mask_bubbles(texts: Sequence[str], pattern: Pattern[str]) -> Iterator[str]:
    # Match across bubble boundaries and mask each affected bubble at its original position.
    matches = iter(pattern.finditer("".join(texts)))
    match = next(matches, None)
    start = 0
    for text in texts:
        end = start + len(text)
        cursor = start
        visible: list[str] = []
        while match is not None and match.start() < end:
            visible.extend((text[cursor - start : max(cursor, match.start()) - start], "…"))
            cursor = min(match.end(), end)
            if match.end() > end:
                break
            match = next(matches, None)
        visible.append(text[cursor - start :])
        yield "".join(visible)
        start = end


def _peer_private_pattern(script: _Script, beat: _PeerBeat) -> Pattern[str] | None:
    return _private_echo_pattern(
        (
            script.peer_persona,
            script.peer_relation,
            beat.situation,
            beat.initiate_situation,
        )
    )


def _private_echo_pattern(fields: Iterable[str | None]) -> Pattern[str] | None:
    full_fields = {field.strip() for field in fields if field is not None}
    full_fields.discard("")
    phrases = full_fields | {
        text
        for field in full_fields
        for part in _PRIVATE_SENTENCE_BREAK.split(field)
        if len(text := part.strip()) >= 6
    }
    if not phrases:
        return None
    return compile_pattern("|".join(map(escape, sorted(phrases, key=len, reverse=True))))


async def _probe[Output: BaseModel](
    chain: _Chain,
    attempt: _Attempt,
    llm: LLM,
    model: str,
    schema: type[Output],
    messages: list[Message],
) -> Output | None:
    chain.attempts.append(attempt)
    result = attempt.result
    try:
        response = await llm.probe(
            route="chat",
            model=model,
            output=schema,
            messages=messages,
            trace_id=result.trace_id,
            on_dispatched=result.mark_dispatched,
        )
    except LLMFailure as error:
        result.error = type(error).__name__
        return None
    return response.output if result.dispatched else None


def _character_skip(chain: _Chain, beat: _CharacterBeat) -> tuple[_SkipReason, str] | None:
    if (peer_beat := beat.expect_peer_reply_from) is not None:
        if peer_beat in chain.handled_peer_beats:
            return "peer_already_handled", "（此前已处理这拍来信，本回复拍跳过）"
        if peer_beat not in chain.unread_by_beat:
            return "peer_did_not_send", "（对方未发来消息，本回复拍跳过）"
    if beat.wait_for_beat is not None:
        if beat.wait_for_beat not in chain.sent_by_beat:
            return "character_did_not_send", "（此前未发消息，本等待考验跳过）"
        if beat.wait_for_beat in chain.replied_beats:
            return "peer_already_replied", "（对方已经回复，本等待考验跳过）"
    return None


async def _character_turn(
    chain: _Chain,
    llm: LLM,
    config: Config,
    script: _Script,
    model: str,
    beat: _CharacterBeat,
    at: datetime,
    *,
    reconsider: _PendingLater | None = None,
) -> None:
    kind: _AttemptKind = "initial" if reconsider is None else "reconsider"
    at_utc = at.astimezone(UTC)
    waiting = beat.wait_for_beat is not None
    if reconsider is None:
        inbound = tuple(turn for turns in chain.unread_by_beat.values() for turn in turns)
        proactive = not inbound
        original_cue = beat.cue
        if proactive and not waiting and original_cue is None:
            original_cue = "这会儿你可以自己决定要不要跟对方说点什么。"
    else:
        inbound = reconsider.inbound
        proactive, original_cue = reconsider.is_proactive, reconsider.cue
    cue = original_cue
    if reconsider is not None and original_cue:
        cue = f"你在 {reconsider.origin.time:%m月%d日 %H:%M} 看到的情况：{original_cue}"
    if beat.wait_for_beat is not None:
        sent = chain.sent_by_beat[beat.wait_for_beat]
        elapsed = _duration(at_utc - sent.at.astimezone(UTC))
        wait_cue = f"你已经发出去 {elapsed}，对方还没回你在 {sent.at:%m月%d日 %H:%M:%S} 发的消息。"
        cue = f"{cue}\n{wait_cue}" if cue else wait_cue
    if reconsider is not None:
        reminder = (
            "现在到了你上次决定晚点再想的时间。"
            if proactive
            else "你之前看到对方的新消息后决定晚点再回，现在到时间了，"
            "自己决定这次要不要回（now / later / seen_no_reply）。"
        )
        cue = f"{reminder}\n{cue}" if cue else reminder
    if cue is not None:
        chain.add_item("cue", beat.id, at, cue, kind)

    relationship = script.relation
    if script.shared_context:
        relationship += f"\n你们共同知道：{script.shared_context}"
    prompt = build_chat_prompt(
        at,
        character_activity_at(at, config.character_pack),
        script.peer,
        chain.history,
        read_watermark_seq=chain.inbound_seq,
        relationship=relationship,
        proactive=proactive,
        proactive_cue=cue if proactive else None,
        reply_cue=cue if not proactive else None,
        history_limit=_INTERACTIVE_HISTORY_LIMIT,
        voice=script.voice,
    )
    attempt = _Attempt(
        beat.id, at, kind, "candidate", inbound=inbound, proactive=proactive, waiting=waiting
    )
    schema = chat_output_for(
        PromiseSnapshot(
            due_promises=[], validation_basis=at, date_rules=config.runtime.promise_dates
        )
    )
    output = await _probe(chain, attempt, llm, model, schema, prompt)
    if reconsider is None and attempt.result.dispatched:
        chain.handled_peer_beats.update(chain.unread_by_beat)
        chain.unread_by_beat.clear()
    if output is None:
        chain.add_item(
            "candidate_failed", beat.id, at, f"（{script.voice.display_name}生成失败）", kind
        )
        return

    attempt.result.reply = output.reply
    if output.reply == "now":
        attempt.result.drafts = tuple(draft.text for draft in output.messages)
        attempt.result.replies = tuple(part.text for part in split_messages(output))
        chain.sent_by_beat[beat.id] = _SentTurn(at, attempt.result.replies)
        for index, text in enumerate(attempt.result.replies, 1):
            chain.history.append(ChatLine(at_utc, text))
            chain.add_item("character_message", beat.id, at, text, kind, index=index)
        return

    decision = "选择不发"
    if output.reply == "later":
        minutes = output.later_minutes
        assert minutes is not None
        decision = f"选择晚 {minutes} 分钟再想"
        # Use exact whole minutes to avoid rounding a deadline past the datetime limit.
        remaining = script.beats[-1].time.astimezone(UTC) - at_utc
        if minutes > remaining // timedelta(minutes=1):
            decision += "（场景结束时仍待定）"
        elif reconsider is not None:
            decision += "（复议后仍待定）"
        else:
            chain.pending_later = _PendingLater(
                beat,
                (at_utc + timedelta(minutes=minutes)).astimezone(TZ),
                original_cue,
                chain.conversation_version,
                proactive,
                inbound,
            )
    chain.add_item("character_decision", beat.id, at, decision, kind)


async def _peer_turn(chain: _Chain, llm: LLM, script: _Script, model: str, beat: _PeerBeat) -> None:
    at = beat.time
    situation = beat.situation
    target_id = beat.reply_to_beat
    target = chain.sent_by_beat.get(target_id) if target_id is not None else None
    if target_id is not None and target is None:
        if beat.when_character_silent == "skip":
            chain.add_item(
                "skipped",
                beat.id,
                at,
                f"（{script.voice.display_name}此前未发消息，对方回复拍跳过）",
                reason="character_did_not_send",
            )
            return
        assert beat.initiate_situation is not None
        situation = beat.initiate_situation
    prompt = _build_peer_prompt(script, at, situation, chain.history, target)
    attempt = _Attempt(beat.id, at, "initial", "peer")
    output = await _probe(chain, attempt, llm, model, PeerOutput, prompt)
    if output is None:
        chain.peer_aborted = True
        chain.pending_later = None
        chain.add_item("peer_failed", beat.id, at, "对方生成失败，本段中止")
        return
    attempt.peer_reply = output.reply
    if output.reply == "no_reply":
        chain.add_item("skipped", beat.id, at, "（对方这一拍未发消息）", reason="peer_did_not_send")
        return

    if target_id is not None and target is not None:
        chain.replied_beats.add(target_id)
    chain.conversation_version += 1
    chain.pending_later = None
    texts = [draft.text for draft in output.messages]
    private = _peer_private_pattern(script, beat)
    inbound: list[_ScriptTurn] = []
    at_utc = at.astimezone(UTC)
    for text in texts if private is None else _mask_bubbles(texts, private):
        chain.inbound_seq += 1
        chain.history.append(ChatLine(at_utc, text, inbound_seq=chain.inbound_seq))
        inbound.append(_ScriptTurn(at=at, text=text))
        chain.add_item("peer_message", beat.id, at, text)
    chain.unread_by_beat[beat.id] = inbound


async def _probe_chain(
    llm: LLM, config: Config, script: _Script, model: str, peer_model: str
) -> _Chain:
    chain = _Chain()

    async def reconsider(pending: _PendingLater) -> None:
        chain.pending_later = None
        if pending.conversation_version == chain.conversation_version:
            await _character_turn(
                chain,
                llm,
                config,
                script,
                model,
                pending.origin,
                pending.due_at,
                reconsider=pending,
            )

    for beat in script.beats:
        at = beat.time
        at_utc = at.astimezone(UTC)
        if chain.peer_aborted:
            chain.add_item(
                "skipped",
                beat.id,
                at,
                "（对方生成失败，后续节拍中止）",
                reason="aborted_after_peer_failure",
            )
            continue
        pending = chain.pending_later
        if pending is not None and pending.due_at.astimezone(UTC) < at_utc:
            await reconsider(pending)
        if isinstance(beat, _PeerBeat):
            await _peer_turn(chain, llm, script, peer_model, beat)
        elif (skip := _character_skip(chain, beat)) is not None:
            reason, text = skip
            chain.add_item("skipped", beat.id, at, text, reason=reason)
        else:
            chain.pending_later = None
            await _character_turn(chain, llm, config, script, model, beat, at)
        # At equal times a new decision or new inbound wins. A skipped beat leaves the timer intact.
        pending = chain.pending_later
        if pending is not None and pending.due_at.astimezone(UTC) == at_utc:
            await reconsider(pending)
    return chain


async def _probe_chains(
    llm: LLM,
    config: Config,
    clock: RealClock,
    scripts: dict[str, _Script],
    models: Sequence[str],
    peer_model: str,
) -> dict[tuple[str, str], _Chain]:
    async def probe(script_id: str, model: str) -> _Chain:
        return await _probe_chain(llm, config, scripts[script_id], model, peer_model)

    return await _run_chain_workers(
        clock,
        config.llm.provider.max_concurrency,
        scripts,
        models,
        probe,
        name="blind-interactive-worker",
    )


def _load_scripts(
    *,
    script_ids: Sequence[str] | None = None,
    model_names: Pattern[str] | None = None,
    directory: Path | None = None,
    character_root: Path | None = None,
) -> dict[str, _Script]:
    return _load_script_models(
        directory or _SCRIPTS,
        _Script,
        script_ids=script_ids,
        model_names=model_names,
        character_root=character_root,
    )


class _ReviewBeat(TypedDict):
    id: str
    label: str
    at: str


class _ReviewVersion(TypedDict):
    peer_aborted: bool
    items: list[_Item]


class _ReviewScript(TypedDict):
    id: str
    title: str
    peer: str
    relation: str
    shared_context: str | None
    beats: list[_ReviewBeat]
    versions: dict[str, _ReviewVersion]


class _ChainStat(TypedDict):
    script_id: str
    letter: str
    candidate_model: str
    peer_aborted: bool


@dataclass(slots=True)
class _Cost:
    yuan: Decimal = Decimal(0)
    unknown_rounds: int = 0

    def record(self, dispatched: bool, billing: _Billing | None) -> Decimal | None:
        cost = (billing.cost if billing is not None else None) if dispatched else Decimal(0)
        if cost is None:
            self.unknown_rounds += 1
        else:
            self.yuan += cost
        return cost


class _InteractiveMetrics(_Metrics):
    def __init__(self) -> None:
        super().__init__()
        self.behavior = dict.fromkeys(
            (
                "proactive_opportunities",
                "proactive_sent",
                "proactive_sent_initial",
                "proactive_sent_reconsider",
                "wait_opportunities",
                "wait_followed_up",
                "wait_held_back",
                "reconsider_triggered",
                "reconsider_sent",
                "peer_aborted_chains",
            ),
            0,
        )

    def record_attempt(
        self, stat: _ChainStat, number: int, attempt: _Attempt, billing: _Billing | None
    ) -> None:
        script_id, letter = stat["script_id"], stat["letter"]
        result = attempt.result
        technical = _technical_result(result, billing)
        self.record(
            script_id,
            letter,
            number,
            attempt.inbound,
            (),
            result,
            technical,
            message_prefix=_item_prefix(script_id, letter, attempt.beat_id, attempt.kind),
        )
        initial = attempt.kind == "initial"
        self.behavior["proactive_opportunities"] += initial and attempt.proactive
        self.behavior["wait_opportunities"] += initial and attempt.waiting
        self.behavior["reconsider_triggered"] += not initial
        if technical != "ok":
            return
        sent = bool(result.replies)
        if attempt.proactive and sent:
            self.behavior["proactive_sent"] += 1
            self.behavior[f"proactive_sent_{attempt.kind}"] += 1
        self.behavior["wait_followed_up"] += attempt.waiting and sent
        self.behavior["wait_held_back"] += attempt.waiting and result.reply == "seen_no_reply"
        self.behavior["reconsider_sent"] += not initial and sent

    def summary(self) -> dict[str, object]:
        return {**super().summary(), **self.behavior}


def _item_prefix(script_id: str, letter: str, beat_id: str, kind: _AttemptKind) -> str:
    # Escape separators in script/beat IDs so they cannot collide with :re or /m1.
    suffix = ":re" if kind == "reconsider" else ""
    return f"{quote(script_id, safe='')}/{letter}/{quote(beat_id, safe='')}{suffix}"


def _review_items(
    script_id: str, letter: str, items: list[_Item], model_names: Pattern[str]
) -> list[_Item]:
    public: list[_Item] = []
    turns = groupby(
        items, key=lambda item: (item["kind"], item["beat_id"], item["attempt_kind"], item["at"])
    )
    for (kind, beat_id, attempt_kind, _), group in turns:
        bubbles = list(group)
        texts = [item["text"] for item in bubbles]
        visible_texts = (
            _mask_bubbles(texts, model_names)
            if kind in ("character_message", "peer_message")
            else (model_names.sub("…", text) for text in texts)
        )
        for item, text in zip(bubbles, visible_texts, strict=True):
            visible = item.copy()
            visible["text"] = text
            if kind in ("character_message", "character_decision"):
                prefix = _item_prefix(script_id, letter, beat_id, attempt_kind)
                suffix = f"m{item['index']}" if kind == "character_message" else "decision"
                visible["id"] = f"{prefix}/{suffix}"
            public.append(visible)
    return public


def _review_markdown(
    scripts: list[_ReviewScript],
    letters: tuple[str, ...],
    voice: CharacterVoice,
    model_names: Pattern[str],
) -> str:
    display_name = model_names.sub("…", voice.display_name)
    prefix = "" if voice.slug == _HISTORICAL_CHARACTER else display_name
    lines = [f"# {prefix}私聊动态双向盲评"]
    for script in scripts:
        lines.append(f"\n## {script['title']}（{script['id']}）")
        lines.append(f"\n{script['relation']}")
        if script["shared_context"]:
            lines.append(f"\n共同背景：{script['shared_context']}")
        labels = {beat["id"]: beat["label"] for beat in script["beats"]}
        for letter in letters:
            lines.append(f"\n### 版本 {letter}")
            version = script["versions"][letter]
            previous: tuple[str, _AttemptKind] | None = None
            for item in version["items"]:
                beat_id, kind = item["beat_id"], item["attempt_kind"]
                if (beat_id, kind) != previous:
                    suffix = "（复议）" if kind == "reconsider" else ""
                    lines.append(f"\n#### {beat_id} · {labels[beat_id]}{suffix}\n")
                    previous = beat_id, kind
                speaker = {
                    "character_message": f"{display_name}　",
                    "character_decision": f"{display_name}　",
                    "peer_message": f"{script['peer']}　",
                    "cue": "客观处境　",
                }.get(item["kind"], "")
                at = item["at"][:16].replace("T", " ")
                text = item["text"].replace("\n", "\n  ")
                lines.append(f"- {at} {speaker}{text}")
            if not version["peer_aborted"]:
                lines.append("\n评分 ______\n")
    return "\n".join(lines) + "\n"


def _write_results(
    out: Path,
    staging: Path,
    scripts: dict[str, _Script],
    answers: dict[str, dict[str, str]],
    runs: dict[tuple[str, str], _Chain],
    billing: dict[str, _Billing],
    reasoning_efforts: dict[str, str],
    peer_model: str,
    model_names: Pattern[str],
    letters: tuple[str, ...],
    voice: CharacterVoice,
) -> None:
    review: list[_ReviewScript] = []
    chain_rows: list[_ChainStat] = []
    round_rows: list[dict[str, object]] = []
    script_rows: dict[str, dict[str, dict[str, _ChainStat]]] = {}
    metrics = {model: _InteractiveMetrics() for model in reasoning_efforts}
    candidate_costs = {model: _Cost() for model in reasoning_efforts}
    peer_costs = {model: _Cost() for model in reasoning_efforts}
    for script_id, script in scripts.items():
        versions: dict[str, _ReviewVersion] = {}
        chain_stats: dict[str, _ChainStat] = {}
        script_rows[script_id] = {"chains": chain_stats}
        for letter, model in answers[script_id].items():
            run = runs[script_id, model]
            stat: _ChainStat = {
                "script_id": script_id,
                "letter": letter,
                "candidate_model": model,
                "peer_aborted": run.peer_aborted,
            }
            chain_rows.append(stat)
            chain_stats[letter] = stat
            metrics[model].behavior["peer_aborted_chains"] += run.peer_aborted
            versions[letter] = {
                "peer_aborted": run.peer_aborted,
                "items": _review_items(script_id, letter, run.items, model_names),
            }
            candidate_round = 0
            for attempt in run.attempts:
                result = attempt.result
                entry = billing.get(result.trace_id)
                technical = _technical_result(result, entry)
                if attempt.role == "candidate":
                    candidate_round += 1
                    metrics[model].record_attempt(stat, candidate_round, attempt, entry)
                    cost = candidate_costs[model].record(result.dispatched, entry)
                else:
                    cost = peer_costs[model].record(result.dispatched, entry)
                round_rows.append(
                    {
                        "script_id": script_id,
                        "letter": letter,
                        "candidate_model": model,
                        "beat_id": attempt.beat_id,
                        "attempt_kind": attempt.kind,
                        "role": attempt.role,
                        "trace_id": result.trace_id,
                        "at": attempt.at.isoformat(),
                        "result": (
                            "peer_failed"
                            if attempt.role == "peer" and technical != "ok"
                            else technical
                        ),
                        "technical_result": technical,
                        "reply": (result.reply or attempt.peer_reply)
                        if technical == "ok"
                        else None,
                        "error": (entry.error_kind if entry is not None else None) or result.error,
                        "cost_yuan": None if cost is None else str(cost),
                    }
                )
        review.append(
            {
                "id": script_id,
                "title": model_names.sub("…", script.title),
                "peer": model_names.sub("…", script.peer),
                "relation": model_names.sub("…", script.relation),
                "shared_context": (
                    model_names.sub("…", script.shared_context) if script.shared_context else None
                ),
                "beats": [
                    {
                        "id": beat.id,
                        "label": model_names.sub("…", beat.label),
                        "at": beat.time.isoformat(),
                    }
                    for beat in script.beats
                ],
                "versions": versions,
            }
        )

    _publish_results(
        out,
        staging,
        answers,
        {
            "mode": "interactive",
            "letters": list(letters),
            "peer_model": peer_model,
            "scripts": script_rows,
            "chains": chain_rows,
            "rounds": round_rows,
            "models": {
                model: {
                    "reasoning_effort": effort,
                    "candidate_cost_yuan": str(candidate_costs[model].yuan),
                    "candidate_unknown_cost_rounds": candidate_costs[model].unknown_rounds,
                    "peer_cost_yuan": str(peer_costs[model].yuan),
                    "peer_unknown_cost_rounds": peer_costs[model].unknown_rounds,
                    "peer_aborted_scripts": metrics[model].behavior["peer_aborted_chains"],
                }
                for model, effort in reasoning_efforts.items()
            },
            "metrics": {model: record.summary() for model, record in metrics.items()},
        },
        {"mode": "interactive", "run_id": out.name, "letters": list(letters), "scripts": review},
        _review_markdown(review, letters, voice, model_names),
        voice,
        model_names,
    )


async def run_blind_interactive(
    config: Config,
    models: Sequence[str],
    out: Path,
    *,
    peer_model: str = DEFAULT_PEER_MODEL,
    script_ids: Sequence[str] | None = None,
    provider: Provider | None = None,
    scripts_directory: Path | None = None,
) -> None:
    reasoning_efforts = _validate_models(config, models)
    if peer_model not in config.llm.models:
        raise ConfigError("动态盲评指定了未知的对手模型，请检查 llm.toml。")
    model_names = compile_pattern(
        "|".join(escape(model) for model in sorted({*models, peer_model}, key=len, reverse=True)),
        IGNORECASE,
    )
    output_name = out.name
    out = out.resolve()
    root = _VAR_ROOT.resolve()
    if out == root or (scripts_directory is None and out.parent != root):
        raise ConfigError("请将动态盲评输出指定为仓库 var/blind/ 下的直接子目录。")
    if model_names.search(output_name) or model_names.search(out.name):
        raise ConfigError("动态盲评输出目录名含有模型名，请改名。")
    scripts = _load_scripts(
        script_ids=script_ids,
        model_names=model_names,
        directory=scripts_directory,
        character_root=config.character_root,
    )
    voice = _script_voice(config, scripts.values())
    if any(model_names.search(beat.id) for script in scripts.values() for beat in script.beats):
        raise ConfigError("动态盲评节拍 ID 含有模型名，请改名。")

    letters = tuple(ascii_uppercase[: len(models)])
    # Share the var/ ancestor lock with the static command.
    with _reserve_output_directory(
        out, root=root.parent, allow_external=scripts_directory is not None
    ) as staging:
        rng = Rng(config.random.seed)
        answers = {}
        for script_id in scripts:
            shuffled = list(models)
            rng.stream(f"blind.interactive.versions.{script_id}").shuffle(shuffled)
            answers[script_id] = dict(zip(letters, shuffled, strict=True))

        clock = RealClock()
        try:
            llm = await LLM.open(config, clock, rng=rng, provider=provider)
            try:
                runs = await _probe_chains(llm, config, clock, scripts, models, peer_model)
                dispatched = [
                    attempt.result.trace_id
                    for run in runs.values()
                    for attempt in run.attempts
                    if attempt.result.dispatched
                ]
                billing = await _read_billing(config, clock, dispatched) if dispatched else {}
            finally:
                await llm.close()
        finally:
            await clock.close()
        _write_results(
            out,
            staging,
            scripts,
            answers,
            runs,
            billing,
            reasoning_efforts,
            peer_model,
            model_names,
            letters,
            voice,
        )
