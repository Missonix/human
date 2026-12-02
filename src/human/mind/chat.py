"""The private-chat turn contract and pure prompt assembly."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import cache
from json import dumps
from pathlib import Path
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import (
    AliasChoices,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic.config import JsonDict

from human.core.clock import TZ
from human.llm.provider import Message
from human.persona import CharacterVoice, load_character, render_world_context
from human.promises.dates import PromiseDateRules, resolve
from human.world.fast_forward import WORLD_RULES_VERSION, WorldState, initial_world_state

MAX_MESSAGE_LENGTH = 40
_HISTORY_LIMIT = 30
_HISTORY_GAP_THRESHOLD = timedelta(minutes=30)
_MAX_CALENDAR_MINUTES = (datetime.max - datetime.min) // timedelta(minutes=1)
_WEEKDAYS = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")
_CHAT_OUTPUT_INSTRUCTIONS = (
    "reply 只能填 now（现在回）、later（晚点回）或 seen_no_reply（看到了，先不回）。"
    "你有空又有话，就选 now。手头走不开或者困了，但你心里惦记着，就选 later，"
    "在 later_minutes 里用正整数写晚几分钟回。话已经聊完了、对方那句不用接，"
    "或者你今天实在没心思，就可以选 seen_no_reply。\n"
    "选 now 要写 messages，这是你要发的话。发几条看你想说多少，照「你平时怎么回消息」来。"
    "话少时一条说完，不为了显得热情硬凑第二条、第三条；想说的多再自然拆成几条短句。"
    "每条是口语短句，一个意思说完整，别写成一大段。"
    'messages 里的每一条都写成 {"key": "m1", "text": "…"} 这样的对象，'
    "key 依次用 m1、m2、m3，不要直接写成一串文字。\n"
    "inner_thought 写你此刻心里蹦出的第一反应，一句大白话就够，不要写成回复计划或分析对方心理。\n"
    "这一轮你确实说出口了关于自己的、具体的新事情，比如「我宿舍在三楼」，才写进 new_details。"
    '格式是 {"message_key": "m1", "text": "…"}，指向你说出这件事的那一条，'
    f"那一条不超过 {MAX_MESSAGE_LENGTH} 字。大多数时候是空的。\n"
    "普通话题，你问过一次对方没接，就放下。你已经答应过、现在到点了的事（due_promises），"
    "照下面的规则决定问不问。\n"
    "你明确答应要做的事才写进 promises，写清 topic、原话里的 when_text 和对应的 message_key。"
    "时间要能落到具体哪天，比如今晚、明天、周四、12 号。说不准的就别答应。"
    "每个已到点的编号都在 due_promises 写一次，用 handle 填编号，用 asked 写这次问不问。"
    "问的话选 now，并在 message_key 指出是哪条消息问出口的。不问就留空。"
    f"说出答应或问出口的那条消息最多 {MAX_MESSAGE_LENGTH} 个字。\n"
    "json 里只写这七个字段：reply、later_minutes、inner_thought、messages、"
    "new_details、promises、due_promises，不要加别的字段。"
)
type NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
type LiteralText = Annotated[str, StringConstraints(pattern=r"\S")]
type ReplyChoice = Literal["now", "later", "seen_no_reply"]


class MessageDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: NonEmptyText
    text: NonEmptyText


class NewDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message_key: NonEmptyText = Field(validation_alias=AliasChoices("message_key", "key"))
    text: NonEmptyText


class PromiseDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: LiteralText
    when_text: LiteralText
    message_key: NonEmptyText


class DuePromiseDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    handle: NonEmptyText
    asked: StrictBool
    message_key: NonEmptyText | None = None


class DuePromise(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    handle: str
    promise_id: UUID
    run_seq: int
    topic: str
    when_text: str


class PromiseSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    due_promises: list[DuePromise]
    validation_basis: AwareDatetime
    date_rules: PromiseDateRules


_CHAT_EXAMPLE: JsonDict = {
    "reply": "now",
    "later_minutes": None,
    "inner_thought": "她说八百米终于跑及格了，替她高兴",
    "messages": [{"key": "m1", "text": "牛 终于不用补测了"}],
    "new_details": [],
    "promises": [],
    "due_promises": [],
}


class ChatOutput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": _CHAT_EXAMPLE},
    )

    reply: ReplyChoice
    later_minutes: Annotated[int, Field(gt=0, le=_MAX_CALENDAR_MINUTES, strict=True)] | None = None
    inner_thought: NonEmptyText
    messages: list[MessageDraft] = Field(default_factory=list)
    new_details: list[NewDetail] = Field(default_factory=list)
    promises: list[PromiseDraft] = Field(default_factory=list)
    due_promises: list[DuePromiseDecision] = Field(default_factory=list)

    @field_validator("messages", mode="before")
    @classmethod
    def _assign_keys_to_text_messages(cls, value: object) -> object:
        if not isinstance(value, list):
            return value
        return [
            {"key": f"m{position}", "text": message} if isinstance(message, str) else message
            for position, message in enumerate(value, start=1)
        ]

    @model_validator(mode="after")
    def _validate_choice_and_details(self) -> Self:
        if self.reply == "now" and not self.messages:
            raise ValueError("现在回时，messages 至少要有一条消息。")
        if self.reply == "later" and self.later_minutes is None:
            raise ValueError("晚点回时，要给出大于 0 的 later_minutes。")
        if self.reply != "later" and self.later_minutes is not None:
            raise ValueError("只有晚点回才填写 later_minutes。")

        drafts = {message.key: message.text for message in self.messages}
        if len(drafts) != len(self.messages):
            raise ValueError("每条消息的 key 必须唯一。")
        for detail in self.new_details:
            if detail.message_key not in drafts:
                raise ValueError("new_details 的 message_key 必须指向一条消息。")
            if len(drafts[detail.message_key]) > MAX_MESSAGE_LENGTH:
                raise ValueError(f"绑定新细节的消息最多 {MAX_MESSAGE_LENGTH} 个字。")
        return self


def chat_output_for(snapshot: PromiseSnapshot) -> type[ChatOutput]:
    """Constrain a turn to the promises visible when the model receives it."""
    handles = tuple(promise.handle for promise in snapshot.due_promises)
    example: JsonDict
    if handles:
        example = {
            "reply": "now",
            "later_minutes": None,
            "inner_thought": "到点了，想知道后来咋样了",
            "messages": [{"key": "m1", "text": "诶 后来咋样了？"}],
            "new_details": [],
            "promises": [],
            "due_promises": [
                {"handle": handle, "asked": index == 0, "message_key": "m1" if index == 0 else None}
                for index, handle in enumerate(handles)
            ],
        }
    else:
        example = _CHAT_EXAMPLE

    class SnapshotChatOutput(ChatOutput):
        model_config = ConfigDict(json_schema_extra={"example": example})

        @model_validator(mode="after")
        def _validate_promises(self) -> Self:
            drafts = {message.key: message.text for message in self.messages}
            for promise in self.promises:
                if not _is_short_draft(drafts, promise.message_key):
                    raise ValueError(f"promises 要绑定一条不超过 {MAX_MESSAGE_LENGTH} 字的消息。")
                if (
                    resolve(promise.when_text, snapshot.validation_basis, snapshot.date_rules)
                    is None
                ):
                    raise ValueError("promises 的 when_text 需要明确、能换算成未来时刻。")

            actual = {decision.handle for decision in self.due_promises}
            if actual != set(handles) or len(self.due_promises) != len(handles):
                raise ValueError("due_promises 必须恰好包含所有已到点的编号，各写一次。")
            question_keys: set[str] = set()
            for decision in self.due_promises:
                key = decision.message_key
                if not decision.asked:
                    if key is not None:
                        raise ValueError("asked 为 false 时不用填 message_key。")
                    continue
                if self.reply != "now" or key is None or not _is_short_draft(drafts, key):
                    raise ValueError(
                        f"asked 为 true 时要选 now，并绑一条不超过 {MAX_MESSAGE_LENGTH} 字的消息。"
                    )
                if key in question_keys:
                    raise ValueError("不同编号不能绑定同一条问句。")
                question_keys.add(key)
            return self

    return SnapshotChatOutput


def _is_short_draft(drafts: dict[str, str], key: str) -> bool:
    return key in drafts and len(drafts[key]) <= MAX_MESSAGE_LENGTH


@dataclass(frozen=True, slots=True)
class ChatLine:
    world_time: datetime
    text: str
    inbound_seq: int | None = None  # None marks a confirmed outbound message.


def quote_inline(text: str) -> str:
    """Encode one JSON string without any literal line separators."""
    return (
        dumps(text, ensure_ascii=False)
        .replace("\u0085", "\\u0085")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def format_history_duration(elapsed: timedelta) -> str:
    """Format a nonnegative elapsed time in whole days, hours and minutes."""
    days, remainder = divmod(elapsed // timedelta(minutes=1), 24 * 60)
    hours, minutes = divmod(remainder, 60)
    parts = [
        f"{count} {unit}"
        for count, unit in ((days, "天"), (hours, "小时"), (minutes, "分钟"))
        if count
    ]
    return " ".join(parts) or "不到 1 分钟"


def _history_gap(earlier: datetime, later: datetime) -> tuple[timedelta, int]:
    elapsed = later.astimezone(UTC) - earlier.astimezone(UTC)
    day_diff = (later.astimezone(TZ).date() - earlier.astimezone(TZ).date()).days
    return elapsed, day_diff


def _marks_history_gap(elapsed: timedelta, day_diff: int) -> bool:
    return elapsed >= timedelta(0) and (day_diff > 0 or elapsed >= _HISTORY_GAP_THRESHOLD)


def _history_day_label(day_diff: int) -> str:
    if day_diff == 1:
        return "次日"
    if day_diff >= 2:
        return f"日期相隔 {day_diff} 天"
    return ""


def _history_day_prefix(day_diff: int) -> str:
    label = _history_day_label(day_diff)
    return f"{label}，" if label else ""


def history_time_separator(previous_at: datetime, current_at: datetime) -> str | None:
    """Describe a gap between adjacent visible messages when it is large enough to mark."""
    elapsed, day_diff = _history_gap(previous_at, current_at)
    if not _marks_history_gap(elapsed, day_diff):
        return None
    span = format_history_duration(elapsed)
    if label := _history_day_label(day_diff):
        return f"--- {label}（隔了 {span}） ---"
    return f"--- 隔了 {span} ---"


def _format_idle_note(elapsed: timedelta, day_diff: int, subject: str) -> str:
    return (
        f"--- {_history_day_prefix(day_diff)}距{subject}已过 {format_history_duration(elapsed)} ---"
    )


def history_idle_note(last_at: datetime, now: datetime, *, subject: str) -> str | None:
    """Describe an idle period measured from a single visible message."""
    elapsed, day_diff = _history_gap(last_at, now)
    if _marks_history_gap(elapsed, day_diff):
        return _format_idle_note(elapsed, day_diff, subject)
    return None


def _chat_history_idle_note(history: Sequence[ChatLine], now: datetime) -> str | None:
    last = history[-1]
    if last.inbound_seq is not None:
        return history_idle_note(last.world_time, now, subject="上一条对方消息")

    elapsed_last, day_diff_last = _history_gap(last.world_time, now)
    if elapsed_last < timedelta(0):
        return None
    first_out = last
    for line in reversed(history[:-1]):
        if line.inbound_seq is not None:
            break
        first_out = line

    outbound_span = last.world_time.astimezone(UTC) - first_out.world_time.astimezone(UTC)
    if outbound_span >= _HISTORY_GAP_THRESHOLD:
        # Now is at or after the last send, so at least 30 minutes have passed since the first.
        elapsed_first, day_diff_first = _history_gap(first_out.world_time, now)
        return (
            f"--- {_history_day_prefix(day_diff_first)}距这段可见记录里你连续发消息的最早一条"
            f"已过 {format_history_duration(elapsed_first)}"
            f"（最近一条在 {format_history_duration(elapsed_last)} 前，其间没有对方的新消息） ---"
        )
    if _marks_history_gap(elapsed_last, day_diff_last):
        return _format_idle_note(elapsed_last, day_diff_last, "你最近一次发消息")
    return None


@cache
def origin_world_context(character_slug: str, character_root: Path | None = None) -> WorldState:
    return initial_world_state(
        load_character(character_slug, character_root=character_root),
        world_seed=1,
        rules_version=WORLD_RULES_VERSION,
    )


def describe_world_context(voice: CharacterVoice, state: WorldState | str | None) -> str:
    if isinstance(state, str):
        return state
    pack = load_character(voice.slug, character_root=voice.character_root)
    if state is None:
        state = origin_world_context(voice.slug, voice.character_root)
    return render_world_context(pack, state)


def build_chat_prompt(
    now: datetime,
    activity: str,
    peer_name: str,
    history: Sequence[ChatLine],
    *,
    read_watermark_seq: int,
    relationship: str | None = None,
    due_promises: Sequence[DuePromise] = (),
    proactive: bool = False,
    proactive_cue: str | None = None,
    reply_cue: str | None = None,
    history_limit: int = _HISTORY_LIMIT,
    voice: CharacterVoice | None = None,
    world_context: WorldState | str | None = None,
) -> list[Message]:
    if history_limit <= 0:
        raise ValueError("history_limit 必须是正整数。")
    visible = (
        line
        for line in history
        if line.inbound_seq is None or line.inbound_seq <= read_watermark_seq
    )
    # Local times sharing a ZoneInfo object can compare by wall time during a fold.
    visible_history = sorted(visible, key=lambda line: line.world_time.astimezone(UTC))[
        -history_limit:
    ]
    local_now = now.astimezone(TZ)
    opening_cue = proactive_cue if proactive and not due_promises else None
    activity_phrase = "没什么事" if activity == "空闲" else f"在{activity}"
    if voice is None:
        voice = (
            load_character(world_context.character_slug).voice
            if isinstance(world_context, WorldState)
            else load_character().voice
        )
    clock_line = f"现在是北京时间 {local_now:%Y年%m月%d日} {_WEEKDAYS[local_now.weekday()]} {local_now:%H:%M}。"
    near_context = describe_world_context(voice, world_context)
    if near_context:
        # Reserve the following lines for activity, the peer, and the existing transcript.
        clock_line += " " + near_context.replace("你最近的近况\n", "你最近的近况：", 1)
    context = [
        clock_line,
        "（这是你此刻大概在做的事，影响你是现在回还是晚点回。"
        "没人问的时候一般不用提，跟眼下聊天有关时可以顺口说一句）"
        f"你此刻{activity_phrase}。",
        f"对方叫 {quote_inline(peer_name)}。",
    ]
    if relationship is not None:
        context.append(f"你们的关系：{relationship}。")
    for promise in due_promises:
        topic = quote_inline(promise.topic)
        when_text = quote_inline(promise.when_text)
        context.append(
            f"[{promise.handle}] 你之前答应过：{topic}（当时说的是{when_text}），现在到时间了。"
        )
    if proactive and due_promises:
        context.append(
            f"对方现在没有发新消息。你想起答应过的 [{due_promises[0].handle}]，主动去问问。"
        )
    elif opening_cue:
        context.extend(
            (
                opening_cue,
                "现在没有对方的新消息。要不要主动发消息由你自己决定：想发就选 now，"
                "想晚点再看就选 later，觉得没必要或不想发就选 seen_no_reply。",
            )
        )
    elif reply_cue:
        context.append(reply_cue)
    context.append(
        f"以下是已经看到的私聊记录。标为「我」的是你（{voice.display_name}）发的，"
        "标为「对方」的是和你聊天的人发的。"
    )
    if opening_cue and not visible_history:
        context.append("目前还没有聊过。")
    previous_at: datetime | None = None
    for line in visible_history:
        if previous_at is not None and (
            separator := history_time_separator(previous_at, line.world_time)
        ):
            context.append(separator)
        local = line.world_time.astimezone(TZ)
        speaker = "我" if line.inbound_seq is None else "对方"
        context.append(
            f"{local.month}月{local.day}日 {_WEEKDAYS[local.weekday()]} {local:%H:%M} {speaker}："
            f"{quote_inline(line.text)}"
        )
        previous_at = line.world_time
    if visible_history and (idle_note := _chat_history_idle_note(visible_history, now)):
        context.append(idle_note)
    return [
        {
            "role": "system",
            "content": f"{voice.fixed_system_prefix}\n\n{_CHAT_OUTPUT_INSTRUCTIONS}",
        },
        {"role": "user", "content": "\n".join(context)},
    ]
