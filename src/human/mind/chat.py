"""The private-chat turn contract and pure prompt assembly."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from json import dumps
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from human.core.clock import TZ
from human.llm.provider import Message
from human.persona.provisional import CORE_PERSONA

MAX_MESSAGE_LENGTH = 40
_HISTORY_LIMIT = 30
_MAX_CALENDAR_MINUTES = (datetime.max - datetime.min) // timedelta(minutes=1)
_WEEKDAYS = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")
_CHAT_OUTPUT_INSTRUCTIONS = (
    "reply 只能填 now（现在回）、later（晚点回）或 seen_no_reply（看到了，先不回）。"
    "选 now 要写 messages，每条短一点，像你平时发的 QQ 消息。"
    "选 later 要在 later_minutes 里写晚几分钟回，填正整数。"
    f"new_details 指向的那条消息不能超过 {MAX_MESSAGE_LENGTH} 个字。\n"
    "聊得正起劲，或者朋友说了件你挺在意的事，你就顺手接两句。"
    "手头走不开、困得眼皮打架，心里又惦记着回，那就等会儿。"
    "话刚好聊完了，或者你今天实在没心思聊，看过也就算啦。"
)
_SYSTEM_PROMPT = f"{CORE_PERSONA}\n\n{_CHAT_OUTPUT_INSTRUCTIONS}"

type NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
type ReplyChoice = Literal["now", "later", "seen_no_reply"]


class MessageDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: NonEmptyText
    text: NonEmptyText


class NewDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message_key: NonEmptyText
    text: NonEmptyText


class ChatOutput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "reply": "now",
                "later_minutes": None,
                "inner_thought": "她问我在干嘛，刚好想摸会儿鱼",
                "messages": [
                    {"key": "m1", "text": "图书馆呢"},
                    {"key": "m2", "text": "我最近常坐二楼靠窗那排"},
                ],
                "new_details": [{"message_key": "m2", "text": "最近常坐图书馆二楼靠窗那排"}],
            }
        },
    )

    reply: ReplyChoice
    later_minutes: Annotated[int, Field(gt=0, le=_MAX_CALENDAR_MINUTES, strict=True)] | None = None
    inner_thought: NonEmptyText
    messages: list[MessageDraft] = Field(default_factory=list)
    new_details: list[NewDetail] = Field(default_factory=list)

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


@dataclass(frozen=True, slots=True)
class ChatLine:
    world_time: datetime
    text: str
    inbound_seq: int | None = None  # None marks a confirmed outbound message.


def build_chat_prompt(
    now: datetime,
    activity: str,
    peer_name: str,
    history: Sequence[ChatLine],
    *,
    read_watermark_seq: int,
    relationship: str | None = None,
) -> list[Message]:
    visible = (
        line
        for line in history
        if line.inbound_seq is None or line.inbound_seq <= read_watermark_seq
    )
    visible_history = sorted(visible, key=lambda line: line.world_time)[-_HISTORY_LIMIT:]
    local_now = now.astimezone(TZ)
    context = [
        f"现在是北京时间 {local_now:%Y年%m月%d日} {_WEEKDAYS[local_now.weekday()]} {local_now:%H:%M}。",
        f"此刻你的状态是{activity}。",
        f"对方叫 {dumps(peer_name, ensure_ascii=False)}。",
    ]
    if relationship is not None:
        context.append(f"你们的关系：{relationship}。")
    context.append("以下是已经看到的私聊记录。")
    for line in visible_history:
        local = line.world_time.astimezone(TZ)
        speaker = "她" if line.inbound_seq is None else "对方"
        context.append(
            f"{local.month}月{local.day}日 {local:%H:%M} {speaker}："
            f"{dumps(line.text, ensure_ascii=False)}"
        )
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(context)},
    ]
