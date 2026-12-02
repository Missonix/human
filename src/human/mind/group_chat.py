"""Pure group-chat context and per-turn structured output contracts."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)
from pydantic.config import JsonDict

from human.core.clock import TZ
from human.llm.provider import Message
from human.mind.chat import (
    _MAX_CALENDAR_MINUTES,
    LiteralText,
    NonEmptyText,
    ReplyChoice,
    describe_world_context,
    history_idle_note,
    history_time_separator,
    quote_inline,
)
from human.persona import CharacterVoice, load_character
from human.world.fast_forward import WorldState

_GROUP_MEMBER_ID = "jiang"
_MESSAGE_ID = re.compile(r"#[1-9][0-9]*")
_DISPLAY_NAME_LINE_BREAK = re.compile(r"[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]")
_DISPLAY_NAME_MENTION_PREFIX = re.compile(r"^(?:@\s*)+")
_DRAFT_INSTRUCTIONS = (
    "用平时群聊的口语短句，想说几个意思再自然拆成几条。"
    "每条 messages 都有唯一的 key（m1、m2 等）、text、reply_to 和 mentions。"
    '需要对着某一条接话时，在 reply_to 填历史里那条消息带 # 的字符串编号，如 "#1"。'
    "需要提醒某个人时，在 mentions 填群成员表上的称呼，不带 @，不填自己的名字。"
    "普通群发保持 reply_to 为 null、mentions 为 []。"
    "要正式提醒对方就用 mentions，正文写 @称呼 只是台词。"
)
_GROUP_INSTRUCTIONS = (
    "你正在看 QQ 群聊。别人正聊得来、你没什么想接时，通常继续看（seen_no_reply）。"
    "有兴趣、被点名、被误会，或者确实有自己的话想说时，就自然接一句。"
    "按你和各个群友的亲疏调整语气和接话意愿。只用群里公开的事实和群聊记录。"
    "分清谁说了什么，不要把一个人的话安到另一个人头上。\n"
    "reply 填 now（现在发）、later（晚点再看）或 seen_no_reply（看到了，先不发）。"
    "选 now 时写至少一条 messages，later_minutes 留 null。"
    "选 later 时在 later_minutes 写正整数分钟，messages 留空。"
    "选 seen_no_reply 时 later_minutes 留 null，messages 留空。"
    "inner_thought 只写一句自然的心里话，这句不会发到群里。\n"
    f"{_DRAFT_INSTRUCTIONS}"
)
_MEMBER_SYSTEM_PROMPT = (
    "你正在扮演一名 QQ 群成员。按你的身份和当前处境在群里接话或开场。"
    "只依据实际群消息和共同知道的事实，不捏造别人的经历、发言或心思。"
    "当眼下处境明确说你认错了发言人，可以在台词里把群里实有的一条话错认成另一个人说的。"
    "群聊台词里不要复述你的人设、关系描述或本拍指令。\n"
    "发言时 reply 选 now，写一到三条 messages。没有合适的话可选 no_reply，messages 留空。"
    "指定了必须提醒的人就选 now。\n"
    f"{_DRAFT_INSTRUCTIONS}"
)


def _normalize_display_name(value: object) -> str:
    if not isinstance(value, str) or _DISPLAY_NAME_LINE_BREAK.search(value):
        raise ValueError("群成员称呼必须是单行文字。")
    return value.strip()


type GroupDisplayName = Annotated[NonEmptyText, BeforeValidator(_normalize_display_name)]


@dataclass(frozen=True, slots=True)
class GroupMember:
    member_id: str
    display_name: str
    relationship: str | None = None  # Only the relationship visible in this group.

    def __post_init__(self) -> None:
        object.__setattr__(self, "member_id", self.member_id.strip())
        object.__setattr__(self, "display_name", _normalize_display_name(self.display_name))


def legacy_group_voice() -> CharacterVoice:
    voice = load_character().voice
    if _GROUP_MEMBER_ID not in voice.group_member_aliases:
        raise ValueError("历史群聊脚本需要角色包声明 jiang 群成员别名。")
    return voice.model_copy(update={"self_member_id": _GROUP_MEMBER_ID})


def _self_ids(voice: CharacterVoice) -> set[str]:
    return {voice.slug, voice.self_member_id, *voice.group_member_aliases}


def validate_group_members(
    members: Sequence[GroupMember], *, voice: CharacterVoice | None = None
) -> None:
    voice = voice if voice is not None else legacy_group_voice()
    member_ids = _self_ids(voice)
    names = {voice.display_name, "我"}
    for member in members:
        if not member.member_id or member.member_id in member_ids:
            raise ValueError(f"群成员 ID 不能为空、重复或使用{voice.display_name}的保留 ID。")
        if not member.display_name or member.display_name in names:
            raise ValueError(f"群成员称呼不能为空、重复或使用「{voice.display_name}」「我」。")
        member_ids.add(member.member_id)
        names.add(member.display_name)
    if any(name.startswith("@") and name[1:].strip() in names for name in names):
        raise ValueError("群成员称呼不能与另一位成员带 @ 的称呼冲突。")


@dataclass(frozen=True, slots=True)
class GroupLine:
    """A sent bubble. Only the character's confirmed send has two absent inbound fields."""

    message_id: str
    world_time: datetime
    text: str
    speaker_id: str | None
    inbound_seq: int | None
    reply_to: str | None = None
    mentions: tuple[str, ...] = ()  # Resolved member IDs, including character aliases.
    group_public: bool = True


@dataclass(frozen=True, slots=True)
class GroupTurnSnapshot:
    members: tuple[GroupMember, ...]
    history: tuple[GroupLine, ...]
    historical_display_names: Mapping[str, str] = field(default_factory=dict, repr=False)
    voice: CharacterVoice = field(default_factory=legacy_group_voice)
    valid_message_ids: frozenset[str] = field(init=False)
    _display_names: Mapping[str, str] = field(init=False, repr=False, compare=False)
    _member_ids: Mapping[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        validate_group_members(self.members, voice=self.voice)
        self_ids = _self_ids(self.voice)
        names = {self.voice.self_member_id: self.voice.display_name}
        names.update((member.member_id, member.display_name) for member in self.members)
        historical: dict[str, str] = {}
        for member_id, display_name in self.historical_display_names.items():
            name = _normalize_display_name(display_name)
            if (
                not isinstance(member_id, str)
                or not member_id.strip()
                or not name
                or name in {self.voice.display_name, "我"}
            ):
                raise ValueError("历史署名必须有成员 ID 和有效称呼。")
            if member_id not in names and member_id not in self_ids:
                historical[member_id] = name
        # Reserve names with or without leading @ so a historical label cannot resolve as a mention.
        used_names = {_DISPLAY_NAME_MENTION_PREFIX.sub("", name) for name in names.values()}
        used_names.add("我")
        for member_id, name in sorted(historical.items()):
            label = name
            ordinal = 0
            while (key := _DISPLAY_NAME_MENTION_PREFIX.sub("", label)) in used_names:
                ordinal += 1
                suffix = str(ordinal) if ordinal > 1 else ""
                label = f"{name}（已退群{suffix}）"
            historical[member_id] = label
            used_names.add(key)
        for line in self.history:
            if line.speaker_id in self_ids or (
                line.speaker_id is not None
                and line.speaker_id not in names
                and line.speaker_id not in historical
            ):
                raise ValueError("可见群消息的 speaker_id 必须有当前称呼或历史署名。")
        object.__setattr__(self, "historical_display_names", MappingProxyType(historical))
        object.__setattr__(self, "_display_names", MappingProxyType(names))
        object.__setattr__(
            self,
            "_member_ids",
            MappingProxyType({name: member_id for member_id, name in names.items()}),
        )
        object.__setattr__(
            self, "valid_message_ids", frozenset(line.message_id for line in self.history)
        )

    @property
    def display_names(self) -> tuple[str, ...]:
        return tuple(self._member_ids)

    def display_name_for(self, speaker_id: str | None) -> str:
        if speaker_id is None or self.is_self(speaker_id):
            return self.voice.display_name
        return self._display_names[speaker_id]

    def is_self(self, member_id: str) -> bool:
        return member_id in _self_ids(self.voice)

    def history_display_name_for(self, speaker_id: str | None) -> str:
        if speaker_id is not None and speaker_id in self.historical_display_names:
            return self.historical_display_names[speaker_id]
        return self.display_name_for(speaker_id)

    def member_id_for(self, display_name: str) -> str:
        return self._member_ids[display_name]


def build_group_snapshot(
    members: Sequence[GroupMember],
    history: Sequence[GroupLine],
    *,
    watermark_seq: int,
    history_limit: int = 30,
    historical_display_names: Mapping[str, str] | None = None,
    voice: CharacterVoice | None = None,
) -> GroupTurnSnapshot:
    """Filter this group's history once, retaining the numbers assigned on send."""
    if type(watermark_seq) is not int or watermark_seq < 0:
        raise ValueError("watermark_seq 必须是非负整数。")
    if type(history_limit) is not int or history_limit <= 0:
        raise ValueError("history_limit 必须是正整数。")
    message_ids: set[str] = set()
    visible: list[GroupLine] = []
    for line in history:
        if not line.group_public:
            continue
        if (line.speaker_id is None) != (line.inbound_seq is None):
            raise ValueError("群友消息必须同时有 speaker_id 和 inbound_seq。")
        if line.inbound_seq is not None and (
            type(line.inbound_seq) is not int or line.inbound_seq < 1
        ):
            raise ValueError("群友消息的 inbound_seq 必须是正整数。")
        if not _MESSAGE_ID.fullmatch(line.message_id) or line.message_id in message_ids:
            raise ValueError("群消息需要唯一的 #编号。")
        message_ids.add(line.message_id)
        if line.inbound_seq is not None and line.inbound_seq > watermark_seq:
            continue
        if line.world_time.utcoffset() is None:
            raise ValueError("群消息时间必须包含时区。")
        visible.append(line)
    visible.sort(key=lambda line: line.world_time.astimezone(UTC))
    return GroupTurnSnapshot(
        tuple(members),
        tuple(visible[-history_limit:]),
        historical_display_names or {},
        voice if voice is not None else legacy_group_voice(),
    )


def text_mention_spans(text: str, display_names: Sequence[str]) -> tuple[tuple[int, int, str], ...]:
    """Locate typed mentions with Python character offsets and canonical names."""
    names = sorted(dict.fromkeys(display_names), key=len, reverse=True)
    if not names:
        return ()
    alternatives = "|".join(
        re.escape(name) + (r"(?![A-Za-z0-9_])" if name[-1:].isascii() else "")
        for name in names
        if name
    )
    if not alternatives:
        return ()
    return tuple(
        (match.start(), match.end(), match[1])
        for match in re.finditer(rf"[@＠][ \t]*({alternatives})", text)
    )


def plain_text_mentions(text: str, display_names: Sequence[str]) -> tuple[str, ...]:
    """Recognize known names typed in a bubble, without creating notifications."""
    return tuple(dict.fromkeys(name for _, _, name in text_mention_spans(text, display_names)))


class GroupMessageDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: NonEmptyText
    text: LiteralText
    reply_to: str | None = None
    mentions: list[str] = Field(default_factory=list)
    _mention_member_ids: tuple[str, ...] = PrivateAttr(default=())

    @field_validator("reply_to", mode="before")
    @classmethod
    def _parse_reply_to(cls, value: object) -> object:
        if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
            return str(value)
        return value

    @property
    def mention_member_ids(self) -> tuple[str, ...]:
        return self._mention_member_ids


class _GroupDrafts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    messages: list[GroupMessageDraft] = Field(default_factory=list)
    _normalizations: dict[str, int] = PrivateAttr(
        default_factory=lambda: {
            "reply_to_hash_normalized": 0,
            "mention_at_normalized": 0,
            "mention_deduped": 0,
            "plain_text_at_only": 0,
        }
    )

    @property
    def normalizations(self) -> dict[str, int]:
        return dict(self._normalizations)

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
    def _validate_keys(self) -> Self:
        if len({draft.key for draft in self.messages}) != len(self.messages):
            raise ValueError("每条消息的 key 必须唯一。")
        return self

    def _normalize_targets(self, snapshot: GroupTurnSnapshot, speaker_id: str | None) -> None:
        self_name = snapshot.display_name_for(speaker_id)
        display_names = snapshot.display_names
        allowed_names = set(display_names) - {self_name}
        counts = dict(self._normalizations)
        counts["plain_text_at_only"] = 0
        normalized = [draft.model_copy() for draft in self.messages]
        for draft in normalized:
            if draft.reply_to is not None:
                target = draft.reply_to.strip()
                if target not in snapshot.valid_message_ids:
                    if f"#{target}" not in snapshot.valid_message_ids:
                        raise ValueError("reply_to 必须是本轮可见的消息编号。")
                    target = f"#{target}"
                    counts["reply_to_hash_normalized"] += 1
                draft.reply_to = target

            mentions: dict[str, str] = {}
            for mention in draft.mentions:
                name = mention.strip()
                if name not in display_names and name.startswith("@"):
                    name = name[1:].strip()
                    if name in allowed_names:
                        counts["mention_at_normalized"] += 1
                if name not in allowed_names:
                    raise ValueError("mentions 必须填写本轮可见的其他群成员的唯一称呼。")
                if name in mentions:
                    counts["mention_deduped"] += 1
                else:
                    mentions[name] = snapshot.member_id_for(name)
            draft.mentions = list(mentions)
            draft._mention_member_ids = tuple(mentions.values())
            counts["plain_text_at_only"] += sum(
                name not in mentions for name in plain_text_mentions(draft.text, display_names)
            )
        self.messages = normalized
        self._normalizations = counts


class GroupChatOutput(_GroupDrafts):
    reply: ReplyChoice
    later_minutes: Annotated[int, Field(gt=0, le=_MAX_CALENDAR_MINUTES, strict=True)] | None = None
    inner_thought: NonEmptyText

    @model_validator(mode="after")
    def _validate_choice(self) -> Self:
        if self.reply == "now" and not self.messages:
            raise ValueError("现在发时，messages 至少要有一条消息。")
        if self.reply != "now" and self.messages:
            raise ValueError("只有现在发才填写 messages。")
        if (self.reply == "later") != (self.later_minutes is not None):
            raise ValueError("只有晚点再看才填写 later_minutes，且必须是正整数。")
        return self


class GroupMemberOutput(_GroupDrafts):
    reply: Literal["now", "no_reply"] = "now"

    @model_validator(mode="after")
    def _validate_choice(self) -> Self:
        if self.reply == "now" and not 1 <= len(self.messages) <= 3:
            raise ValueError("群友选择 now 时需要发 1–3 条消息。")
        if self.reply == "no_reply" and self.messages:
            raise ValueError("群友选择 no_reply 时不发消息。")
        return self


def _draft_example(required_mention: str | None = None) -> JsonDict:
    return {
        "key": "m1",
        "text": "嗯我看看",
        "reply_to": None,
        "mentions": [required_mention] if required_mention is not None else [],
    }


def group_chat_output_for(snapshot: GroupTurnSnapshot) -> type[GroupChatOutput]:
    """Bind the candidate output schema to what the character sees in this turn."""
    example: JsonDict = {
        "reply": "now",
        "later_minutes": None,
        "inner_thought": "我也想看看",
        "messages": [_draft_example()],
    }

    class SnapshotGroupChatOutput(GroupChatOutput):
        model_config = ConfigDict(json_schema_extra={"example": example})

        @model_validator(mode="after")
        def _validate_targets(self) -> Self:
            self._normalize_targets(snapshot, None)
            return self

    return SnapshotGroupChatOutput


def _validate_required_mention(
    snapshot: GroupTurnSnapshot, speaker: str, required_mention: str | None
) -> None:
    if required_mention is not None and (
        required_mention == speaker or required_mention not in snapshot.display_names
    ):
        raise ValueError("指定提醒的人必须是另一位群成员。")


def _actor_name(snapshot: GroupTurnSnapshot, speaker_id: str) -> str:
    if speaker_id is None or snapshot.is_self(speaker_id):
        raise ValueError("群友发言人必须是当前群成员。")
    try:
        return snapshot.display_name_for(speaker_id)
    except KeyError:
        raise ValueError("群友发言人必须是当前群成员。") from None


def group_member_output_for(
    snapshot: GroupTurnSnapshot, speaker_id: str, *, required_mention: str | None = None
) -> type[GroupMemberOutput]:
    """Bind all group actor bubbles to the same visible numbers and speaker."""
    speaker = _actor_name(snapshot, speaker_id)
    _validate_required_mention(snapshot, speaker, required_mention)
    required_id = snapshot.member_id_for(required_mention) if required_mention is not None else None
    example: JsonDict = {
        "reply": "now",
        "messages": [_draft_example(required_mention)],
    }

    class SnapshotGroupMemberOutput(GroupMemberOutput):
        model_config = ConfigDict(json_schema_extra={"example": example})

        @model_validator(mode="after")
        def _validate_targets(self) -> Self:
            self._normalize_targets(snapshot, speaker_id)
            if required_id is not None and (
                self.reply != "now"
                or not any(required_id in draft.mention_member_ids for draft in self.messages)
            ):
                raise ValueError("本拍必须发送消息并在 mentions 中填写指定收件人。")
            return self

    return SnapshotGroupMemberOutput


def _history_lines(
    snapshot: GroupTurnSnapshot, now: datetime, *, speaker_id: str | None
) -> list[str]:
    self_name = snapshot.display_name_for(speaker_id)
    rows = [
        f"以下是群内可见的记录。标为「我」的是你（{self_name}）发的，"
        "其余按群成员称呼和 #编号标注，每个气泡都有自己的编号。"
    ]
    if not snapshot.history:
        rows.append("目前没有可见的群消息。")
        return rows

    visible = {line.message_id: line for line in snapshot.history}
    historical_and_current_ids = {snapshot.member_id_for(name) for name in snapshot.display_names}
    historical_and_current_ids.update(snapshot.historical_display_names)
    previous_at: datetime | None = None
    for line in snapshot.history:
        if previous_at is not None and (
            separator := history_time_separator(previous_at, line.world_time)
        ):
            rows.append(separator)
        local = line.world_time.astimezone(TZ)
        speaker = (
            "我"
            if line.speaker_id == speaker_id
            else snapshot.history_display_name_for(line.speaker_id)
        )
        row = f"{local.month}月{local.day}日 {local:%H:%M} {line.message_id} {speaker}：{quote_inline(line.text)}"
        metadata: list[str] = []
        if line.reply_to is not None and (target := visible.get(line.reply_to)) is not None:
            metadata.append(
                f"引用 {target.message_id} {snapshot.history_display_name_for(target.speaker_id)}"
            )
        metadata.extend(
            f"@{snapshot.history_display_name_for(member_id)}"
            for member_id in line.mentions
            if member_id in historical_and_current_ids or snapshot.is_self(member_id)
        )
        if metadata:
            row += f"（{'，'.join(metadata)}）"
        rows.append(row)
        previous_at = line.world_time

    if idle := history_idle_note(snapshot.history[-1].world_time, now, subject="上一条群消息"):
        rows.append(idle)
    return rows


def _public_context(now: datetime, group_name: str, public_context: str | None) -> list[str]:
    rows = [
        f"现在是北京时间 {now.astimezone(TZ):%Y年%m月%d日 %H:%M}。",
        f"群名：{quote_inline(group_name)}。",
    ]
    if public_context:
        rows.append(f"群里共同知道：{quote_inline(public_context)}。")
    return rows


def group_cue_text(cue: str | None, *, observed_at: datetime | None = None) -> str | None:
    if observed_at is None:
        return f"眼下的情况：{quote_inline(cue)}" if cue else None
    reminder = "现在到了上次决定晚点再想的时间。"
    if not cue:
        return reminder
    local = observed_at.astimezone(TZ)
    return (
        f"{reminder}\n你在 {local.month}月{local.day}日 {local:%H:%M} 看到的情况："
        f"{quote_inline(cue)}"
    )


def build_group_prompt(
    now: datetime,
    activity: str,
    group_name: str,
    snapshot: GroupTurnSnapshot,
    *,
    cue: str | None = None,
    observed_at: datetime | None = None,
    public_context: str | None = None,
    voice: CharacterVoice | None = None,
    world_context: WorldState | str | None = None,
) -> list[Message]:
    voice = snapshot.voice if voice is None else voice
    if voice.slug != snapshot.voice.slug or voice.display_name != snapshot.voice.display_name:
        raise ValueError("群聊提示词与可见快照必须使用同一角色。")
    rows = _public_context(now, group_name, public_context)
    rows.append("你此刻没什么事。" if activity == "空闲" else f"你此刻在{activity}。")
    if near_context := describe_world_context(voice, world_context):
        rows.append(near_context)
    rows.append("群成员：")
    for member in snapshot.members:
        relation = f"（{quote_inline(member.relationship)}）" if member.relationship else ""
        rows.append(f"- {quote_inline(member.display_name)}{relation}")
    if cue_text := group_cue_text(cue, observed_at=observed_at):
        rows.append(cue_text)
    rows.extend(_history_lines(snapshot, now, speaker_id=None))
    return [
        {"role": "system", "content": f"{voice.fixed_system_prefix}\n\n{_GROUP_INSTRUCTIONS}"},
        {"role": "user", "content": "\n".join(rows)},
    ]


def build_group_member_prompt(
    now: datetime,
    group_name: str,
    snapshot: GroupTurnSnapshot,
    *,
    speaker_id: str,
    persona: str,
    member_relations: Mapping[str, str],
    motivation: str,
    public_context: str | None = None,
    required_mention: str | None = None,
    target_message_ids: Sequence[str] = (),
) -> list[Message]:
    speaker = _actor_name(snapshot, speaker_id)
    _validate_required_mention(snapshot, speaker, required_mention)
    rows = _public_context(now, group_name, public_context)
    rows.extend(
        (
            f"这拍你是 {quote_inline(speaker)}。",
            f"群成员：{'、'.join(map(quote_inline, snapshot.display_names))}。",
            f"你的身份和说话风格：{quote_inline(persona)}",
        )
    )
    for member_id, description in member_relations.items():
        name = snapshot.display_name_for(member_id)
        rows.append(f"你所知与 {quote_inline(name)} 的关系：{quote_inline(description)}")
    rows.append(f"你此刻的处境：{quote_inline(motivation)}")
    targets = [target for target in target_message_ids if target in snapshot.valid_message_ids]
    if targets:
        rows.append(f"这拍可接的群消息：{'、'.join(targets)}。按实际记录选择是否引用。")
    if required_mention is not None:
        rows.append(
            f"这拍要在群里提醒 {quote_inline(required_mention)}，reply 选 now，"
            "在发出的那条消息的 mentions 里填写这个称呼。"
        )
    rows.extend(_history_lines(snapshot, now, speaker_id=speaker_id))
    return [
        {"role": "system", "content": _MEMBER_SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(rows)},
    ]
