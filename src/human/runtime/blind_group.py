"""Run independent multi-member group timelines and produce blind review materials."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from itertools import groupby
from pathlib import Path
from re import IGNORECASE, Pattern, escape
from re import compile as compile_pattern
from string import ascii_uppercase
from typing import Literal, NotRequired, Self, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator

from human.config import Config
from human.core.clock import TZ, RealClock
from human.core.errors import ConfigError, LLMFailure
from human.core.ids import new_trace_id
from human.core.rng import Rng
from human.expression.chat import split_messages
from human.llm.provider import Message, Provider
from human.llm.service import LLM
from human.mind.chat import ChatOutput, MessageDraft, NonEmptyText, ReplyChoice
from human.mind.group_chat import (
    GroupDisplayName,
    GroupLine,
    GroupMember,
    GroupMessageDraft,
    GroupTurnSnapshot,
    build_group_member_prompt,
    build_group_prompt,
    build_group_snapshot,
    group_chat_output_for,
    group_cue_text,
    group_member_output_for,
    legacy_group_voice,
    text_mention_spans,
    validate_group_members,
)
from human.persona import CharacterVoice
from human.runtime.blind import (
    _HISTORICAL_CHARACTER,
    _Billing,
    _BlindScript,
    _load_script_models,
    _publish_results,
    _read_billing,
    _reserve_output_directory,
    _Round,
    _run_chain_workers,
    _script_voice,
    _technical_result,
    _validate_models,
)
from human.runtime.blind_interactive import (
    DEFAULT_PEER_MODEL,
    _AttemptKind,
    _Beat,
    _Cost,
    _duration,
    _item_prefix,
    _mask_bubbles,
    _private_echo_pattern,
)
from human.runtime.schedule import character_activity_at

_ROOT = Path(__file__).resolve().parents[3]
_SCRIPTS = _ROOT / "tests" / "fixtures" / "blind_group"
_VAR_ROOT = _ROOT / "var" / "blind"
DEFAULT_MEMBER_MODEL = DEFAULT_PEER_MODEL
_HISTORY_LIMIT = 200

type _OpportunityKind = Literal["side_conversation", "public_topic", "mention"]
type _Role = Literal["candidate", "member"]
type _LaterStatus = Literal[
    "reconsidered", "superseded", "stopped_after_reconsider", "pending_at_end", "aborted"
]
type _ItemKind = Literal[
    "peer_message",
    "character_message",
    "character_decision",
    "gap",
    "cue",
    "skipped",
    "superseded",
    "peer_failed",
    "candidate_failed",
]
_OPPORTUNITY_KINDS: tuple[_OpportunityKind, ...] = ("side_conversation", "public_topic", "mention")
_ROLES: tuple[_Role, ...] = ("candidate", "member")
_NORMALIZATIONS = (
    "reply_to_hash_normalized",
    "mention_at_normalized",
    "mention_deduped",
    "plain_text_at_only",
)


class _Member(BaseModel):
    model_config = ConfigDict(extra="forbid")

    member_id: NonEmptyText
    display_name: GroupDisplayName
    public_relation: NonEmptyText
    persona: NonEmptyText
    member_relations: dict[NonEmptyText, NonEmptyText] = Field(default_factory=dict)

    def public(self) -> GroupMember:
        return GroupMember(self.member_id, self.display_name, self.public_relation)


class _MemberBeat(_Beat):
    speaker_id: NonEmptyText
    motivation: NonEmptyText
    opportunity: _OpportunityKind
    cue: NonEmptyText | None = None
    target_beat_id: NonEmptyText | None = None
    target_role: _Role = "member"
    when_target_missing: Literal["continue", "skip"] = "continue"
    required_mention: NonEmptyText | None = None


class _Script(_BlindScript):
    title: NonEmptyText
    shared_context: NonEmptyText | None = None
    members: list[_Member] = Field(min_length=2)
    beats: list[_MemberBeat] = Field(min_length=2)

    @property
    def voice(self) -> CharacterVoice:
        return legacy_group_voice() if self.character == _HISTORICAL_CHARACTER else super().voice

    @model_validator(mode="after")
    def _validate_script(self) -> Self:
        voice = self.voice
        validate_group_members(tuple(member.public() for member in self.members), voice=voice)
        self_ids = {voice.slug, voice.self_member_id, *voice.group_member_aliases}
        member_ids = {member.member_id for member in self.members}
        for member in self.members:
            known = (member_ids - {member.member_id}) | self_ids
            if not member.member_relations.keys() <= known:
                raise ValueError("群友的关系说明必须指向其他已知成员。")

        seen: set[str] = set()
        previous_utc: datetime | None = None
        for beat in self.beats:
            if beat.id in seen or beat.speaker_id not in member_ids:
                raise ValueError("群聊节拍 ID 必须唯一，发言人必须是已知群友。")
            if beat.target_beat_id is not None and beat.target_beat_id not in seen:
                raise ValueError("target_beat_id 必须指向先前的节拍。")
            if beat.target_beat_id is None and (
                beat.target_role != "member" or beat.when_target_missing == "skip"
            ):
                raise ValueError("没有目标节拍时不能指定目标角色或缺失时跳过。")
            if (beat.required_mention is not None) != (beat.opportunity == "mention") or (
                beat.required_mention is not None and beat.required_mention not in self_ids
            ):
                raise ValueError(f"点名机会必须指定{voice.display_name}为固定收件人。")
            try:
                if beat.at is not None:
                    at_utc = beat.at.astimezone(UTC)
                else:
                    if previous_utc is None:
                        raise ValueError("首拍必须填写 at。")
                    assert beat.advance_minutes is not None
                    at_utc = previous_utc + timedelta(minutes=beat.advance_minutes)
                beat.at, beat.advance_minutes = at_utc.astimezone(TZ), None
            except OverflowError:
                raise ValueError("群聊节拍时间超出有效范围。") from None
            if previous_utc is not None and at_utc <= previous_utc:
                raise ValueError("群聊节拍时间必须严格递增。")
            previous_utc = at_utc
            seen.add(beat.id)

        if self.beats[-1].time.date() <= self.beats[0].time.date():
            raise ValueError("动态群聊剧本至少要跨北京时间两天。")
        return self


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


@dataclass(frozen=True, slots=True)
class _Item:
    kind: _ItemKind
    beat_id: str
    at: datetime
    text: str
    attempt_kind: _AttemptKind
    line: GroupLine | None = None
    index: int | None = None


@dataclass(slots=True)
class _Attempt:
    beat_id: str
    at: datetime
    kind: _AttemptKind
    role: _Role
    result: _Round = field(default_factory=lambda: _Round(new_trace_id()))
    member_reply: Literal["now", "no_reply"] | None = None


@dataclass(slots=True)
class _Opportunity:
    beat: _MemberBeat
    actual_kind: _OpportunityKind | None = None
    mention_message_ids: frozenset[str] = frozenset()
    initial: ReplyChoice | None = None
    reconsider: ReplyChoice | None = None
    later_status: _LaterStatus | None = None
    spoke: bool = False
    directed: bool = False


@dataclass(frozen=True, slots=True)
class _LaterFollowup:
    origin: _Opportunity
    # None leaves no timer: either the deadline is past the scene or revisiting has stopped.
    due_at: datetime | None


@dataclass(slots=True)
class _Chain:
    members: tuple[GroupMember, ...]
    opportunities: dict[str, _Opportunity]
    model_names: Pattern[str]
    voice: CharacterVoice
    items: list[_Item] = field(default_factory=list)
    history: list[GroupLine] = field(default_factory=list)
    attempts: list[_Attempt] = field(default_factory=list)
    sent_by_beat: dict[tuple[str, _Role], list[GroupLine]] = field(default_factory=dict)
    normalizations: dict[_Role, Counter[str]] = field(
        default_factory=lambda: {role: Counter() for role in _ROLES}
    )
    later_followup: _LaterFollowup | None = None
    inbound_seq: int = 0
    member_aborted: bool = False

    def snapshot(self) -> GroupTurnSnapshot:
        return build_group_snapshot(
            self.members,
            self.history,
            watermark_seq=self.inbound_seq,
            history_limit=_HISTORY_LIMIT,
            voice=self.voice,
        )

    def add(
        self,
        kind: _ItemKind,
        beat_id: str,
        at: datetime,
        text: str,
        attempt_kind: _AttemptKind = "initial",
        *,
        line: GroupLine | None = None,
        index: int | None = None,
    ) -> None:
        if self.items and at.astimezone(UTC) > (previous := self.items[-1].at).astimezone(UTC):
            days = (at.date() - previous.date()).days
            elapsed = at.astimezone(UTC) - previous.astimezone(UTC)
            gap = "次日" if days == 1 else (f"{days} 天后" if days else f"{_duration(elapsed)}后")
            self.items.append(_Item("gap", beat_id, at, gap, attempt_kind))
        self.items.append(_Item(kind, beat_id, at, text, attempt_kind, line, index))

    def send(
        self,
        beat_id: str,
        at: datetime,
        drafts: Sequence[GroupMessageDraft],
        *,
        speaker_id: str | None,
        attempt_kind: _AttemptKind = "initial",
        private: Pattern[str] | None = None,
    ) -> list[GroupLine]:
        # The splitter uses only keys and texts. Direction stays on the original group drafts.
        parts = split_messages(
            ChatOutput.model_construct(
                messages=[
                    MessageDraft.model_construct(key=draft.key, text=draft.text) for draft in drafts
                ],
            )
        )
        draft_by_key = {draft.key: draft for draft in drafts}
        texts = [part.text for part in parts]
        if private is not None:
            texts = list(_mask_bubbles(texts, private))
        texts = list(_mask_bubbles(texts, self.model_names))
        sent: list[GroupLine] = []
        role: _Role = "candidate" if speaker_id is None else "member"
        kind: _ItemKind = "character_message" if speaker_id is None else "peer_message"
        for index, (part, text) in enumerate(zip(parts, texts, strict=True), start=1):
            draft = draft_by_key.pop(part.source_message_key, None)
            if speaker_id is not None:
                self.inbound_seq += 1
            line = GroupLine(
                message_id=f"#{len(self.history) + 1}",
                world_time=at.astimezone(UTC),
                text=text,
                speaker_id=speaker_id,
                inbound_seq=self.inbound_seq if speaker_id is not None else None,
                reply_to=draft.reply_to if draft is not None else None,
                mentions=draft.mention_member_ids if draft is not None else (),
            )
            self.history.append(line)
            sent.append(line)
            self.add(kind, beat_id, at, text, attempt_kind, line=line, index=index)
        self.sent_by_beat[beat_id, role] = sent
        return sent


async def _probe[Output: BaseModel](
    chain: _Chain,
    llm: LLM,
    model: str,
    attempt: _Attempt,
    schema: type[Output],
    prompt: list[Message],
) -> Output | None:
    chain.attempts.append(attempt)
    try:
        response = await llm.probe(
            route="chat",
            model=model,
            output=schema,
            messages=prompt,
            trace_id=attempt.result.trace_id,
            on_dispatched=attempt.result.mark_dispatched,
        )
    except LLMFailure as error:
        attempt.result.error = type(error).__name__
        return None
    return response.output if attempt.result.dispatched else None


async def _member_turn(
    chain: _Chain, llm: LLM, script: _Script, model: str, beat: _MemberBeat, actor: _Member
) -> list[GroupLine]:
    snapshot = chain.snapshot()
    target_ids: list[str] = []
    if beat.target_beat_id is not None:
        target_ids = [
            line.message_id
            for line in chain.sent_by_beat.get((beat.target_beat_id, beat.target_role), ())
            if line.message_id in snapshot.valid_message_ids
        ]
        if not target_ids and beat.when_target_missing == "skip":
            chain.add("skipped", beat.id, beat.time, "（目标节拍没有可见消息）")
            return []

    required = chain.voice.display_name if beat.required_mention is not None else None
    prompt = build_group_member_prompt(
        beat.time,
        script.title,
        snapshot,
        speaker_id=beat.speaker_id,
        persona=actor.persona,
        member_relations=actor.member_relations,
        motivation=beat.motivation,
        public_context=script.shared_context,
        required_mention=required,
        target_message_ids=target_ids,
    )
    attempt = _Attempt(beat.id, beat.time, "initial", "member")
    output = await _probe(
        chain,
        llm,
        model,
        attempt,
        group_member_output_for(snapshot, beat.speaker_id, required_mention=required),
        prompt,
    )
    if output is None:
        chain.member_aborted = True
        chain.add("peer_failed", beat.id, beat.time, "（群友生成失败，本版本中止评分）")
        return []
    chain.normalizations["member"].update(output.normalizations)
    attempt.member_reply = output.reply
    if output.reply == "no_reply":
        chain.add("skipped", beat.id, beat.time, "（群友未发消息）")
        return []
    private = _private_echo_pattern(
        (actor.persona, *actor.member_relations.values(), beat.motivation)
    )
    return chain.send(
        beat.id, beat.time, output.messages, speaker_id=actor.member_id, private=private
    )


async def _candidate_turn(
    chain: _Chain,
    llm: LLM,
    config: Config,
    script: _Script,
    model: str,
    opportunity: _Opportunity,
    at: datetime,
    kind: _AttemptKind,
) -> None:
    beat = opportunity.beat
    snapshot = chain.snapshot()
    observed_at = beat.time if kind == "reconsider" else None
    cue = beat.cue if observed_at is None else group_cue_text(beat.cue, observed_at=observed_at)
    if cue is not None:
        chain.add("cue", beat.id, at, cue, kind)
    attempt = _Attempt(beat.id, at, kind, "candidate")
    prompt = build_group_prompt(
        at,
        character_activity_at(at, config.character_pack),
        script.title,
        snapshot,
        cue=beat.cue,
        observed_at=observed_at,
        public_context=script.shared_context,
    )
    output = await _probe(chain, llm, model, attempt, group_chat_output_for(snapshot), prompt)
    if output is None:
        chain.add("candidate_failed", beat.id, at, f"（{chain.voice.display_name}生成失败）", kind)
        return

    chain.normalizations["candidate"].update(output.normalizations)
    attempt.result.reply = output.reply
    if kind == "initial":
        opportunity.initial = output.reply
    else:
        opportunity.reconsider = output.reply

    if output.reply == "now":
        sent = chain.send(beat.id, at, output.messages, speaker_id=None, attempt_kind=kind)
        opportunity.spoke = True
        if opportunity.mention_message_ids:
            opportunity.directed = any(
                beat.speaker_id in line.mentions or line.reply_to in opportunity.mention_message_ids
                for line in sent
            )
        return

    decision = "选择不发"
    if output.reply == "later":
        minutes = output.later_minutes
        assert minutes is not None
        decision = f"选择晚 {minutes} 分钟再想"
        due_at = None
        if kind == "reconsider":
            opportunity.later_status = "stopped_after_reconsider"
            decision += "（复议后停止追踪）"
        else:
            at_utc = at.astimezone(UTC)
            remaining = script.beats[-1].time.astimezone(UTC) - at_utc
            if minutes <= remaining // timedelta(minutes=1):
                due_at = (at_utc + timedelta(minutes=minutes)).astimezone(TZ)
        chain.later_followup = _LaterFollowup(opportunity, due_at)
    chain.add("character_decision", beat.id, at, decision, kind)


async def _probe_chain(
    llm: LLM,
    config: Config,
    script: _Script,
    model: str,
    member_model: str,
    model_names: Pattern[str],
) -> _Chain:
    actors = {member.member_id: member for member in script.members}
    chain = _Chain(
        tuple(member.public() for member in script.members),
        {beat.id: _Opportunity(beat) for beat in script.beats},
        model_names,
        script.voice,
    )

    async def reconsider(followup: _LaterFollowup) -> None:
        assert followup.due_at is not None
        chain.later_followup = None
        followup.origin.later_status = "reconsidered"
        await _candidate_turn(
            chain, llm, config, script, model, followup.origin, followup.due_at, "reconsider"
        )

    for beat in script.beats:
        at_utc = beat.time.astimezone(UTC)
        followup = chain.later_followup
        if followup and followup.due_at and followup.due_at.astimezone(UTC) < at_utc:
            await reconsider(followup)

        incoming = await _member_turn(
            chain, llm, script, member_model, beat, actors[beat.speaker_id]
        )
        followup = chain.later_followup
        if chain.member_aborted:
            if followup and followup.origin.later_status is None:
                followup.origin.later_status = "aborted"
            break
        if incoming:
            if followup:
                origin = followup.origin
                text = (
                    "（复议后再次选择晚点，新群消息已推进对话）"
                    if origin.later_status == "stopped_after_reconsider"
                    else "（复议机会被新群消息取代）"
                )
                origin.later_status = "superseded"
                chain.later_followup = None
                chain.add("superseded", origin.beat.id, beat.time, text, "reconsider")
            opportunity = chain.opportunities[beat.id]
            opportunity.mention_message_ids = frozenset(
                line.message_id for line in incoming if chain.voice.self_member_id in line.mentions
            )
            opportunity.actual_kind = (
                "mention" if opportunity.mention_message_ids else beat.opportunity
            )
            await _candidate_turn(
                chain, llm, config, script, model, opportunity, beat.time, "initial"
            )
        elif followup and followup.due_at and followup.due_at.astimezone(UTC) == at_utc:
            await reconsider(followup)
    followup = chain.later_followup
    if followup and followup.origin.later_status is None:
        followup.origin.later_status = "pending_at_end"
    chain.later_followup = None
    return chain


class _ReplyPreview(TypedDict):
    speaker: str
    text: str


class _BodyPart(TypedDict):
    text: str
    mention: bool


class _ReviewItem(TypedDict):
    kind: _ItemKind
    beat_id: str
    at: str
    text: str
    attempt_kind: _AttemptKind
    id: NotRequired[str]
    index: NotRequired[int]
    message_id: NotRequired[str]
    speaker: NotRequired[str]
    mentions: NotRequired[list[str]]
    plain_mentions: NotRequired[list[str]]
    body_parts: NotRequired[list[_BodyPart]]
    reply_to: NotRequired[str | None]
    reply_to_preview: NotRequired[_ReplyPreview | None]


class _ReviewVersion(TypedDict):
    peer_aborted: bool
    items: list[_ReviewItem]


class _ReviewBeat(TypedDict):
    id: str
    label: str
    at: str


class _ReviewScript(TypedDict):
    id: str
    title: str
    relation: str
    shared_context: str | None
    beats: list[_ReviewBeat]
    versions: dict[str, _ReviewVersion]


def _review_items(
    script_id: str, letter: str, chain: _Chain, model_names: Pattern[str]
) -> list[_ReviewItem]:
    def safe(text: str) -> str:
        return model_names.sub("…", text)

    character_name = safe(chain.voice.display_name)
    names = {member.member_id: safe(member.display_name) for member in chain.members}
    names[chain.voice.self_member_id] = character_name
    display_names = tuple(names.values())
    # Every preview refers back to a message from this already-redacted version.
    texts = _mask_bubbles([line.text for line in chain.history], model_names)
    bubbles: dict[str, _ReplyPreview] = {
        line.message_id: {
            "speaker": character_name if line.speaker_id is None else names[line.speaker_id],
            "text": text,
        }
        for line, text in zip(chain.history, texts, strict=True)
    }
    public = []
    for item in chain.items:
        visible: _ReviewItem = {
            "kind": item.kind,
            "beat_id": item.beat_id,
            "at": item.at.isoformat(),
            "text": safe(item.text),
            "attempt_kind": item.attempt_kind,
        }
        if item.line is not None:
            line = item.line
            bubble = bubbles[line.message_id]
            mentions = [names[member_id] for member_id in line.mentions]
            visible["text"] = bubble["text"]
            visible["speaker"] = bubble["speaker"]
            visible["message_id"] = line.message_id
            visible["reply_to"] = line.reply_to
            visible["reply_to_preview"] = None if line.reply_to is None else bubbles[line.reply_to]
            visible["mentions"] = mentions
            spans = text_mention_spans(bubble["text"], display_names)
            visible["plain_mentions"] = list(dict.fromkeys(name for _, _, name in spans))
            parts = _body_parts(bubble["text"], mentions, spans)
            if parts:
                visible["body_parts"] = parts
        if item.kind in ("character_message", "character_decision"):
            prefix = _item_prefix(script_id, letter, item.beat_id, item.attempt_kind)
            suffix = f"m{item.index}" if item.index is not None else "decision"
            visible["id"] = f"{prefix}/{suffix}"
            if item.index is not None:
                visible["index"] = item.index
        public.append(visible)
    return public


def _body_parts(
    text: str, mentions: Sequence[str], spans: Sequence[tuple[int, int, str]]
) -> list[_BodyPart]:
    parts: list[_BodyPart] = []
    cursor = 0
    remaining = set(mentions)
    for start, end, name in spans:
        if name not in remaining:
            continue
        remaining.remove(name)
        if start > cursor:
            parts.append({"text": text[cursor:start], "mention": False})
        parts.append({"text": text[start:end], "mention": True})
        cursor = end
    if parts and cursor < len(text):
        parts.append({"text": text[cursor:], "mention": False})
    return parts


_MARKDOWN_BUBBLE_ESCAPES = str.maketrans(
    {char: f"\\{char}" for char in r"\`*_[]<>~"} | {"&": "&amp;"}
)
_MARKDOWN_BUBBLE_BREAK = compile_pattern(r"(?:\r\n?|\n)([ \t]*)")


def _markdown_message_text(text: str) -> str:
    # Keep continuation text inline so CommonMark cannot turn it into a block.
    return _MARKDOWN_BUBBLE_BREAK.sub(
        lambda match: "<br>" + "&nbsp;" * len(match[1].expandtabs()),
        text.translate(_MARKDOWN_BUBBLE_ESCAPES),
    )


def _markdown_reminder(text: str) -> str:
    delimiter = "`"
    while delimiter in text:
        delimiter += "`"
    padding = " " if len(delimiter) > 1 else ""
    return f"{delimiter}{padding}{text}{padding}{delimiter}"


def _markdown_bubble_text(item: _ReviewItem) -> str:
    reminders = [
        _markdown_reminder(f"@{name}")
        for name in item["mentions"]
        if name not in item["plain_mentions"]
    ]
    body_parts = item.get("body_parts")
    if body_parts is None:
        body_parts = [{"text": item["text"], "mention": False}]
    body = []
    # Adjacent reminders share a span so the Markdown delimiters stay separate.
    for formal, parts in groupby(body_parts, key=lambda part: part["mention"]):
        text = "".join(part["text"] for part in parts)
        body.append(_markdown_reminder(text) if formal else _markdown_message_text(text))
    return " ".join((*reminders, "".join(body)))


def _review_markdown(
    scripts: Sequence[_ReviewScript],
    letters: Sequence[str],
    voice: CharacterVoice,
    model_names: Pattern[str],
) -> str:
    display_name = model_names.sub("…", voice.display_name)
    title_name = "姜姜" if voice.slug == _HISTORICAL_CHARACTER else display_name
    lines = [f"# {title_name}群聊盲评", "", "用行内代码标记的 @ 表示正式提醒。"]
    for script in scripts:
        lines.extend((f"\n## {script['title']}（{script['id']}）", f"\n{script['relation']}"))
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
                at = item["at"][:16].replace("T", " ")
                text = item["text"].replace("\n", "\n  ")
                if (message_id := item.get("message_id")) is not None:
                    speaker = item["speaker"]
                    lines.append(f"- {at} {message_id} {speaker}　{_markdown_bubble_text(item)}")
                    if (preview := item["reply_to_preview"]) is not None:
                        reference = _markdown_message_text(preview["text"])
                        lines.append(f"  - ↪ {item['reply_to']} {preview['speaker']}：{reference}")
                elif item["kind"] == "character_decision":
                    lines.append(f"- {at} {display_name}　{text}")
                else:
                    lines.append(f"- {at} {text}")
            if not version["peer_aborted"]:
                lines.append("\n评分 ______\n")
    return "\n".join(lines) + "\n"


def _rate(numerator: int, denominator: int) -> str:
    return f"{numerator}/{denominator}" if denominator else f"{numerator}/{denominator}（未覆盖）"


def _later_stats(opportunities: Sequence[_Opportunity]) -> dict[str, int]:
    statuses = Counter(op.later_status for op in opportunities if op.initial == "later")
    return {
        "later": statuses.total(),
        "superseded_later": statuses["superseded"],
        "stopped_after_reconsider": statuses["stopped_after_reconsider"],
        "pending_later_at_end": statuses["pending_at_end"],
        "reconsidered_later": statuses["reconsidered"],
        "aborted_later": statuses["aborted"],
    }


def _opportunity_stats(opportunities: Sequence[_Opportunity]) -> dict[str, object]:
    initial = Counter(op.initial for op in opportunities)
    reconsider = Counter(op.reconsider for op in opportunities)
    categories = {}
    for kind in _OPPORTUNITY_KINDS:
        actual = [op for op in opportunities if op.actual_kind == kind]
        eligible = [
            op
            for op in actual
            if op.initial is not None
            and (op.later_status != "reconsidered" or op.reconsider is not None)
        ]
        spoke = sum(op.spoke for op in eligible)
        seen_no_reply = sum((op.reconsider or op.initial) == "seen_no_reply" for op in eligible)
        counts = {
            "source": "actual_structured_mention" if kind == "mention" else "planned_beat_spoke",
            "planned": sum(op.beat.opportunity == kind for op in opportunities),
            "actual": len(actual),
            "eligible": len(eligible),
            "spoke": spoke,
            "rate": _rate(spoke, len(eligible)),
            "seen_no_reply": seen_no_reply,
            "seen_no_reply_rate": _rate(seen_no_reply, len(eligible)),
            **_later_stats(actual),
        }
        if kind == "mention":
            directed = sum(op.directed for op in eligible)
            counts.update(directed=directed, directed_rate=_rate(directed, len(eligible)))
        categories[kind] = counts
    return {
        "planned_opportunities": len(opportunities),
        "actual_opportunities": sum(op.actual_kind is not None for op in opportunities),
        "valid_candidate_decisions": sum(
            (op.initial is not None) + (op.reconsider is not None) for op in opportunities
        ),
        "first_decisions": {reply: initial[reply] for reply in ("now", "later", "seen_no_reply")},
        "reconsider_decisions": {
            reply: reconsider[reply] for reply in ("now", "later", "seen_no_reply")
        },
        **_later_stats(opportunities),
        "opportunity_rates": categories,
    }


def _role_stats(chains: Sequence[_Chain]) -> dict[str, object]:
    normalizations = {role: Counter[str]() for role in _ROLES}
    directions = {role: {"reply_to": 0, "mentions": 0, "mention_targets": 0} for role in _ROLES}
    for chain in chains:
        for role in _ROLES:
            normalizations[role].update(chain.normalizations[role])
        for line in chain.history:
            uses = directions["candidate" if line.speaker_id is None else "member"]
            uses["reply_to"] += line.reply_to is not None
            uses["mentions"] += bool(line.mentions)
            uses["mention_targets"] += len(line.mentions)
    return {
        "normalizations": {
            role: {name: counts[name] for name in _NORMALIZATIONS}
            for role, counts in normalizations.items()
        },
        "direction_usage": directions,
    }


def _cost_stats(costs: dict[_Role, _Cost]) -> dict[str, dict[str, object]]:
    return {
        role: {
            "cost_yuan": None if cost.unknown_rounds else str(cost.yuan),
            "known_cost_yuan": str(cost.yuan),
            "unknown_cost_rounds": cost.unknown_rounds,
        }
        for role, cost in costs.items()
    }


def _record_rounds(
    chain: _Chain,
    script_id: str,
    letter: str,
    candidate_model: str,
    member_model: str,
    billing: dict[str, _Billing],
    costs: dict[_Role, _Cost],
    rows: list[dict[str, object]],
) -> None:
    for attempt in chain.attempts:
        result = attempt.result
        # Traces identify individual calls. The attempt role assigns that call to its own account.
        entry = billing.get(result.trace_id)
        cost = costs[attempt.role].record(result.dispatched, entry)
        technical = _technical_result(result, entry)
        rows.append(
            {
                "script_id": script_id,
                "letter": letter,
                "candidate_model": candidate_model,
                "model": candidate_model if attempt.role == "candidate" else member_model,
                "role": attempt.role,
                "trace_id": result.trace_id,
                "beat_id": attempt.beat_id,
                "at": attempt.at.isoformat(),
                "attempt_kind": attempt.kind,
                "result": "member_failed"
                if attempt.role == "member" and technical != "ok"
                else technical,
                "technical_result": technical,
                "reply": (result.reply or attempt.member_reply) if technical == "ok" else None,
                "error": (entry.error_kind if entry is not None else None) or result.error,
                "cost_yuan": None if cost is None else str(cost),
            }
        )


def _write_results(
    out: Path,
    staging: Path,
    scripts: dict[str, _Script],
    answers: dict[str, dict[str, str]],
    runs: dict[tuple[str, str], _Chain],
    billing: dict[str, _Billing],
    reasoning_efforts: dict[str, str],
    member_model: str,
    model_names: Pattern[str],
    letters: tuple[str, ...],
    seed: int,
    voice: CharacterVoice,
) -> None:
    def safe(text: str) -> str:
        return model_names.sub("…", text)

    review: list[_ReviewScript] = []
    chain_rows: list[dict[str, object]] = []
    round_rows: list[dict[str, object]] = []
    script_rows: dict[str, object] = {}
    costs: dict[str, dict[_Role, _Cost]] = {
        model: {"candidate": _Cost(), "member": _Cost()} for model in reasoning_efforts
    }
    for script_id, script in scripts.items():
        versions: dict[str, _ReviewVersion] = {}
        stats_by_letter = {}
        for letter, model in answers[script_id].items():
            chain = runs[script_id, model]
            opportunities = list(chain.opportunities.values())
            chain_costs: dict[_Role, _Cost] = {"candidate": _Cost(), "member": _Cost()}
            _record_rounds(
                chain, script_id, letter, model, member_model, billing, chain_costs, round_rows
            )
            for role, chain_cost in chain_costs.items():
                costs[model][role].yuan += chain_cost.yuan
                costs[model][role].unknown_rounds += chain_cost.unknown_rounds
            stats = {
                "script_id": script_id,
                "letter": letter,
                "candidate_model": model,
                "member_aborted": chain.member_aborted,
                **_opportunity_stats(opportunities),
                **_role_stats((chain,)),
                "costs": _cost_stats(chain_costs),
                "opportunities": [
                    {
                        "beat_id": op.beat.id,
                        "planned_kind": op.beat.opportunity,
                        "actual_kind": op.actual_kind,
                        "actual": op.actual_kind is not None,
                        "mention_message_ids": sorted(
                            op.mention_message_ids, key=lambda value: int(value[1:])
                        ),
                        "initial": op.initial,
                        "reconsider": op.reconsider,
                        "later_status": op.later_status,
                        "spoke": op.spoke,
                        "directed": op.directed,
                    }
                    for op in opportunities
                ],
            }
            chain_rows.append(stats)
            stats_by_letter[letter] = stats
            versions[letter] = {
                "peer_aborted": chain.member_aborted,
                "items": _review_items(script_id, letter, chain, model_names),
            }
        script_rows[script_id] = {"chains": stats_by_letter}
        review.append(
            {
                "id": script_id,
                "title": safe(script.title),
                "relation": "；".join(
                    safe(f"{member.display_name}（{member.public_relation}）")
                    for member in script.members
                ),
                "shared_context": safe(script.shared_context) if script.shared_context else None,
                "beats": [
                    {"id": beat.id, "label": safe(beat.label), "at": beat.time.isoformat()}
                    for beat in script.beats
                ],
                "versions": versions,
            }
        )

    metrics = {}
    for model in reasoning_efforts:
        chains = [chain for (_, candidate), chain in runs.items() if candidate == model]
        metrics[model] = {
            **_opportunity_stats(
                [
                    op
                    for chain in chains
                    if not chain.member_aborted
                    for op in chain.opportunities.values()
                ]
            ),
            "member_aborted_chains": sum(chain.member_aborted for chain in chains),
            **_role_stats(chains),
        }
    mode = {"mode": "interactive", "conversation_kind": "group", "letters": list(letters)}
    _publish_results(
        out,
        staging,
        answers,
        {
            **mode,
            "seed": seed,
            "member_model": member_model,
            "scripts": script_rows,
            "chains": chain_rows,
            "rounds": round_rows,
            "metrics": metrics,
            "models": {
                model: {
                    "reasoning_effort": effort,
                    **_cost_stats(costs[model]),
                }
                for model, effort in reasoning_efforts.items()
            },
        },
        {**mode, "run_id": out.name, "scripts": review},
        _review_markdown(review, letters, voice, model_names),
        voice,
        model_names,
    )


async def run_blind_group(
    config: Config,
    models: Sequence[str],
    out: Path,
    *,
    member_model: str = DEFAULT_MEMBER_MODEL,
    script_ids: Sequence[str] | None = None,
    seed: int | None = None,
    concurrency: int | None = None,
    provider: Provider | None = None,
    scripts_directory: Path | None = None,
) -> None:
    """Run a real-clock rehearsal batch, optionally with an injected model provider."""
    reasoning_efforts = _validate_models(config, models)
    if member_model not in config.llm.models:
        raise ConfigError("群聊盲评指定了未知的群演模型，请检查 llm.toml。")
    limit = config.llm.provider.max_concurrency
    if concurrency is not None:
        if not 1 <= concurrency <= limit:
            raise ConfigError(f"群聊盲评并发须在 1–{limit} 之间。")
        limit = concurrency

    model_names = compile_pattern(
        "|".join(escape(model) for model in sorted({*models, member_model}, key=len, reverse=True)),
        IGNORECASE,
    )
    output_name = out.name
    out = out.resolve()
    root = _VAR_ROOT.resolve()
    if out == root or (scripts_directory is None and out.parent != root):
        raise ConfigError("请将群聊盲评输出指定为仓库 var/blind/ 下的直接子目录。")
    if model_names.search(output_name) or model_names.search(out.name):
        raise ConfigError("群聊盲评输出目录名含有模型名，请改名。")
    scripts = _load_scripts(
        script_ids=script_ids,
        model_names=model_names,
        directory=scripts_directory,
        character_root=config.character_root,
    )
    voice = _script_voice(config, scripts.values())
    if any(model_names.search(beat.id) for script in scripts.values() for beat in script.beats):
        raise ConfigError("群聊盲评节拍 ID 含有模型名，请改名。")

    letters = tuple(ascii_uppercase[: len(models)])
    with _reserve_output_directory(
        out, root=root.parent, allow_external=scripts_directory is not None
    ) as staging:
        rng = Rng(config.random.seed if seed is None else seed)
        answers = {}
        for script_id in scripts:
            shuffled = list(models)
            rng.stream(f"blind.group.versions.{script_id}").shuffle(shuffled)
            answers[script_id] = dict(zip(letters, shuffled, strict=True))

        clock = RealClock()
        try:
            llm = await LLM.open(config, clock, rng=rng, provider=provider)
            try:

                async def probe(script_id: str, model: str) -> _Chain:
                    return await _probe_chain(
                        llm, config, scripts[script_id], model, member_model, model_names
                    )

                runs = await _run_chain_workers(
                    clock, limit, scripts, models, probe, name="blind-group-worker"
                )
                traces = [
                    attempt.result.trace_id
                    for chain in runs.values()
                    for attempt in chain.attempts
                    if attempt.result.dispatched
                ]
                billing = await _read_billing(config, clock, traces) if traces else {}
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
            member_model,
            model_names,
            letters,
            rng.seed,
            voice,
        )
