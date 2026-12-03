"""The private-chat turn contract and pure prompt assembly."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from functools import cache
from json import dumps
from pathlib import Path
from re import compile
from typing import Annotated, ClassVar, Literal, Self
from unicodedata import normalize
from uuid import UUID

from pydantic import (
    AfterValidator,
    AliasChoices,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StringConstraints,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic.config import JsonDict

from human.core.clock import TZ
from human.core.relationship import RomanticIntent
from human.llm.provider import Message
from human.memory.consistency import BlankFactSlot
from human.memory.models import RelationshipSignalDraft
from human.memory.promises_logic import PromiseKind
from human.persona import CharacterVoice, load_character, render_world_context
from human.promises.dates import (
    DATE_PHRASE,
    DAY_PERIODS,
    PromiseDateRules,
    resolve,
    resolve_calendar_day,
)
from human.promises.topics import validate_promise_topic
from human.social.vocabulary import (
    BUSY_NOTICE_GUIDANCE,
    CHAT_ALLOWED_SIGNAL_KINDS,
    describe_signal_kinds,
)
from human.world.anchors import (
    CLEFT_PREDICATE,
    ClausePosition,
    StateKind,
    advances_own_subject,
    asserted_clauses_with_position,
    matches_destination,
    matches_destination_prefix,
    message_anchors,
    movement_destination,
    plan_retractions,
)
from human.world.fast_forward import WORLD_RULES_VERSION, WorldState, initial_world_state

MAX_MESSAGE_LENGTH = 40
_CHAT_SIGNAL_EXAMPLE = {
    "reply": "seen_no_reply",
    "inner_thought": "先记住对方这几天要忙",
    "relationship_signals": [
        {
            "source_id": "00000000-0000-0000-0000-000000000001",
            "kind": "busy_notice",
            "reason": "对方报备会忙到周五晚上",
            "busy_until": "2026-12-04T23:00:00+08:00",
            "busy_mode": "merge",
        }
    ],
    "romantic_intent": "none",
    "romantic_tone": False,
}
_HISTORY_LIMIT = 30
_HISTORY_GAP_THRESHOLD = timedelta(minutes=30)
_MAX_CALENDAR_MINUTES = (datetime.max - datetime.min) // timedelta(minutes=1)
_WEEKDAYS = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")
_PLAN_MODIFIER = r"打算|计划|决定|想|要|会|得|先|再|就|还|也"
_PLAN_CLAUSE = compile(
    rf"(?P<before>我?)(?:准备|{_PLAN_MODIFIER})*"
    rf"(?P<when>{DATE_PHRASE})(?P<after>我?)(?P<action>.+)"
)
_PLAN_DATE_PREFIX = compile(rf"^{DATE_PHRASE}")
_PLAN_MODIFIERS = compile(rf"^(?:{_PLAN_MODIFIER})*")
_PLAN_ACTION = compile(
    r"上[课班学车网]|下[课班楼棋]|散步|休息|复习|预习|学习|考试|自习|出门|"
    r"去|回|到|前往|返|在|见|准备|整理|收拾|"
    r"写|读|听|画|学|练|跑|走|骑|游|玩|打|踢|唱|跳|剪|录|背|洗|修|包|煮|买|卖|逛|吃|"
    r"喝|睡|做|看|交|拿|接|送|领|取|找|等|坐|(?:和|跟).+(?:一起|一块|一同)|"
    r"给|陪|帮|参加|完成|报名|预约|处理|检查"
)
_HEDGED_CLEFT = compile(r"应该|大概|可能")
_MOVEMENT = compile(r"去|回|到|来|前往|返回")
_SELF_STATEMENT = compile(
    r"(?:现在|刚刚?|已经|正在|正|还|就|才|没(?:有)?|不)*"
    rf"(?:待在|有空|有事|有点|觉得|很|太|{_PLAN_ACTION.pattern})"
)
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
    "明确说了你此刻的地点或活动，可以加 state_kind（location 或 activity）和 state_value，"
    "比如原话是「我在图书馆」，就填 location 和「图书馆」。只写自己的状态。\n"
    "普通话题，你问过一次对方没接，就放下。你已经答应过、现在到点了的事（due_promises），"
    "照下面的规则决定问不问。\n"
    "你明确答应要做的事才写进 promises，写清 topic、原话里的 when_text 和对应的 message_key。"
    "时间要能落到具体哪天，比如今晚、明天、周四、12 号。说不准的就别答应。"
    "每个已到点的编号都在 due_promises 写一次，用 handle 填编号，用 asked 写这次问不问。"
    "问的话选 now，并在 message_key 指出是哪条消息问出口的。不问就留空。"
    f"说出答应或问出口的那条消息最多 {MAX_MESSAGE_LENGTH} 个字。\n"
    "明确说出口的个人打算（如「周六回家」）写进 future_plans，"
    "包含 message_key、原话里的 when_text、plan_text 和可为空的 location_hint。"
    "日期和要做的事要在原话的同一个自身陈述分句里，日期需保留原话里的完整时段。"
    "并列日期中只有一项带明确时段时，选择这一项，如「今晚（周五晚上）」填「周五晚上」。"
    "地点提示只填这项打算确实提到的地点。"
    f"消息最多 {MAX_MESSAGE_LENGTH} 个字。\n"
    "json 里只写这八个字段：reply、later_minutes、inner_thought、messages、"
    "new_details、promises、due_promises、future_plans，不要加别的字段。"
)
type NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
type LiteralText = Annotated[str, StringConstraints(pattern=r"\S")]
type ReplyChoice = Literal["now", "later", "seen_no_reply"]


class MessageDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: NonEmptyText
    text: NonEmptyText
    sticker_asset_id: UUID | None = None


class NewDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message_key: NonEmptyText = Field(validation_alias=AliasChoices("message_key", "key"))
    text: NonEmptyText
    state_kind: StateKind | None = None
    state_value: NonEmptyText | None = None
    fact_slot: BlankFactSlot | None = None
    fact_value: NonEmptyText | None = None


@dataclass(frozen=True, slots=True)
class PlanBinding:
    effective_when: str
    calendar_day: date | None = None
    recovered_deadline: datetime | None = None

    def resolve(self, basis: datetime, rules: PromiseDateRules) -> datetime | None:
        target = resolve(self.effective_when, basis, rules)
        if (
            target is not None
            and self.calendar_day is not None
            and target.date() != self.calendar_day
        ):
            return None
        return target


class FuturePlanDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message_key: NonEmptyText
    when_text: NonEmptyText
    plan_text: NonEmptyText
    location_hint: NonEmptyText | None = None

    def matches_message(
        self,
        text: str,
        *,
        check_location: bool = True,
        basis: datetime | None = None,
        date_rules: PromiseDateRules | None = None,
    ) -> bool:
        return (
            self.bind_message(
                text, check_location=check_location, basis=basis, date_rules=date_rules
            )
            is not None
        )

    def bind_message(
        self,
        text: str,
        *,
        check_location: bool = True,
        basis: datetime | None = None,
        date_rules: PromiseDateRules | None = None,
        recover_legacy_period: bool = False,
    ) -> PlanBinding | None:
        """Check the stated plan. Recover an obsolete date label only for a confirmed delivery."""
        plan = _plan_action_text(_plan_words(self.plan_text).removeprefix("我"))
        if not plan:
            return None
        hint = (
            normalize("NFKC", self.location_hint)
            if check_location and self.location_hint is not None
            else None
        )
        retractions = tuple(
            (position, when, alias, _retraction_action(action))
            for position, when, alias, action in plan_retractions(text)
        )
        # Apply withdrawals by position so other statements in the same sentence stay eligible.
        skipped = frozenset(position for position, _, _, _ in retractions)
        stated_plans: list[tuple[ClausePosition, str | None, str]] = []
        candidates: list[tuple[ClausePosition, PlanBinding]] = []
        own_subject = True
        for clauses in asserted_clauses_with_position(text, skipped=skipped):
            if not clauses:
                own_subject = False
            for position, clause in clauses:
                words = _plan_words(clause)
                cleft = CLEFT_PREDICATE.search(words)
                if cleft is not None:
                    if (
                        cleft["copula"] != "是"
                        or words[cleft.end() :] != "我"
                        or _HEDGED_CLEFT.search(cleft["modifiers"])
                    ):
                        own_subject = False
                        continue
                    own_subject = True
                    words = words[: cleft.start()]
                match = _PLAN_CLAUSE.fullmatch(words)
                if match is None:
                    own_subject = advances_own_subject(
                        words.removeprefix("我"),
                        own_subject,
                        explicit_self=words.startswith("我"),
                        narrative_head=_SELF_STATEMENT,
                    )
                    continue
                action = _plan_action_text(match["action"])
                date_alias = _PLAN_DATE_PREFIX.match(action)
                alias = date_alias[0] if date_alias is not None else None
                predicate = action.removeprefix(alias) if alias is not None else action
                after_alias = alias is not None and predicate.startswith("我")
                if alias is not None:
                    predicate = _plan_action_text(predicate.removeprefix("我"))
                explicit_self = bool(match["before"] or match["after"] or after_alias)
                # An implicit subject cannot ground a plan with ambiguous attribution.
                if not explicit_self and "是" in predicate:
                    own_subject = False
                    continue
                plan_action = _PLAN_ACTION.match(predicate)
                own_subject = advances_own_subject(
                    predicate,
                    own_subject,
                    explicit_self=explicit_self,
                    narrative_head=_SELF_STATEMENT,
                )
                if not own_subject or plan_action is None:
                    continue
                primary = match["when"]
                paired_date: tuple[date, str] | None = None
                stated_when: str | None = primary
                if alias is not None:
                    paired_date = _paired_plan_date(primary, alias, basis)
                    stated_when = paired_date[1] if paired_date is not None else None
                stated_plans.append((position, stated_when, predicate))
                binding = _bind_plan_date(
                    self.when_text, primary, alias, paired_date, date_rules, recover_legacy_period
                )
                if binding is None:
                    continue
                core = plan.removeprefix(primary).removeprefix("我")
                if alias is not None:
                    core = core.removeprefix(alias).removeprefix("我")
                if not _matches_plan_action(predicate, _plan_action_text(core)):
                    continue
                if hint is None or matches_destination(predicate, hint):
                    candidates.append((position, binding))

        withdrawn: set[ClausePosition] = set()
        for later, when, alias, action in retractions:
            earlier = [plan for plan in stated_plans if plan[0] < later]
            if not earlier:
                continue
            # A generic withdrawal follows the nearest statement, regardless of the draft label.
            if when is None and (not action or _MOVEMENT.fullmatch(action)):
                _, target_when, target_action = earlier[-1]
                if target_when is None:
                    continue
                withdrawn.update(
                    position
                    for position, plan_when, predicate in earlier
                    if plan_when is not None
                    and _same_retraction_date(plan_when, target_when, basis)
                    and _same_plan_action(predicate, target_action)
                )
                continue
            if when is not None and alias is not None:
                paired_date = _paired_plan_date(when, alias, basis)
                if paired_date is None:
                    continue
                _, when = paired_date
            withdrawn.update(
                position
                for position, plan_when, predicate in earlier
                if plan_when is not None
                and (when is None or _same_retraction_date(plan_when, when, basis))
                and _retraction_matches_action(predicate, action)
            )

        for position, binding in candidates:
            if position not in withdrawn:
                return binding
        return None


def _plan_words(text: str) -> str:
    return "".join(character for character in normalize("NFKC", text) if character.isalnum())


def _plan_action_text(text: str) -> str:
    action = _PLAN_MODIFIERS.sub("", text, count=1).rstrip("呢呀啊啦哈")
    if action.startswith("准备") and _PLAN_ACTION.match(action[2:]):
        return action[2:]
    return action


def _matches_plan_action(predicate: str, core: str) -> bool:
    return predicate == core or matches_destination_prefix(predicate, core)


def _retraction_action(raw_action: str) -> str:
    words = _plan_words(raw_action).rstrip("吧呢呀啊啦哈")
    return _plan_action_text(words.removesuffix("不了").rstrip("了"))


def _same_plan_action(predicate: str, action: str) -> bool:
    return predicate == action or (
        (destination := movement_destination(predicate)) is not None
        and destination == movement_destination(action)
    )


def _retraction_matches_action(predicate: str, action: str) -> bool:
    if not action:
        return True
    if _MOVEMENT.fullmatch(action):
        return _MOVEMENT.match(predicate) is not None
    action_head = _PLAN_ACTION.match(predicate)
    if action_head is not None and action == action_head[0]:
        return True
    return _same_plan_action(predicate, action)


def _same_retraction_date(plan_date: str, when: str, basis: datetime | None) -> bool:
    plan_period = "晚上" if plan_date == "今晚" else _explicit_plan_period(plan_date)
    retracted_period = "晚上" if when == "今晚" else _explicit_plan_period(when)
    if plan_period is not None and retracted_period is not None and plan_period != retracted_period:
        return False
    # Calendar comparison is independent of the deadline configured for the date phrase.
    if basis is not None:
        plan_day = resolve_calendar_day(plan_date, basis)
        retracted_day = resolve_calendar_day(when, basis)
        if plan_day is not None and retracted_day is not None:
            return plan_day == retracted_day
    return _day_words(when) == _day_words(plan_date)


def _day_words(when: str) -> str:
    words = _plan_words(when)
    if words.endswith(DAY_PERIODS):
        words = words[:-2]
    return "今天" if words == "今晚" else words


def _explicit_plan_period(phrase: str) -> str | None:
    return phrase[-2:] if phrase.endswith(DAY_PERIODS) else None


def _paired_plan_date(primary: str, alias: str, basis: datetime | None) -> tuple[date, str] | None:
    if basis is None:
        return None
    primary_period, alias_period = _explicit_plan_period(primary), _explicit_plan_period(alias)
    if primary_period is not None and alias_period is not None and primary_period != alias_period:
        return None
    period = primary_period or alias_period
    if "今晚" in (primary, alias) and period not in (None, "晚上"):
        return None
    day = resolve_calendar_day(primary, basis)
    if day is None or day != resolve_calendar_day(alias, basis):
        return None
    effective = (
        alias if alias_period is not None or (period is None and alias == "今晚") else primary
    )
    return day, effective


def _bind_plan_date(
    when_text: str,
    primary: str,
    alias: str | None,
    paired_date: tuple[date, str] | None,
    rules: PromiseDateRules | None,
    recover_legacy_period: bool,
) -> PlanBinding | None:
    when = _plan_words(when_text)
    if alias is None:
        return PlanBinding(when_text) if when == primary else None
    if paired_date is None or rules is None or when not in (primary, alias):
        return None
    day, effective_when = paired_date
    if effective_when == "今晚" and when != "今晚":
        return None
    period = _explicit_plan_period(effective_when)
    if _explicit_plan_period(when) == period:
        return PlanBinding(when_text, day)
    if recover_legacy_period and period == "晚上" and "".join(when_text.split()) == "今晚":
        # Old receipts can arrive after the configured evening time, even if the send did too.
        hour, minute = divmod(rules.evening_minute_of_day, 60)
        return PlanBinding(effective_when, day, datetime.combine(day, time(hour, minute), TZ))
    return None


def _validate_topic(value: str, info: ValidationInfo) -> str:
    if info.context == "delivered_or_planned_decision":
        return value
    return validate_promise_topic(value)


type PromiseTopic = Annotated[LiteralText, AfterValidator(_validate_topic)]


class PromiseDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: PromiseTopic
    when_text: LiteralText
    message_key: NonEmptyText


class CommitmentUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    handle: NonEmptyText
    source_message_id: UUID
    action: Literal["reschedule", "cancel", "satisfied"]
    when_text: LiteralText | None = None


class CareDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_message_id: UUID | None = None
    message_key: NonEmptyText | None = None
    topic: PromiseTopic
    when_text: LiteralText

    @model_validator(mode="after")
    def _require_source(self) -> Self:
        if (self.source_message_id is None) == (self.message_key is None):
            raise ValueError("关心必须绑定一条入站来源或自己确实要发的消息。")
        return self


class KeyFactClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message_key: NonEmptyText
    fact_key: Literal["job", "residence"]
    value: NonEmptyText
    spoken_value: NonEmptyText


class DuePromiseDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    handle: NonEmptyText
    asked: StrictBool
    already_satisfied: StrictBool = False
    message_key: NonEmptyText | None = None


class DuePromise(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    handle: str
    promise_id: UUID
    run_seq: int
    topic: str
    when_text: str
    kind: PromiseKind = "promise"
    already_satisfied: bool = False


class PromiseSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    due_promises: list[DuePromise]
    validation_basis: AwareDatetime
    date_rules: PromiseDateRules
    active_promises: list[DuePromise] = Field(default_factory=list)
    prompt_version: Literal["m2a", "m2a-chat", "m3b", "m3b-chat", "m4-chat", "m5-chat"] = "m3b-chat"


def supports_m4(prompt_version: object) -> bool:
    return prompt_version in ("m4-chat", "m5-chat")


_CHAT_EXAMPLE: JsonDict = {
    "reply": "now",
    "later_minutes": None,
    "inner_thought": "她说八百米终于跑及格了，替她高兴",
    "messages": [{"key": "m1", "text": "牛 终于不用补测了"}],
    "new_details": [],
    "promises": [],
    "due_promises": [],
    "future_plans": [],
}


class ChatOutput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": _CHAT_EXAMPLE},
    )
    _validation_snapshot: ClassVar[PromiseSnapshot | None] = None

    reply: ReplyChoice
    later_minutes: Annotated[int, Field(gt=0, le=_MAX_CALENDAR_MINUTES, strict=True)] | None = None
    inner_thought: NonEmptyText
    messages: list[MessageDraft] = Field(default_factory=list)
    new_details: list[NewDetail] = Field(default_factory=list)
    promises: list[PromiseDraft] = Field(default_factory=list)
    due_promises: list[DuePromiseDecision] = Field(default_factory=list)
    future_plans: list[FuturePlanDraft] = Field(default_factory=list)
    cares: list[CareDraft] = Field(default_factory=list)
    commitment_updates: list[CommitmentUpdate] = Field(default_factory=list)
    fact_claims: list[KeyFactClaim] = Field(default_factory=list)
    relationship_signals: list[RelationshipSignalDraft] = Field(default_factory=list)
    romantic_intent: RomanticIntent = "none"
    romantic_tone: StrictBool = False
    dissatisfaction_message_key: NonEmptyText | None = None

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
        dissatisfaction = self.dissatisfaction_message_key
        if dissatisfaction is not None and (
            self.reply != "now" or not _is_short_draft(drafts, dissatisfaction)
        ):
            raise ValueError(f"表达不满须绑定一条不超过 {MAX_MESSAGE_LENGTH} 字的发送消息。")
        for care in self.cares:
            if care.message_key is not None and (
                self.reply != "now" or not _is_short_draft(drafts, care.message_key)
            ):
                raise ValueError("绑定关心的出站消息须发送，且须在单条长度限制内。")
        for claim in self.fact_claims:
            if not _is_short_draft(drafts, claim.message_key):
                raise ValueError(f"事实主张须绑定不超过 {MAX_MESSAGE_LENGTH} 个字的消息。")
        for detail in self.new_details:
            if (detail.fact_slot is None) != (detail.fact_value is None):
                raise ValueError("空白事实须同时提供槽位和值。")
            if detail.message_key not in drafts:
                raise ValueError("new_details 的 message_key 必须指向一条消息。")
            if len(drafts[detail.message_key]) > MAX_MESSAGE_LENGTH:
                raise ValueError(f"绑定新细节的消息最多 {MAX_MESSAGE_LENGTH} 个字。")
            if detail.state_kind is not None or detail.state_value is not None:
                if not any(
                    (anchor.kind, anchor.value) == (detail.state_kind, detail.state_value)
                    for anchor in message_anchors(drafts[detail.message_key])
                ):
                    raise ValueError("自身状态必须与所绑定消息里明确说出的当下地点或活动一致。")
        snapshot = self._validation_snapshot
        for plan in self.future_plans:
            if self.reply != "now" or not _is_short_draft(drafts, plan.message_key):
                raise ValueError(
                    f"future_plans 要绑定一条不超过 {MAX_MESSAGE_LENGTH} 字的发送消息。"
                )
            binding = plan.bind_message(
                drafts[plan.message_key],
                basis=snapshot.validation_basis if snapshot is not None else None,
                date_rules=snapshot.date_rules if snapshot is not None else None,
            )
            if binding is None:
                raise ValueError(
                    "future_plans 的日期、动作和地点提示必须符合所绑定的原话中的自身打算。"
                )
            if (
                snapshot is not None
                and binding.resolve(snapshot.validation_basis, snapshot.date_rules) is None
            ):
                raise ValueError("future_plans 的 when_text 需要明确、能换算成未来时刻。")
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
            "future_plans": [],
        }
    else:
        example = _CHAT_EXAMPLE

    class SnapshotChatOutput(ChatOutput):
        model_config = ConfigDict(json_schema_extra={"example": example})
        _validation_snapshot = snapshot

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
            active = {entry.handle for entry in snapshot.active_promises}
            if any(update.handle not in active for update in self.commitment_updates):
                raise ValueError("约定更新必须使用本轮给出的 A 编号。")
            question_keys: set[str] = set()
            for decision in self.due_promises:
                key = decision.message_key
                if decision.asked and decision.already_satisfied:
                    raise ValueError("已知结果的事项不再问。")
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
    speaker_name: str | None = None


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
    memory_context: str = "",
    active_promises: Sequence[DuePromise] = (),
    memory_sources: Sequence[tuple[UUID, str]] = (),
    disclosure_context: str = "",
    stickers: Sequence[tuple[UUID, str]] = (),
    group: bool = False,
    m4: bool = False,
    social_context: str | None = None,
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
    if social_context is not None:
        context.append(social_context)
        signal_guidance = (
            "原话有明确依据时可填 relationship_signals，"
            "source_id 必须原样使用下方「本轮入站来源」给出的 UUID"
            "（没有新的入站来源时留空 []，绝不自行编造 ID），可附简短 reason。"
            f"kind 只能使用以下英文取值：{describe_signal_kinds(CHAT_ALLOWED_SIGNAL_KINDS)}。"
            "冒犯由独立流程裁决。"
            f"{BUSY_NOTICE_GUIDANCE}"
            "romantic_intent 取 none（维持现状，默认）、decline（明确拒绝）、"
            "accept_ambiguous（愿意进入暧昧）或 accept_dating（愿意确认恋爱）。"
            "如果要发的话带暧昧意味，romantic_tone 写 true，否则写 false。"
            "如果其中一条明确表达不满，可用 dissatisfaction_message_key 指向那条 "
            f"不超过 {MAX_MESSAGE_LENGTH} 字的原话。"
        )
        if memory_sources or not proactive:
            signal_guidance += (
                "\n没有到期承诺时的 JSON 示例（source_id 换成本轮实际消息 ID）："
                f"{dumps(_CHAT_SIGNAL_EXAMPLE, ensure_ascii=False)}"
            )
        context.append(signal_guidance)
        if proactive:
            context.append("主动联系时绝不说让对方内疚的话，也不要催对方回消息。")
    for promise in active_promises:
        kind = "答应" if promise.kind == "promise" else "关心"
        context.append(
            f"[{promise.handle}] {kind} {quote_inline(promise.topic)}"
            f"（{quote_inline(promise.when_text)}）"
        )
    if memory_context:
        context.append(memory_context)
    if disclosure_context:
        context.append(disclosure_context)
    if stickers:
        context.append("可随消息发送一个表情，用 sticker_asset_id 选择下列编号。")
        context.extend(
            f"{asset_id} {quote_inline(description)}" for asset_id, description in stickers
        )
    if m4:
        for message_id, text in memory_sources:
            context.append(f"本轮入站来源 {message_id} {quote_inline(text)}")
        context.append(
            "future_plans 仅含 message_key、when_text、plan_text、location_hint。"
            "plan_text 直接截取该条原话中的自身动作短语，不加 text 字段。"
            "对方提到明确日期的近期要紧事（答辩、面试、考试、看病等），"
            "值得事后问一句时写 cares（source_message_id、topic、when_text）。"
            "自己明确答应到点问或提醒时写 promises（message_key、topic、when_text）。"
            "对方提前告知结果、改期或取消已有短编号事项时写 commitment_updates"
            "（handle、source_message_id、action，改期时补 when_text）。"
            "action 可为 reschedule、cancel、satisfied。到点事项已有结果时在 due_promises 写 "
            "already_satisfied=true 和 asked=false。"
            "有明确的工作或住处陈述可写 fact_claims，绑定 message_key、fact_key、"
            "value 和原文中的 spoken_value。回答自己的空白背景时，new_details 须"
            "补 fact_slot、fact_value 并绑定原话。"
        )
    for promise in due_promises:
        topic = quote_inline(promise.topic)
        when_text = quote_inline(promise.when_text)
        context.append(
            f"[{promise.handle}] 你之前{'答应' if promise.kind == 'promise' else '关心'}过：{topic}（当时说的是{when_text}），现在到时间了。"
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
        f"以下是已经看到的{'群聊' if group else '私聊'}记录。标为「我」的是你（{voice.display_name}）发的，"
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
        speaker = (
            "我"
            if line.inbound_seq is None
            else (quote_inline(line.speaker_name) if line.speaker_name else "对方")
        )
        context.append(
            f"{local.month}月{local.day}日 {_WEEKDAYS[local.weekday()]} {local:%H:%M} {speaker}："
            f"{quote_inline(line.text)}"
        )
        previous_at = line.world_time
    if visible_history and (idle_note := _chat_history_idle_note(visible_history, now)):
        context.append(idle_note)
    instructions = _CHAT_OUTPUT_INSTRUCTIONS
    if m4:
        instructions = instructions.rsplit("\n", 1)[0] + (
            "\n输出 JSON，可附带 cares、commitment_updates、fact_claims。"
        )
    return [
        {
            "role": "system",
            "content": f"{voice.fixed_system_prefix}\n\n{instructions}",
        },
        {"role": "user", "content": "\n".join(context)},
    ]
