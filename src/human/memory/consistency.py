"""Pure consistency checks for facts, staged disclosures and shared blank slots."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Literal
from unicodedata import normalize
from uuid import UUID, uuid5

from human.memory.models import AudiencePolicy, BitemporalFact, FactValue
from human.memory.privacy import SELF_AUDIENCE
from human.persona import (
    DisclosureTopicSpec,
    FactEntry,
    FactViolation,
)
from human.persona import (
    check_key_facts as check_seed_facts,
)
from human.persona import (
    facts_at as seed_facts_at,
)


def facts_at(
    history: Iterable[BitemporalFact], as_of_valid: datetime, as_of_known: datetime
) -> tuple[BitemporalFact, ...]:
    """Select both half-open intervals, retaining independent audience buckets."""
    return tuple(
        fact
        for fact in history
        if fact.recorded_world_time <= as_of_known
        and (fact.superseded_world_time is None or as_of_known < fact.superseded_world_time)
        and fact.valid_from <= as_of_valid
        and (fact.valid_until is None or as_of_valid < fact.valid_until)
    )


@dataclass(frozen=True, slots=True)
class FactRevision:
    superseded: tuple[BitemporalFact, ...]
    appended: tuple[BitemporalFact, ...]


def _fact_bucket(fact: BitemporalFact) -> tuple[str, UUID | None, str, AudiencePolicy]:
    return fact.subject, fact.subject_person_id, fact.fact_key, fact.audience


def revise_facts(history: Iterable[BitemporalFact], replacement: BitemporalFact) -> FactRevision:
    """Close old knowledge intervals and append a corrected timeline in one bucket.

    Store application updates only the superseded timestamp on the old rows.
    IDs for preserved pieces are stable for a retry of the same replacement.
    """
    if replacement.superseded_world_time is not None:
        raise ValueError("修订必须追加一个当前已知的事实版本")
    versions = tuple(history)
    existing = tuple(fact for fact in versions if fact.fact_id == replacement.fact_id)
    if existing:
        if all(replace(fact, superseded_world_time=None) == replacement for fact in existing):
            return FactRevision((), ())
        raise ValueError("修订事实 ID 已指向另一版本")
    superseded: list[BitemporalFact] = []
    appended = [replacement]
    recorded_at = replacement.recorded_world_time
    for old in versions:
        if (
            _fact_bucket(old) != _fact_bucket(replacement)
            or (old.valid_until is not None and old.valid_until <= replacement.valid_from)
            or (replacement.valid_until is not None and replacement.valid_until <= old.valid_from)
        ):
            continue
        if old.superseded_world_time is not None and old.superseded_world_time <= recorded_at:
            continue
        if old.recorded_world_time >= recorded_at or old.superseded_world_time is not None:
            raise ValueError("修订的记录时刻必须晚于被修订版本的记录时刻")
        superseded.append(replace(old, superseded_world_time=recorded_at))
        if old.valid_from < replacement.valid_from:
            appended.append(
                replace(
                    old,
                    fact_id=uuid5(replacement.fact_id, f"{old.fact_id}:before"),
                    valid_until=replacement.valid_from,
                    recorded_world_time=recorded_at,
                )
            )
        end = replacement.valid_until
        if end is not None and (old.valid_until is None or end < old.valid_until):
            appended.append(
                replace(
                    old,
                    fact_id=uuid5(replacement.fact_id, f"{old.fact_id}:after"),
                    valid_from=end,
                    recorded_world_time=recorded_at,
                )
            )
    return FactRevision(tuple(superseded), tuple(appended))


@dataclass(frozen=True, slots=True)
class StructuredFactClaim:
    fact_key: Literal["job", "residence"]
    value: str
    spoken_clause: str


class UnboundFactClaim(ValueError):
    """A structured claim cannot be verified against its message."""


_NONASSERTIVE = re.compile(
    r"如果|假如|假设|要是|万一|可能|也许|大概|听说|据说|有人说|(?:他|她|你|同学)说|"
    r"我(?:问|跟.+说过)|曾经|以前|以后|之后|到时候|是不是|[吗么呢]$"
)
_CONDITIONAL_LEAD = re.compile(r"^(?:如果|假如|假设|要是|万一)")
_CONDITION_COMPLETED = re.compile(r".+(?:就|便|则).+")
_HYPOTHETICAL_SETUP = re.compile(r"(?:(?:我|我们|咱们)?(?:先|来)?做个|举个)(?:假设|假想|例子)")
_REPORT_LEAD = re.compile(r"(?:听说|据说|有人说|(?:他|她|你|同学)说|我问)(?:过|了)?[：:]?")
_CONFIRMATION = re.compile(r"(?:是吗|是吧|对吗|对吧|真的吗|是真的吗|是不是|对不对|吗|么)")
_SENTENCE = re.compile(r"([^。！？!?；;\n]+)([。！？!?；;\n]*)")
_CLAUSE_SPLIT = re.compile(r"[，,、]")
_PARTS = re.compile(r"[。！？!?，,、；;\n]+")
_RESIDENCE_FORMS: Mapping[str, tuple[str, ...]] = {
    "dorm": ("宿舍", "学校宿舍", "学校的宿舍"),
    "home": ("家", "家里", "我家", "拱墅的家里"),
}
_FIRST_PERSON = r"我(?:现在|目前|如今)?\s*"
_JOB_CLAIM = re.compile(
    rf"{_FIRST_PERSON}(?:在(?P<work>.+?)(?:上班|工作|就职)|"
    r"(?:已经)?入职(?:了)?(?P<hire>.+?)|换到(?P<move>.+?))(?:了|啦|啊|呀)?"
)
_RESIDENCE_CLAIM = re.compile(rf"{_FIRST_PERSON}(?:住(?:在)?|搬到)(?P<place>.+?)(?:了|啦|啊|呀)?")


def _require_spoken_value(claim: StructuredFactClaim) -> None:
    forms: tuple[str, ...]
    clause = _CONDITIONAL_LEAD.sub("", claim.spoken_clause).strip()
    clause = re.sub(r"[吗么呢]$", "", clause)
    if claim.fact_key == "job":
        parsed = _JOB_CLAIM.fullmatch(clause)
        forms = (claim.value,)
    else:
        parsed = _RESIDENCE_CLAIM.fullmatch(clause)
        forms = _RESIDENCE_FORMS.get(claim.value, (claim.value,))
    if parsed is None:
        raise UnboundFactClaim("结构化事实必须绑定完整的第一人称分句")
    if not any(value is not None and value.strip() in forms for value in parsed.groups()):
        raise UnboundFactClaim("结构化事实取值与绑定原话不一致")


def _quoted_or_conditional(clause: str, spoken: str) -> bool:
    before, found, after = clause.partition(spoken)
    if not found:
        return False
    if any(
        before.endswith(left) and after.startswith(right)
        for left, right in ("“”", "「」", "『』", '""')
    ):
        return True
    return not after.strip() and bool(
        _CONDITIONAL_LEAD.fullmatch(before.strip()) or _REPORT_LEAD.fullmatch(before.strip())
    )


def _is_bound_assertion(text: str, claim: StructuredFactClaim) -> bool:
    if not claim.value.strip() or not claim.spoken_clause.strip():
        raise UnboundFactClaim("结构化事实需要非空取值和原话")
    _require_spoken_value(claim)
    bound = False
    for sentence, punctuation in _SENTENCE.findall(text):
        clauses = [part.strip() for part in _CLAUSE_SPLIT.split(sentence)]
        question = "？" in punctuation or "?" in punctuation
        for index, clause in enumerate(clauses):
            if clause != claim.spoken_clause:
                bound |= _quoted_or_conditional(clause, claim.spoken_clause)
                continue
            bound = True
            following = clauses[index + 1 : index + 2]
            preceding = clauses[index - 1] if index else ""
            if (
                (question and not following)
                or _NONASSERTIVE.search(clause)
                or any(_CONFIRMATION.fullmatch(part) for part in following)
                or (
                    _CONDITIONAL_LEAD.match(preceding) and not _CONDITION_COMPLETED.match(preceding)
                )
                or _REPORT_LEAD.fullmatch(preceding)
                or _HYPOTHETICAL_SETUP.fullmatch(preceding)
            ):
                continue
            return True
    if not bound:
        raise UnboundFactClaim("结构化事实未绑定到消息原话的完整分句")
    return False


def check_key_facts(
    text: str,
    seed_history: Iterable[FactEntry],
    *,
    as_of_world_time: datetime,
    as_of_known: datetime | None = None,
    visible_memory_history: Iterable[BitemporalFact] = (),
    structured_claims: Iterable[StructuredFactClaim] = (),
) -> list[FactViolation]:
    """Use actual send time and visible facts to check self claims."""
    seed = seed_facts_at(seed_history, as_of_world_time, subject="self")
    violations = check_seed_facts(text, seed)
    expected: dict[str, FactValue] = {key: fact.value for key, fact in seed.items()}
    memory: dict[str, FactValue] = {}
    for fact in facts_at(visible_memory_history, as_of_world_time, as_of_known or as_of_world_time):
        if fact.subject != "self" or fact.fact_key not in ("job", "residence"):
            continue
        if fact.fact_key in memory and memory[fact.fact_key] != fact.value:
            raise ValueError(f"同一主体存在互相矛盾的可见事实：{fact.fact_key}")
        memory[fact.fact_key] = fact.value
    expected.update(memory)
    for claim in structured_claims:
        if _is_bound_assertion(text, claim) and claim.fact_key in expected:
            value = expected[claim.fact_key]
            if claim.value != value:
                violations.append(FactViolation(claim.fact_key, value, claim.value))
    return violations


class StagedDisclosureViolation(ValueError):
    """The reply tries to disclose a stage before it is authorized."""


@dataclass(frozen=True, slots=True)
class DisclosureProgress:
    conversation_id: UUID
    person_id: UUID
    current_stage: Literal[0, 1, 2] = 0
    stage_delivered_world_time: datetime | None = None
    stage_delivered_channel_seq: int | None = None


@dataclass(frozen=True, slots=True)
class InboundDisclosureTrigger:
    message_id: UUID
    conversation_id: UUID
    sender_person_id: UUID
    text: str
    sent_world_time: datetime
    trusted_channel_seq: int | None = None


def _disclosure_keyword(text: str, keywords: Iterable[str]) -> bool:
    folded = normalize("NFKC", text).casefold()
    for value in keywords:
        value = normalize("NFKC", value).casefold()
        ascii_word = value.isascii() and value.isalpha()
        if ascii_word and re.search(rf"(?<![a-z0-9]){re.escape(value)}(?![a-z0-9])", folded):
            return True
        if not ascii_word and value in folded:
            return True
    return False


def _compact_disclosure(text: str) -> str:
    return "".join(char for char in normalize("NFKC", text).casefold() if char.isalnum())


def _states_disclosure_preference(topic: DisclosureTopicSpec, text: str, topic_bound: bool) -> bool:
    first = topic.stages[0]
    primary = first.answer_markers
    markers = (*primary, *first.contextual_answer_markers) if topic_bound else primary
    responses = "|".join(re.escape(_compact_disclosure(marker)) for marker in markers)
    endings = "|".join(re.escape(_compact_disclosure(marker)) for marker in first.answer_suffixes)
    speaker = r"(?:我(?:平时|一般|其实)?)?" if topic_bound else r"我(?:平时|一般|其实)?"
    suffix = rf"(?:{endings})?" if endings else ""
    role_statement = re.compile(rf"{speaker}(?:{responses})(?:的|啊|啦|呀|吧)?{suffix}")
    for sentence, punctuation in _SENTENCE.findall(text):
        clauses = _CLAUSE_SPLIT.split(sentence)
        if "？" in punctuation or "?" in punctuation:
            clauses = clauses[:-1]
        if any(role_statement.fullmatch(_compact_disclosure(part)) for part in clauses):
            return True
    return False


def _cannot_use_disclosure_account(
    topic: DisclosureTopicSpec, text: str, topic_bound: bool
) -> bool:
    names = "|".join(re.escape(_compact_disclosure(word)) for word in topic.topic_keywords)
    account_types = r"(?:账号|账户|号)"
    reference = r"(?:我(?:的)?|这(?:个)?|那(?:个)?|原来的|以前的|新|旧)?"
    named = rf"(?:{names}){account_types}?"
    account = (
        rf"(?:{reference}(?:{named}|{account_types}))?" if topic_bound else rf"{reference}{named}"
    )
    timing = r"(?:现在|目前|暂时|之前|以前|已经|也|都|还是)*"
    account_statement = re.compile(
        rf"(?:我)?{timing}(?:{account}{timing}用不了|用不了{account})(?:了|啦|啊|呀|吧|呢)?"
    )
    return any(
        account_statement.fullmatch(_compact_disclosure(part)) for part in _PARTS.split(text)
    )


def disclosure_stage_for_text(
    topic: DisclosureTopicSpec,
    text: str,
    *,
    topic_bound: bool = False,
    personal_request: bool = False,
) -> Literal[0, 1, 2]:
    compact = _compact_disclosure(text)
    in_topic = topic_bound or _disclosure_keyword(text, topic.topic_keywords)
    second = topic.stages[1]
    if (
        any(_compact_disclosure(word) in compact for word in second.answer_markers)
        or (
            in_topic
            and any(
                word != "用不了" and _compact_disclosure(word) in compact
                for word in second.contextual_answer_markers
            )
        )
        or (
            "用不了" in compact
            and "用不了" in second.contextual_answer_markers
            and _cannot_use_disclosure_account(topic, text, topic_bound)
        )
    ):
        return 2
    if _states_disclosure_preference(topic, text, personal_request):
        return 1
    return 0


def _belongs_to_disclosure(progress: DisclosureProgress, inbound: InboundDisclosureTrigger) -> bool:
    return (
        inbound.sender_person_id == progress.person_id
        and inbound.conversation_id == progress.conversation_id
    )


def _is_new_follow_up(
    topic: DisclosureTopicSpec,
    progress: DisclosureProgress,
    inbound: InboundDisclosureTrigger,
    at: datetime,
) -> bool:
    delivered_at = progress.stage_delivered_world_time
    if (
        delivered_at is None
        or not _belongs_to_disclosure(progress, inbound)
        or not delivered_at <= inbound.sent_world_time <= at
    ):
        return False
    delivered_seq = progress.stage_delivered_channel_seq
    inbound_seq = inbound.trusted_channel_seq
    return (
        inbound.sent_world_time > delivered_at
        or (delivered_seq is not None and inbound_seq is not None and inbound_seq > delivered_seq)
    ) and _matches_follow_up(topic, inbound.text)


def _matches_follow_up(topic: DisclosureTopicSpec, text: str) -> bool:
    compact = _compact_disclosure(text)
    exact_requests = (*topic.standalone_follow_ups, *topic.follow_up_keywords)
    if any(compact == _compact_disclosure(word) for word in exact_requests):
        return True
    if not _disclosure_keyword(text, topic.topic_keywords):
        return False
    names = "|".join(re.escape(_compact_disclosure(word)) for word in topic.topic_keywords)
    account = rf"(?:{names})(?:号)?"
    role = r"(?:你|妳|您)"
    owned = rf"{role}(?:的)?{account}"
    requests: tuple[str, ...] = (
        rf"(?:{role}(?:的)?)?{account}(?:是多少|多少|怎么加|怎么搜)?",
        rf"(?:我)?(?:能不能|可不可以|可以|能|想)?(?:再)?加(?:一下|下|个)?(?:{role}(?:的)?)?{account}",
        rf"(?:可不可以|可以|能不能|能)?(?:把{owned}(?:给|发)(?:我)?|(?:给|发)(?:我)?{owned})",
        rf"(?:{role})?(?:怎么|为什么|为啥)(?:{role})?(?:不用|不玩|不能用|用不了|不注册){account}",
    )
    if _disclosure_keyword(text, topic.question_markers):
        requests += (rf"{role}(?:现在|平时)?(?:有|还用|用不用|用|不用|不玩|用不了){account}",)
    suffix = r"(?:吗|嘛|么|呢|呗|啊|行吗|可以吗|好吗)?"
    return any(re.fullmatch(rf"(?:那|所以)?{request}{suffix}", compact) for request in requests)


def authorize_disclosure(
    topic: DisclosureTopicSpec,
    progress: DisclosureProgress,
    requested_stage: Literal[0, 1, 2],
    *,
    trigger_inbound_message_ids: frozenset[UUID],
    inbound_messages: Iterable[InboundDisclosureTrigger],
    at: datetime,
) -> None:
    """Check the specific thought's inbound sources at generation and again at send."""
    if requested_stage < 2:
        return
    if progress.current_stage < 1 or not any(
        inbound.message_id in trigger_inbound_message_ids
        and _is_new_follow_up(topic, progress, inbound, at)
        for inbound in inbound_messages
    ):
        raise StagedDisclosureViolation(topic.stages[1].key)


def check_disclosure_reply(
    topic: DisclosureTopicSpec,
    progress: DisclosureProgress,
    text: str,
    *,
    trigger_inbound_message_ids: frozenset[UUID],
    inbound_messages: Iterable[InboundDisclosureTrigger],
    at: datetime,
) -> Literal[0, 1, 2]:
    """Derive the stage from the actual part instead of model-declared metadata."""
    bound = tuple(
        inbound
        for inbound in inbound_messages
        if inbound.message_id in trigger_inbound_message_ids
        and _belongs_to_disclosure(progress, inbound)
        and inbound.sent_world_time <= at
    )
    personal_request = any(_matches_follow_up(topic, inbound.text) for inbound in bound)
    topic_bound = personal_request or any(
        _disclosure_keyword(inbound.text, topic.topic_keywords) for inbound in bound
    )
    stage = disclosure_stage_for_text(
        topic, text, topic_bound=topic_bound, personal_request=personal_request
    )
    authorize_disclosure(
        topic,
        progress,
        stage,
        trigger_inbound_message_ids=trigger_inbound_message_ids,
        inbound_messages=bound,
        at=at,
    )
    return stage


def record_disclosure_delivery(
    progress: DisclosureProgress,
    stage: Literal[1, 2],
    *,
    delivered_world_time: datetime | None,
    trusted_channel_seq: int | None = None,
) -> DisclosureProgress:
    """Record a confirmed, already-authorized part; cancellations carry no delivered time."""
    if delivered_world_time is None or stage <= progress.current_stage:
        return progress
    if stage == 1:
        return replace(
            progress,
            current_stage=1,
            stage_delivered_world_time=delivered_world_time,
            stage_delivered_channel_seq=trusted_channel_seq,
        )
    if (
        progress.stage_delivered_world_time is None
        or delivered_world_time < progress.stage_delivered_world_time
    ):
        raise StagedDisclosureViolation("阶段二送达前必须确认阶段一已送达")
    return replace(progress, current_stage=2)


type BlankFactSlot = Literal[
    "childhood_best_friend", "elementary_school", "favorite_childhood_snack"
]


class BlankFactConflict(ValueError):
    """The full reply cannot safely and consistently fill a white-listed slot."""


@dataclass(frozen=True, slots=True)
class BlankFactDetail:
    message_key: str
    fact_slot: BlankFactSlot
    fact_value: str


_BACKGROUND_QUESTION = re.compile(r"谁|叫啥|叫什[么麼]|名字|哪|啥|什[么麼]|[?？]")
_CHILDHOOD_FRAME = r"(?:的)?(?:(?:在|读|上|念)?小学|小时候|童年)(?:时|的时候|里)?[，,]?\s*"
_SLOT_QUESTIONS: Mapping[BlankFactSlot, str] = {
    "childhood_best_friend": (
        rf"{_CHILDHOOD_FRAME}(?:最(?:好|要好|亲)(?:的)?(?:那个|一个)?(?:朋友|玩伴|同学|闺蜜)|"
        r"(?:的?同学(?:里|中|当中)?[，,]?\s*)?(?:跟|和|与)?谁(?:(?:跟|和|与)你)?"
        r"(?:玩得最好|关系最好|最要好))"
    ),
    "elementary_school": (
        r"(?:(?:是)?(?:在|读|上)?哪(?:所|个)?小学|(?:是)?在哪(?:儿|里)上小学|"
        r"的?小学(?:是|叫|读的是|上的是|读的|上的|在哪|校名)?(?:什么学校|哪[所个儿里]|叫什么|叫啥|校名|什么|啥))"
    ),
    "favorite_childhood_snack": (
        rf"{_CHILDHOOD_FRAME}(?:最(?:喜欢|爱)(?:吃的?|的)?(?:是)?(?:什[么麼]|哪(?:种|个)|啥)?|的?)"
        r"(?:零食|零嘴|小吃)"
    ),
}
_DEFLECTION = (
    r"(?:太久了?|都那么久了|小时候的事了?|小学的事了?|"
    r"(?:我\s*)?(?:(?:实在|真的|真|已经|有点|都|完全)\s*)?"
    r"(?:记不清(?:楚)?|想不起来|不记得|忘了|给忘了|得想想)(?:了|啦|诶|呀|啊|呢)?|"
    r"(?:都)?是(?:幼儿园|小时候|小学|以前)(?:的事|那些事)(?:了|啦|啊)?|"
    r"[你妳您]呢|"
    r"(?:你)?问(?:这个|这些)(?:干嘛|干什么|做什么)|"
    r"你(?:怎么|为啥|为什么)(?:突然)?问(?:这个|这些))"
)
_PURE_DEFLECTION = re.compile(rf"{_DEFLECTION}(?:\s*{_DEFLECTION})*")
_SLOT_REPLY_TOPICS: Mapping[BlankFactSlot, re.Pattern[str]] = {
    "childhood_best_friend": re.compile(
        rf"(?:{_SLOT_QUESTIONS['childhood_best_friend']}|最(?:好|要好|亲)的?(?:朋友|玩伴|同学|闺蜜))"
    ),
    "elementary_school": re.compile(rf"(?:{_SLOT_QUESTIONS['elementary_school']}|小学)"),
    "favorite_childhood_snack": re.compile(
        rf"(?:{_SLOT_QUESTIONS['favorite_childhood_snack']}|最(?:喜欢|爱)的?(?:零食|零嘴|小吃)|零食)"
    ),
}
_ECHO_END = re.compile(r"^\s*(?:叫(?:什么(?:名字)?|啥)|是(?:谁|什么|哪所)|呢|啊|呀|嘛)?\s*")
_HEDGE = r"(?:好像|应该|可能|大概|貌似)"
_FRIEND_SUBJECT = r"(?:[他她]|那个人|(?:我(?:的)?|那个)(?:朋友|同学|同桌|闺蜜|玩伴))"
_SLOT_ANSWER_CUES: Mapping[BlankFactSlot, re.Pattern[str]] = {
    "childhood_best_friend": re.compile(
        rf"(?:名字\s*(?:{_HEDGE})?\s*(?:是|叫)|{_HEDGE}\s*(?:也)?叫|"
        rf"(?:^|[\s了啦吧啊呢]|{_FRIEND_SUBJECT})\s*(?:也|就)?叫(?:做)?)"
        r"\s*(?![你我他她了醒车个辆])\w"
        r"|(?:跟|和|与)\s*\w+\s*(?:玩得最好|关系最好|最要好)"
    ),
    "elementary_school": re.compile(r"(?:在|念|读|上)\s*\w+?(?:小学|附小)|\w+(?:小学|附小)$"),
    "favorite_childhood_snack": re.compile(r"最(?:喜欢|爱)吃\s*\w"),
}
_BARE_ANSWER = re.compile(
    rf"(?:{_HEDGE}\s*)?(?:也?是\s*)?(?P<value>[\u3400-\u9fffA-Za-z0-9]{{1,4}}?|"
    r"[A-Za-z]+(?: [A-Za-z]+){0,2}?)(?:吧|来着|啊|啦|呢|吗)?"
)
_BARE_SNACK_ANSWER = re.compile(
    rf"(?:{_HEDGE}\s*)?(?:也?是\s*)?(?P<value>[\u3400-\u9fffA-Za-z0-9]{{1,8}}?)(?:吧|来着|啊|啦|呢|吗)?"
)
_SNACK_NON_ANSWER = re.compile(
    r"[我你他她它没不哪啥怎为谁吗？?]|"
    r"(?:今天|明天|后天|今晚|明晚|周[末一二三四五六日天]|下周|这周|本周|"
    r"上次|下次|刚才|现在|已经|打算|准备|要去|想去|那些事|那时候|干嘛|加油|收到|知道)"
)
_PLAN_DAY = r"(?:[这本下]周|[这本下]?周[末一二三四五六日天]|今天|明天|后天|今晚|明晚)"
_PLAN_MOVE = r"(?:不回(?:去|来)?|回(?:家|宿舍|去|来)|去(?:学校|超市|宿舍))"
_OTHER_SHORT_REPLY = re.compile(
    r"(?:[嗯哦]+|好(?:的)?|行|收到|没问题|知道了|加油|(?i:ok|okay)|"
    rf"{_PLAN_DAY}(?:早上|上午|中午|下午|晚上)?[\u3400-\u9fffA-Za-z0-9]*|"
    rf"(?:我|先)?{_PLAN_MOVE})(?:啊|呀|吧|啦|呢)?"
)
_SAFE_VALUES: Mapping[BlankFactSlot, re.Pattern[str]] = {
    "childhood_best_friend": re.compile(r"(?:[\u3400-\u9fff]{1,8}|[A-Za-z]+(?: [A-Za-z]+){0,2})"),
    "elementary_school": re.compile(r"[\u3400-\u9fffA-Za-z0-9]{1,24}"),
    "favorite_childhood_snack": re.compile(r"[\u3400-\u9fffA-Za-z0-9]{1,16}"),
}
_FORBIDDEN_VALUE = re.compile(r"或者|还是|可能|大概|就是|说不清|记不清|叫什么|另一个|还有")
_MULTIPLE_NAMES = re.compile(r"[或和跟与及]|\b(?:or|and|aka)\b", re.IGNORECASE)
_ANSWER_PREFIXES: Mapping[BlankFactSlot, str] = {
    "childhood_best_friend": r"(?:(?:我)?(?:小学|小时候)?(?:最好的朋友|最要好的朋友|最好的同学))?(?:好像|应该)?(?:叫|是|叫做)?",
    "elementary_school": r"(?:我)?(?:小学)?(?:在|是|念的是|读的是|上的是|念了|上了|上的|读的)?",
    "favorite_childhood_snack": r"(?:我)?(?:小时候|小学)?(?:最喜欢吃|最爱吃|最喜欢的零食是|最爱的零食是)?",
}


def recognize_blank_fact_slots(
    question: str, *, character_names: Iterable[str] = ()
) -> tuple[BlankFactSlot, ...]:
    """Recognize directly addressed background questions about the character."""
    roles = ("你", "妳", "您", *(name.strip() for name in character_names if name.strip()))
    owner = "|".join(map(re.escape, roles))
    slots: dict[BlankFactSlot, None] = {}
    for sentence, punctuation in _SENTENCE.findall(question):
        for slot, body in _SLOT_QUESTIONS.items():
            role_question = re.search(rf"(?:{owner})\s*(?:{body})", sentence)
            if role_question is not None and _BACKGROUND_QUESTION.search(
                sentence[role_question.start() :] + punctuation
            ):
                slots[slot] = None
    return tuple(slots)


def _entity_key(value: str) -> str:
    return "".join(char for char in normalize("NFKC", value).casefold() if char.isalnum())


def validate_self_fact_value(
    value: str,
    *,
    private_entities: Iterable[str],
    known_contact_names: Iterable[str],
    value_sources: Iterable[AudiencePolicy] = (),
) -> None:
    key = _entity_key(value)
    blocked = (
        _entity_key(item) for items in (private_entities, known_contact_names) for item in items
    )
    if (
        not key
        or any(name and name in key for name in blocked)
        or any(source != SELF_AUDIENCE for source in value_sources)
    ):
        raise BlankFactConflict("空白背景值无法作为共享的自身事实")


def _answer_matches(slot: BlankFactSlot, value: str, clause: str) -> bool:
    return (
        re.fullmatch(rf"{_ANSWER_PREFIXES[slot]}\s*{re.escape(value)}(?:吧|啊|啦|来着)?", clause)
        is not None
    )


def _blank_reply_topic(slots: Iterable[BlankFactSlot], clause: str) -> re.Match[str] | None:
    clause = re.sub(r"^(?:我(?:的)?|你问(?:我)?)\s*", "", clause)
    # "小学最好的朋友" echoes the friend slot when both that and school were asked.
    return max(
        (match for slot in slots if (match := _SLOT_REPLY_TOPICS[slot].match(clause))),
        key=lambda match: match.end(),
        default=None,
    )


def validate_blank_fact_batch(
    question_slots: Iterable[BlankFactSlot],
    messages: Mapping[str, str],
    details: Sequence[BlankFactDetail],
    *,
    private_entities: Iterable[str],
    known_contact_names: Iterable[str],
    committed: Mapping[BlankFactSlot, str] | None = None,
    legacy: Mapping[BlankFactSlot, str] | None = None,
    reserved: Mapping[BlankFactSlot, Iterable[str]] | None = None,
    value_sources: Mapping[BlankFactSlot, Iterable[AudiencePolicy]] | None = None,
) -> None:
    """Validate every part, including parts after a deflection, against actual reservations."""
    slots = frozenset(question_slots)
    blocked_names = tuple(private_entities)
    contact_names = tuple(known_contact_names)
    details_by_message: dict[str, list[BlankFactDetail]] = {}
    proposed: dict[BlankFactSlot, str] = {}
    for detail in details:
        slot, value, key = detail.fact_slot, detail.fact_value, detail.message_key
        if slot not in slots or key not in messages:
            raise BlankFactConflict("空白背景槽位或消息绑定无效")
        if (
            not _SAFE_VALUES[slot].fullmatch(value)
            or _FORBIDDEN_VALUE.search(value)
            or (slot == "childhood_best_friend" and _MULTIPLE_NAMES.search(value))
        ):
            raise BlankFactConflict("空白背景值必须是单个明确的取值")
        known = {
            mapping[slot]
            for mapping in (committed, legacy, proposed)
            if mapping is not None and slot in mapping
        }
        if reserved is not None:
            known.update(reserved.get(slot, ()))
        if known - {value}:
            raise BlankFactConflict(f"空白背景槽位已有不同取值：{slot}")
        validate_self_fact_value(
            value,
            private_entities=blocked_names,
            known_contact_names=contact_names,
            value_sources=() if value_sources is None else value_sources.get(slot, ()),
        )
        proposed[slot] = value
        details_by_message.setdefault(key, []).append(detail)
    if not slots:
        return
    protected = {name for raw in (*blocked_names, *contact_names) if (name := _entity_key(raw))}
    for key, text in messages.items():
        message_details = details_by_message.get(key, ())
        pending = set(message_details)
        clauses = [part.strip() for part in _PARTS.split(text) if part.strip()]
        if not clauses:
            raise BlankFactConflict("空白背景回复缺少正文")
        slot_context = False
        for clause in clauses:
            if _PURE_DEFLECTION.fullmatch(clause):
                slot_context = True
                continue
            bound = {
                detail
                for detail in message_details
                if _answer_matches(detail.fact_slot, detail.fact_value, clause)
            }
            if len(bound) > 1:
                raise BlankFactConflict("空白背景答复的分条未唯一绑定到一个槽位值")
            if bound:
                pending.difference_update(bound)
                slot_context = True
                continue
            topic = _blank_reply_topic(slots, clause)
            if topic is not None:
                rest = _ECHO_END.sub("", topic.string[topic.end() :])
                if rest and not _PURE_DEFLECTION.fullmatch(rest):
                    raise BlankFactConflict("空白背景回复附有未绑定的取值")
                slot_context = True
                continue
            if any(_SLOT_ANSWER_CUES[slot].search(clause) for slot in slots):
                raise BlankFactConflict("空白背景回复附有未绑定的取值")
            deflection = _PURE_DEFLECTION.match(clause)
            tail = clause[deflection.end() :].strip() if deflection else clause
            tail = tail.strip('“”‘’\u300c\u300d"')
            bare = _BARE_ANSWER.fullmatch(tail)
            if (
                bare is None
                and "favorite_childhood_snack" in slots
                and not _SNACK_NON_ANSWER.search(tail)
            ):
                bare = _BARE_SNACK_ANSWER.fullmatch(tail)
            tail_key = _entity_key(tail)
            candidate = bare["value"] if bare else ""
            looks_like_slot_value = (
                bare is not None
                # Exempt complete replies only, so a schedule fragment cannot hide a value.
                and not _OTHER_SHORT_REPLY.fullmatch(tail)
                and any(_SAFE_VALUES[slot].fullmatch(candidate) for slot in slots)
            )
            in_slot_context = slot_context or deflection is not None
            if (
                looks_like_slot_value
                or protected.intersection((_entity_key(candidate), tail_key))
                or (
                    in_slot_context
                    and any(len(name) >= 2 and name in tail_key for name in protected)
                )
            ):
                raise BlankFactConflict("空白背景回复附有未绑定的取值")
        if pending:
            raise BlankFactConflict("声明的空白背景值没有原样出现在所绑分条")
