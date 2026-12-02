"""角色事实的时刻查询与窄一致性检查。"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)

from human.core.clock import TZ

type FactValue = str | int | float | bool
type FactKey = tuple[str, str]


class FactEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_min_length=1, allow_inf_nan=False)

    subject: str
    fact_key: str
    value_type: Literal["str", "int", "float", "bool"]
    value: StrictStr | StrictInt | StrictFloat | StrictBool
    statement: str
    effective_from: AwareDatetime
    effective_until: AwareDatetime | None = None
    source_event_key: str

    @model_validator(mode="after")
    def validate_entry(self) -> Self:
        types = {"str": str, "int": int, "float": float, "bool": bool}
        if type(self.value) is not types[self.value_type]:
            raise ValueError("事实的值与 value_type 不一致")
        if self.effective_until is not None and self.effective_until <= self.effective_from:
            raise ValueError("事实的失效时刻必须晚于生效时刻")
        return self


def _beijing(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("事实查询时刻必须带时区")
    return value.astimezone(TZ)


def all_facts_at(history: Iterable[FactEntry], as_of: datetime) -> Mapping[FactKey, FactEntry]:
    """返回该时刻生效的事实，以主体和事实键组成的二元组为索引。"""
    at = _beijing(as_of)
    result: dict[FactKey, FactEntry] = {}
    for fact in history:
        if fact.effective_from <= at and (
            fact.effective_until is None or at < fact.effective_until
        ):
            key = (fact.subject, fact.fact_key)
            if key in result:
                raise ValueError(f"事实生效区间重叠：{key}")
            result[key] = fact
    return result


def facts_at(
    history: Iterable[FactEntry], as_of: datetime, *, subject: str
) -> Mapping[str, FactEntry]:
    """查询指定主体的事实，避免其他主体的同名事实覆盖结果。"""
    return {
        fact_key: fact
        for (_, fact_key), fact in all_facts_at(
            (fact for fact in history if fact.subject == subject), as_of
        ).items()
    }


@dataclass(frozen=True, slots=True)
class FactViolation:
    fact_key: str
    expected: FactValue
    actual: FactValue


_NUMERALS = dict(zip("零一二三四五六七八九", range(10), strict=True)) | {"两": 2, "〇": 0}
_COUNT = r"[0-9]{1,2}|[零〇一二两三四五六七八九十]{1,3}"
_TOTAL = r"(?:已经|已|一共|总共)"
_TAKEN = r"考(?:过了?|了)"
_CET6 = re.compile(
    rf"^(?:我\s*|自己\s*)?(?:{_TOTAL}\s*)?"
    rf"(?:{_TAKEN}\s*(?P<count>{_COUNT})\s*次\s*(?:英语)?六级|"
    rf"(?:英语)?六级\s*{_TOTAL}?\s*{_TAKEN}\s*(?P<count_after>{_COUNT})\s*次)"
    r"(?:了|啦)?$"
)
_SEMESTER = re.compile(
    r"^(?:(?:我|自己)\s*)?(?P<study>(?:在读|读的是|读|是)\s*)?(?P<term>大四[上下](?:学期)?)"
    r"(?:了|啦)?$"
)
_SENTENCE = re.compile(r"([^。！？!?；;\n]+)([。！？!?]*)")
_CLAUSE = re.compile(r"([^，、,.]+)([，、,.]*)")
_CLAUSE_JOIN = ("，", ",", "、")
_CONFIRMATION = re.compile(r"是不是|是吗|对不对|对吗|真的吗|对吧|是吧|吗|么")
_QUESTION_SUFFIX = re.compile(r"(?:来着(?:啊|呢)?|[吗么呢])$")
_CET6_OPTION = re.compile(rf"还是\s*(?:{_TAKEN}\s*)?(?:{_COUNT})\s*次(?:\s*(?:英语)?六级)?")
_SEMESTER_OPTION = re.compile(r"还是\s*(?:大四[上下](?:学期)?|[上下]学期)")
_PRESENT_TIME = r"(?:现在|目前|眼下|如今|这学期)"
_PRESENT_LEAD = re.compile(rf"^(?P<subject>(?:我|自己)\s*)?{_PRESENT_TIME}\s*")
_FUTURE_LEAD = re.compile(
    r"(?:我\s*)?(?:以后|之后|到时候|届时|下学期|下次|明天|下个月|考完这次|"
    rf"(?:明年|后年)(?:\s*(?:{_COUNT})\s*月)?|"
    rf"(?:再)?过\s*(?:{_COUNT}|几|半)\s*(?:个\s*)?(?:天|周|星期|月|年|小时|分钟)|再过)|"
    r"等(?!等|一下).+"
)
_UNASSERTED = re.compile(
    rf"^(?:(?:我|自己|[他她它你]们?|{_PRESENT_TIME}|本来)\s*)*"
    r"(?:(?:如果|假如|假设|万一|要是).*|可能|也许|大概|应该(?:会)?|是不是)"
)
_OTHER_SUBJECT = re.compile(
    r"^(?:[他她它你]|(?:我(?!\s*是)\s*(?:[^的]*的\s*)?)?"
    r"(?:表[哥姐弟妹]|堂[哥姐弟妹]|哥+|姐+|弟+|妹+|爸|妈|外婆|外公|爷爷|奶奶|"
    r"室友|舍友|闺蜜|[男女]?朋友|同学|对象|老师|导师|辅导员|同事|学[长姐弟妹]|家人))"
)


def _assertive_clauses(text: str) -> Iterator[tuple[str, bool, str]]:
    for sentence, terminators in _SENTENCE.findall(text):
        clauses = [
            (clause.strip(), punctuation.startswith(_CLAUSE_JOIN))
            for clause, punctuation in _CLAUSE.findall(sentence)
        ]
        last = len(clauses) - 1
        ends_in_question = "?" in terminators or "？" in terminators
        future = False
        unasserted = False
        owner: Literal["unknown", "self", "other"] = "unknown"
        for index, (clause, joined) in enumerate(clauses):
            unasserted_lead = _UNASSERTED.match(clause)
            if unasserted_lead:
                unasserted = True
            present = _PRESENT_LEAD.match(clause)
            if present:
                future = False
                clause = (present["subject"] or "") + clause[present.end() :]
            future_lead = _FUTURE_LEAD.match(clause)
            is_fact = bool(_CET6.fullmatch(clause) or _SEMESTER.fullmatch(clause))
            time_only = future_lead is not None and future_lead.end() == len(clause)
            if _OTHER_SUBJECT.match(clause):
                owner = "other"
            elif clause.startswith(("我", "自己")):
                owner = "self"
            elif clause and not (is_fact or time_only or unasserted_lead):
                owner = "unknown"
            if future_lead:
                future = True
            if not is_fact or future or unasserted or (index == last and ends_in_question):
                continue
            if index == 0 and owner == "unknown":
                owner = "self"
            if owner != "self":
                continue
            alternative = ""
            if joined and index < last:
                following = clauses[index + 1][0]
                if _CONFIRMATION.fullmatch(following):
                    continue
                suffix = _QUESTION_SUFFIX.search(following)
                if suffix:
                    alternative = following[: suffix.start()].rstrip()
                elif index + 1 == last and ends_in_question:
                    alternative = following
            yield clause, joined and present is None, alternative


def _attempt_count(count: str) -> int | None:
    if count.isascii():
        return int(count)
    if count in _NUMERALS:
        return _NUMERALS[count]
    tens, separator, units = count.partition("十")
    if separator and (not tens or tens in _NUMERALS) and (not units or units in _NUMERALS):
        return (1 if not tens else _NUMERALS[tens]) * 10 + (0 if not units else _NUMERALS[units])
    return None


def check_key_facts(text: str, self_facts: Mapping[str, FactEntry]) -> list[FactViolation]:
    """只检查明确的当前学期和已经完成的六级次数自述。"""
    violations: list[FactViolation] = []
    attempts = self_facts.get("cet6_attempts")
    semester = self_facts.get("semester")
    for clause, needs_predicate, alternative in _assertive_clauses(text):
        if (
            attempts is not None
            and not _CET6_OPTION.fullmatch(alternative)
            and (match := _CET6.fullmatch(clause))
        ):
            claimed = _attempt_count(match.group("count") or match.group("count_after"))
            if claimed is not None and claimed != attempts.value:
                violations.append(FactViolation("cet6_attempts", attempts.value, claimed))
        if (
            semester is not None
            and not _SEMESTER_OPTION.fullmatch(alternative)
            and (match := _SEMESTER.fullmatch(clause))
        ):
            if needs_predicate and not match["study"]:
                continue
            term = match.group("term")
            claimed_term = term if term.endswith("学期") else f"{term}学期"
            if claimed_term != semester.value:
                violations.append(FactViolation("semester", semester.value, claimed_term))
    return violations
