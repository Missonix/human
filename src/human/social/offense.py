"""Deterministic message screening and the single offense scoring contract."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Literal
from unicodedata import normalize

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from human.social.models import FRIEND_OR_CLOSER, RelationshipStage, SignalKind

if TYPE_CHECKING:
    from human.config import SocialConfig


class OffenseCategory(StrEnum):
    NONE = "none"
    BANTER = "banter"
    MINOR_OFFENSE = "minor_offense"
    SEVERE_ABUSE = "severe_abuse"


class OffenseSource(StrEnum):
    RULE = "rule"
    MODEL = "model"
    FALLBACK = "fallback"


OFFENSE_SIGNAL_KINDS = frozenset({SignalKind.MINOR_OFFENSE, SignalKind.SEVERE_ABUSE})
_BANTER_STAGES = FRIEND_OR_CLOSER | {RelationshipStage.ACQUAINTANCE}
_CLAUSE_BOUNDARY = re.compile(r"[,。.!?;…\n]+")
_QUOTED_SPEECH = re.compile(r"""“[^“”]*”|‘[^‘’]*’|「[^「」]*」|『[^『』]*』|"[^"]*"|'[^']*'""")
_REPORT_CONTEXT = re.compile(
    r"(?:[他她]|有人|别人|对方|室友|群里|同学|朋友|网友).{0,24}?(?:说|讲|骂|写|发|喊)"
    r"|(?:转述|引用|引述|复述|原话|我听到|我听见|我看到|被骂|告诉我)"
)
_INLINE_SPEECH_CUE = re.compile(r"(?:说|讲|骂|写|发|喊)(?:过|了|道|着)?(?:[我你他她]|:|$)")
_TRAILING_LAUGHTER = re.compile(r"(?:哈{2,}|[😂🤣🤭]+)+$")
_PARTICLES = frozenset({"啊", "呀", "吧", "啦", "呢", "吗"})

type _NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _OffenseSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class OffenseContextMessage(_OffenseSchema):
    author: Literal["peer", "character"]
    text: _NonEmptyText


class OffenseCheckInput(_OffenseSchema):
    text: _NonEmptyText
    stage: RelationshipStage
    recent_messages: tuple[OffenseContextMessage, ...] = Field(default=(), max_length=3)


class OffenseCheckOutput(_OffenseSchema):
    model_config = ConfigDict(
        json_schema_extra={"example": {"category": "none", "reason": "在转述别人的话"}}
    )

    category: OffenseCategory
    reason: Annotated[_NonEmptyText, Field(max_length=160)]


@dataclass(frozen=True, slots=True)
class RuleOffenseCheck:
    category: OffenseCategory
    reason: str
    requires_model: bool = False


@dataclass(frozen=True, slots=True)
class OffenseVerdict:
    category: OffenseCategory
    source: OffenseSource
    reason: str


def _compact(text: str) -> str:
    return "".join(normalize("NFKC", text).casefold().split())


def _clauses(text: str) -> tuple[str, ...]:
    return tuple(part for raw in _CLAUSE_BOUNDARY.split(text) if (part := _compact(raw)))


def _standalone_phrase(text: str, phrases: frozenset[str]) -> bool:
    return text in phrases or (text[-1:] in _PARTICLES and text[:-1] in phrases)


def _clear_banter(clauses: Sequence[str], phrases: frozenset[str]) -> bool:
    words = tuple(_TRAILING_LAUGHTER.sub("", clause) for clause in clauses)
    spoken = tuple(part for part in words if part)
    return bool(spoken) and all(_standalone_phrase(part, phrases) for part in spoken)


def rule_offense_check(
    text: str,
    stage: RelationshipStage,
    config: SocialConfig,
    *,
    visible_history: Sequence[OffenseContextMessage] = (),
) -> RuleOffenseCheck:
    """Mark direct abuse and familiar teasing, and flag ambiguous phrase hits for review."""
    offense = config.offense
    severe = frozenset(map(_compact, offense.severe_phrases))
    minor = frozenset(map(_compact, offense.minor_phrases))
    banter = frozenset(map(_compact, offense.banter_phrases))
    normalized = normalize("NFKC", text)
    clauses = _clauses(normalized)
    visible = _clauses(_QUOTED_SPEECH.sub("〈引文〉", normalized))
    # A bare speech verb can introduce a quote within one message. Across
    # messages, require an attribution or explicit indication of reported speech.
    if any(_standalone_phrase(clause, severe) for clause in visible):
        prior = visible_history[-1] if visible_history else None
        lead_in = _compact(prior.text) if prior is not None and prior.author == "peer" else ""
        if not (
            any(
                _REPORT_CONTEXT.search(clause) or _INLINE_SPEECH_CUE.search(clause)
                for clause in visible
            )
            or bool(_REPORT_CONTEXT.search(lead_in))
        ):
            return RuleOffenseCheck(OffenseCategory.SEVERE_ABUSE, "rule_direct_abuse")
    contextual_abuse = severe | frozenset(map(_compact, offense.threat_phrases))
    if any(phrase in clause for clause in clauses for phrase in contextual_abuse):
        return RuleOffenseCheck(OffenseCategory.SEVERE_ABUSE, "rule_abuse_needs_context", True)
    if any(phrase in clause for clause in clauses for phrase in minor):
        return RuleOffenseCheck(OffenseCategory.MINOR_OFFENSE, "rule_offense_needs_context", True)
    if stage in _BANTER_STAGES and _clear_banter(clauses, banter):
        return RuleOffenseCheck(OffenseCategory.BANTER, "rule_familiar_teasing")
    if any(phrase in clause for clause in clauses for phrase in banter):
        return RuleOffenseCheck(OffenseCategory.MINOR_OFFENSE, "rule_teasing_needs_context", True)
    return RuleOffenseCheck(OffenseCategory.NONE, "rule_no_offense_candidate")


def build_offense_check_input(
    text: str,
    stage: RelationshipStage,
    visible_history: Sequence[OffenseContextMessage],
    config: SocialConfig,
) -> OffenseCheckInput:
    """Take the most recent messages from audience-filtered history in chronological order."""
    return OffenseCheckInput(
        text=text,
        stage=stage,
        recent_messages=tuple(visible_history[-config.offense.context_messages :]),
    )


def resolve_offense_verdict(
    rule: RuleOffenseCheck, model: OffenseCheckOutput | None = None
) -> OffenseVerdict:
    """Resolve a rule decision, a successful contextual review, or a terminal fallback."""
    if not rule.requires_model:
        return OffenseVerdict(rule.category, OffenseSource.RULE, rule.reason)
    if model is not None:
        return OffenseVerdict(model.category, OffenseSource.MODEL, model.reason)
    return OffenseVerdict(OffenseCategory.NONE, OffenseSource.FALLBACK, rule.reason)


def offense_signal_kind(verdict: OffenseVerdict) -> SignalKind | None:
    if verdict.category is OffenseCategory.MINOR_OFFENSE:
        return SignalKind.MINOR_OFFENSE
    if verdict.category is OffenseCategory.SEVERE_ABUSE:
        return SignalKind.SEVERE_ABUSE
    return None


def may_score_relationship_signal(
    kind: SignalKind, *, origin: str, verdict: OffenseVerdict | None = None
) -> bool:
    """Authorize offense signals only when applying the matching offense-check verdict."""
    if origin == "offense_check":
        return (
            kind in OFFENSE_SIGNAL_KINDS
            and verdict is not None
            and kind == offense_signal_kind(verdict)
        )
    return kind not in OFFENSE_SIGNAL_KINDS
