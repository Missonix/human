"""Immutable memory records and structured model outputs."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AliasChoices, AwareDatetime, BaseModel, ConfigDict, Field

from human.core.relationship import SignalKind


class VisibilityScope(StrEnum):
    SELF = "self"
    PUBLIC = "public"
    AUDIENCE = "audience"
    UNKNOWN = "unknown"


class SourceScene(StrEnum):
    SELF = "self"
    PUBLIC = "public"
    PRIVATE = "private"
    GROUP = "group"
    UNKNOWN = "unknown"


type TargetScene = Literal["private", "group"]
type FactValue = str | int | float | bool


@dataclass(frozen=True, slots=True)
class AudiencePolicy:
    visibility_scope: VisibilityScope
    source_scene: SourceScene
    audience_person_ids: tuple[UUID, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "visibility_scope", VisibilityScope(self.visibility_scope))
        object.__setattr__(self, "source_scene", SourceScene(self.source_scene))
        members = tuple(sorted(set(self.audience_person_ids)))
        if (self.visibility_scope == VisibilityScope.AUDIENCE) != bool(members):
            raise ValueError("仅 audience 受众范围必须携带非空成员集合。")
        object.__setattr__(self, "audience_person_ids", members)

    @property
    def scope_key(self) -> str:
        members = ",".join(str(person_id) for person_id in self.audience_person_ids)
        return f"{self.visibility_scope}:{self.source_scene}:{members}"

    @property
    def is_general(self) -> bool:
        return self.visibility_scope in (VisibilityScope.SELF, VisibilityScope.PUBLIC) and (
            self.source_scene in (SourceScene.SELF, SourceScene.PUBLIC)
        )


@dataclass(frozen=True, slots=True)
class Episode:
    episode_id: UUID
    text: str
    occurred_at: datetime
    audience: AudiencePolicy
    importance: float = 0.5
    emotion_intensity: float = 0.0
    search_tokens: frozenset[str] = frozenset()
    person_ids: frozenset[UUID] = frozenset()
    embedding: tuple[float, ...] | None = None
    source_effect_key: str | None = None
    consolidated_at: datetime | None = None
    base_strength: float = 0.60
    strength: float = 0.60
    base_at: datetime | None = None
    deepened_at: datetime | None = None
    recall_count: int = 0
    last_recalled_at: datetime | None = None

    def __post_init__(self) -> None:
        if self.base_at is None:
            object.__setattr__(self, "base_at", self.occurred_at)
        if any(
            not 0 <= score <= 1
            for score in (
                self.importance,
                self.emotion_intensity,
                self.base_strength,
                self.strength,
            )
        ):
            raise ValueError("经历的重要度、情绪强度和记忆强度必须在 0 到 1 之间。")


@dataclass(frozen=True, slots=True)
class BitemporalFact:
    fact_id: UUID
    subject: str
    fact_key: str
    value: FactValue
    audience: AudiencePolicy
    valid_from: datetime
    recorded_world_time: datetime
    valid_until: datetime | None = None
    superseded_world_time: datetime | None = None
    subject_person_id: UUID | None = None

    def __post_init__(self) -> None:
        endpoints = (
            self.valid_from,
            self.valid_until,
            self.recorded_world_time,
            self.superseded_world_time,
        )
        if any(endpoint is not None and endpoint.utcoffset() is None for endpoint in endpoints):
            raise ValueError("双时态事实的时间端点必须带时区。")
        if self.valid_until is not None and self.valid_until <= self.valid_from:
            raise ValueError("事实的有效区间结束必须晚于起点。")
        if self.superseded_world_time is not None and (
            self.superseded_world_time <= self.recorded_world_time
        ):
            raise ValueError("事实的记录区间结束必须晚于起点。")


@dataclass(frozen=True, slots=True)
class SelfNarrative:
    text: str
    audience: AudiencePolicy

    def __post_init__(self) -> None:
        if not self.audience.is_general:
            raise ValueError("自我叙事只能使用 self/public 来源。")


@dataclass(frozen=True, slots=True)
class ImpressionSummary:
    text: str
    audience: AudiencePolicy


@dataclass(frozen=True, slots=True)
class PersonImpressions:
    person_id: UUID
    public_summary: ImpressionSummary | None = None
    private_summary: ImpressionSummary | None = None

    def __post_init__(self) -> None:
        if self.public_summary is not None:
            policy = self.public_summary.audience
            if (policy.visibility_scope, policy.source_scene) != (
                VisibilityScope.PUBLIC,
                SourceScene.PUBLIC,
            ):
                raise ValueError("公开印象只允许公开来源。")
        if self.private_summary is not None:
            policy = self.private_summary.audience
            if policy.audience_person_ids != (self.person_id,) or policy.source_scene != (
                SourceScene.PRIVATE
            ):
                raise ValueError("私下印象必须绑定该人私聊受众。")


@dataclass(frozen=True, slots=True)
class LearnedTerm:
    term_id: UUID
    term: str
    normalized_term: str
    audience: AudiencePolicy
    origin: Literal["seed", "learned"] = "learned"
    status: Literal["heard", "adopted", "faded"] = "heard"
    term_kind: Literal["word", "emoji"] = "word"
    meaning: str | None = None
    example_text: str | None = None
    last_seen_world_time: datetime | None = None
    last_used_world_time: datetime | None = None
    faded_at: datetime | None = None
    adopted_at: datetime | None = None
    use_count: int = 0


@dataclass(frozen=True, slots=True)
class TermExposure:
    term_id: UUID
    audience: AudiencePolicy
    source_kind: Literal["inbound_message", "public_source", "outbound_message"]
    source_origin_key: str
    source_item_id: str
    session_key: str
    excerpt_text: str
    observed_world_time: datetime
    is_public_source: bool = False


@dataclass(frozen=True, slots=True)
class ScopedPersonProfile:
    person_id: UUID
    audience: AudiencePolicy
    display_name: str
    aliases: tuple[str, ...] = ()
    profile_summary: str | None = None
    mention_count: int = 0
    mention_sessions: int = 0
    last_mentioned_world_time: datetime | None = None


@dataclass(frozen=True, slots=True)
class PersonMention:
    person_id: UUID
    audience: AudiencePolicy
    source_message_id: UUID
    session_key: str
    observed_world_time: datetime
    is_inbound: bool = True


@dataclass(frozen=True, slots=True)
class MemoryMediaAsset:
    asset_id: UUID
    content_hash: str
    asset_kind: Literal["sticker", "photo", "image"]
    is_marked_sticker: bool
    description: str
    audience: AudiencePolicy


@dataclass(frozen=True, slots=True)
class MessageAttachment:
    attachment_id: UUID
    description: str
    audience: AudiencePolicy


@dataclass(frozen=True, slots=True)
class MessageReference:
    message_id: UUID
    audience: AudiencePolicy
    reply_to_message_id: UUID | None = None
    attachment_ids: tuple[UUID, ...] = ()


@dataclass(frozen=True, slots=True)
class ScheduledMemory:
    audience: AudiencePolicy
    title: str
    location: str | None = None
    actual_summary: str | None = None


class _MemoryOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


type _NonEmptyText = Annotated[str, Field(min_length=1)]
type _UnitScore = Annotated[float, Field(ge=0, le=1)]


class EpisodeDraft(_MemoryOutput):
    text: _NonEmptyText
    occurred_at: AwareDatetime
    importance: _UnitScore = 0.5
    emotion_intensity: _UnitScore = 0.0
    person_ids: tuple[UUID, ...] = ()


class FactDraft(_MemoryOutput):
    subject: _NonEmptyText
    fact_key: _NonEmptyText
    value: FactValue
    valid_from: AwareDatetime
    subject_person_id: UUID | None = None


class TermDraft(_MemoryOutput):
    term: _NonEmptyText
    source_message_ids: tuple[UUID, ...] = Field(min_length=1)
    character_fit: bool
    term_kind: Literal["word", "emoji"] = "word"
    meaning: str | None = None


class PersonMentionDraft(_MemoryOutput):
    display_name: _NonEmptyText
    source_message_ids: tuple[UUID, ...] = Field(min_length=1)


class CommitmentDraft(_MemoryOutput):
    source_message_id: UUID
    topic: _NonEmptyText
    when_text: _NonEmptyText
    kind: Literal["promise", "care"]


class CommitmentChangeDraft(_MemoryOutput):
    source_message_id: UUID
    handle: _NonEmptyText
    action: Literal["reschedule", "cancel", "satisfied"]
    when_text: _NonEmptyText | None = None


class RelationshipSignalDraft(_MemoryOutput):
    source_id: UUID = Field(validation_alias=AliasChoices("source_id", "source_message_id"))
    kind: SignalKind = Field(validation_alias=AliasChoices("kind", "signal_kind"))
    reason: Annotated[str, Field(max_length=240)] | None = None
    busy_until: AwareDatetime | None = None
    busy_mode: Literal["merge", "replace"] = "merge"


class DigestOutput(_MemoryOutput):
    episodes: tuple[EpisodeDraft, ...] = ()
    facts: tuple[FactDraft, ...] = ()
    terms: tuple[TermDraft, ...] = ()
    person_mentions: tuple[PersonMentionDraft, ...] = ()
    commitments: tuple[CommitmentDraft, ...] = ()
    commitment_updates: tuple[CommitmentChangeDraft, ...] = ()
    relationship_signals: tuple[RelationshipSignalDraft, ...] = ()


class ImpressionDraft(_MemoryOutput):
    person_id: UUID
    text: _NonEmptyText


class ConsolidateOutput(_MemoryOutput):
    episodes: tuple[EpisodeDraft, ...] = ()
    self_notes: tuple[_NonEmptyText, ...] = ()
    tomorrow_notes: str | None = None
    impressions: tuple[ImpressionDraft, ...] = ()


@dataclass(frozen=True, slots=True)
class MemoryJob:
    job_id: UUID
    kind: Literal["digest", "consolidate", "embed_backfill"]
    dedupe_key: str
    due_world_time: datetime
    conversation_id: UUID | None = None
    status: Literal["queued", "running", "done", "applied", "failed"] = "queued"
    attempt_count: int = 0
    finished_world_time: datetime | None = None
    applied_world_time: datetime | None = None

    def __post_init__(self) -> None:
        if (self.kind == "digest") != (self.conversation_id is not None):
            raise ValueError("仅 Digest 作业必须绑定会话。")
