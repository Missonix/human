"""读取并校验随 wheel 安装的结构化角色资源。"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import date, datetime, time
from functools import cache
from hashlib import blake2b
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    field_validator,
    model_validator,
)
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode

from human.core.clock import TZ
from human.core.errors import ConfigError
from human.persona.facts import FactEntry, all_facts_at

DEFAULT_CHARACTER = "jiang-haiyi"
_SLUG = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*")
_REFERENCE = re.compile(r"\{\{([a-z_]+)\}\}")
type Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]*$")]
type Residence = Literal["dorm", "home"]


class CharacterPackError(ConfigError, ValueError):
    """请求的角色不存在或角色资源校验失败。"""


class _ResourceLoader(yaml.SafeLoader):
    def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict[object, object]:
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ConstructorError(None, None, "角色资源包含重复的 YAML 键", node.start_mark)
        return mapping


class _ResourceModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_min_length=1, allow_inf_nan=False)


class FallbackWeather(_ResourceModel):
    temperature_c: Annotated[float, Field(ge=-100, le=65)]
    precipitation_mm: Annotated[float, Field(ge=0)]


class LocationSpec(_ResourceModel):
    city: str
    latitude: Annotated[float, Field(ge=-90, le=90)]
    longitude: Annotated[float, Field(ge=-180, le=180)]
    monthly_fallback_weather: dict[int, FallbackWeather]

    @field_validator("monthly_fallback_weather")
    @classmethod
    def complete_year(cls, months: dict[int, FallbackWeather]) -> dict[int, FallbackWeather]:
        if months.keys() != set(range(1, 13)):
            raise ValueError("降级天气必须包含 1–12 月")
        return months


class BodySpec(_ResourceModel):
    cold_sensitivity: Annotated[float, Field(gt=0, le=3)] = 1
    period_cycle_days: Annotated[int, Field(ge=2)] = 30
    last_period_start_date: date | None = None


class _CharacterSpec(_ResourceModel):
    slug: Identifier
    display_name: str
    nickname: str
    origin_at: AwareDatetime
    birthday: date
    self_member_id: Identifier | None = None
    group_member_aliases: tuple[Identifier, ...] = ()
    location: LocationSpec
    body: BodySpec

    @model_validator(mode="after")
    def validate_identity(self) -> Self:
        if len(set(self.group_member_aliases)) != len(self.group_member_aliases):
            raise ValueError("群成员别名必须唯一")
        if (self.self_member_id or self.slug) in self.group_member_aliases:
            raise ValueError("群成员别名必须区别于自身成员 ID")
        local_date = self.origin_at.astimezone(TZ).date()
        if self.birthday > local_date:
            raise ValueError("生日不得晚于角色起点")
        if (
            self.body.last_period_start_date is not None
            and self.body.last_period_start_date > local_date
        ):
            raise ValueError("生理期起点不得晚于角色起点")
        return self


class TermSpec(_ResourceModel):
    start_at: AwareDatetime
    end_at: AwareDatetime | None = None
    phase: Identifier
    semester: str
    residence: Residence

    @model_validator(mode="after")
    def validate_range(self) -> Self:
        if self.end_at is not None and self.end_at <= self.start_at:
            raise ValueError("校历阶段的结束必须晚于起点")
        return self


class CalendarEventSpec(_ResourceModel):
    key: Identifier
    title: str
    start_at: AwareDatetime
    end_at: AwareDatetime
    hard: bool = False
    location: str | None = None

    @model_validator(mode="after")
    def validate_range(self) -> Self:
        if self.end_at <= self.start_at:
            raise ValueError("日历事件的结束必须晚于起点")
        return self


class ClassSpec(_ResourceModel):
    key: Identifier
    title: str
    weekday: Annotated[int, Field(ge=0, le=6)]
    start_at: time
    end_at: time
    location: str | None = None

    @model_validator(mode="after")
    def validate_range(self) -> Self:
        if self.start_at.tzinfo is not None or self.end_at.tzinfo is not None:
            raise ValueError("课表必须使用北京时间的本地时分")
        if self.end_at <= self.start_at:
            raise ValueError("课程结束必须晚于起点")
        return self


class WeekendHomeSpec(_ResourceModel):
    anchor: date
    every_weeks: Annotated[int, Field(gt=0)]
    arrive_at: time
    leave_at: time

    @model_validator(mode="after")
    def validate_home_visit(self) -> Self:
        if self.anchor.weekday() != 5:
            raise ValueError("常规回家的日期锚点必须是周六")
        if self.arrive_at.tzinfo is not None or self.leave_at.tzinfo is not None:
            raise ValueError("常规回家必须使用北京时间的本地时分")
        return self


class CalendarSpec(_ResourceModel):
    wake_at: time
    sleep_at: time
    school_wake_at: time | None = None
    first_wake_at: time | None = None
    normal_sleep_at: time | None = None
    weekend_home: WeekendHomeSpec | None = None
    terms: tuple[TermSpec, ...] = Field(min_length=1)
    events: tuple[CalendarEventSpec, ...] = ()
    classes: tuple[ClassSpec, ...] = ()

    @model_validator(mode="after")
    def validate_calendar(self) -> Self:
        times = (
            self.wake_at,
            self.sleep_at,
            self.school_wake_at,
            self.first_wake_at,
            self.normal_sleep_at,
        )
        if any(value is not None and value.tzinfo is not None for value in times):
            raise ValueError("作息必须使用北京时间的本地时分")
        if not _unique(event.key for event in self.events):
            raise ValueError("日历事件键必须唯一")
        if not _unique(lesson.key for lesson in self.classes):
            raise ValueError("课程键必须唯一")
        if self.terms[-1].end_at is not None or any(
            previous.end_at != current.start_at
            for previous, current in zip(self.terms, self.terms[1:])
        ):
            raise ValueError("校历阶段必须顺序连续，最后一段保持开放")
        hard = sorted(
            (event for event in self.events if event.hard), key=lambda event: event.start_at
        )
        if any(previous.end_at > current.start_at for previous, current in zip(hard, hard[1:])):
            raise ValueError("固定硬事件时间重叠")
        classes = sorted(self.classes, key=lambda lesson: (lesson.weekday, lesson.start_at))
        if any(
            previous.weekday == current.weekday and previous.end_at > current.start_at
            for previous, current in zip(classes, classes[1:])
        ):
            raise ValueError("固定课程时间重叠")
        return self


class NpcSpec(_ResourceModel):
    key: Identifier
    display_name: str
    relationship: str
    description: str


class PhaseSpec(_ResourceModel):
    key: Identifier
    start_at: AwareDatetime
    statement: str
    branch: Identifier | None = None


class StorylineSpec(_ResourceModel):
    key: Identifier
    phases: tuple[PhaseSpec, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_phases(self) -> Self:
        if not _unique(phase.key for phase in self.phases):
            raise ValueError("故事线阶段键必须唯一")
        if self.phases[0].branch is not None:
            raise ValueError("故事线起点必须确定")
        if any(left.start_at > right.start_at for left, right in zip(self.phases, self.phases[1:])):
            raise ValueError("故事线阶段需按时间排序")
        phases_by_time: dict[AwareDatetime, list[PhaseSpec]] = {}
        for phase in self.phases:
            phases_by_time.setdefault(phase.start_at, []).append(phase)
        for phases in phases_by_time.values():
            branches = {phase.branch for phase in phases}
            if len(phases) == 1 and branches == {None}:
                continue
            if len(phases) < 2 or None in branches or len(phases) != len(branches):
                raise ValueError("同一时刻的分支至少有两个，且分支名唯一")
        return self


class FactsSpec(_ResourceModel):
    initial: tuple[FactEntry, ...] = Field(min_length=1)
    transitions: tuple[FactEntry, ...] = ()

    def validate_transitions(
        self, event_times: dict[str, datetime], branches: dict[str, str]
    ) -> None:
        value_types: dict[tuple[str, str], str] = {}
        for fact in (*self.initial, *self.transitions):
            key = (fact.subject, fact.fact_key)
            if value_types.setdefault(key, fact.value_type) != fact.value_type:
                raise ValueError(f"同一个事实键不能更换值类型：{key}")
        if not _unique(
            (fact.subject, fact.fact_key, fact.source_event_key) for fact in self.transitions
        ):
            raise ValueError("同一事件不可重复转换同一事实")
        simultaneous: dict[tuple[str, str, datetime], str | None] = {}
        for fact in self.transitions:
            if event_times.get(fact.source_event_key) != fact.effective_from:
                raise ValueError("事实转换必须与日历事件或故事里程碑的生效时刻一致")
            activation = (fact.subject, fact.fact_key, fact.effective_from)
            branch_owner = branches.get(fact.source_event_key)
            if activation in simultaneous and (
                branch_owner is None or simultaneous[activation] != branch_owner
            ):
                raise ValueError(f"同一时刻的事实转换会互相覆盖：{activation}")
            simultaneous[activation] = branch_owner


class SlangSpec(_ResourceModel):
    common_words: tuple[str, ...] = ()
    regional_words: dict[str, str] = Field(default_factory=dict)
    emoji: dict[str, str] = Field(default_factory=dict)
    usage: str


class DisclosureStageSpec(_ResourceModel):
    key: Identifier
    statement: str
    answer_markers: tuple[str, ...] = Field(min_length=1)
    contextual_answer_markers: tuple[str, ...] = ()
    answer_suffixes: tuple[str, ...] = ()


class DisclosureTopicSpec(_ResourceModel):
    topic_keywords: tuple[str, ...] = Field(min_length=1)
    follow_up_keywords: tuple[str, ...] = ()
    standalone_follow_ups: tuple[str, ...] = ()
    question_markers: tuple[str, ...] = ()
    stages: tuple[DisclosureStageSpec, DisclosureStageSpec]

    @model_validator(mode="after")
    def validate_stages(self) -> Self:
        first, second = self.stages
        if first.key == second.key:
            raise ValueError("分阶段口径的阶段键必须唯一")
        for keyword in (
            *self.topic_keywords,
            *self.follow_up_keywords,
            *self.standalone_follow_ups,
            *self.question_markers,
        ):
            if not keyword.strip():
                raise ValueError("分阶段口径的关键词不能为空白")
        for stage in self.stages:
            if any(
                not any(char.isalnum() for char in marker)
                for marker in (
                    *stage.answer_markers,
                    *stage.contextual_answer_markers,
                    *stage.answer_suffixes,
                )
            ):
                raise ValueError("口径识别词必须包含字母或数字")
        return self


class _ChatMannerSpec(_ResourceModel):
    rules: dict[Annotated[str, StringConstraints(pattern=r"^[a-z_]+$")], str]


class _Dialogue(_ResourceModel):
    title: str
    transcript: str


class _PersonaSpec(_ResourceModel):
    identity: str
    personality: str
    psychology_and_relationships: str
    voice: str
    reply_style: str
    conversational_boundaries: str
    honesty_and_capabilities: str
    dialogue_examples: tuple[_Dialogue, ...] = Field(min_length=1)
    adapted_rules: tuple[str, ...] = ()

    def render(self, manner: _ChatMannerSpec) -> str:
        template = "\n\n".join(
            (
                self.identity,
                self.personality,
                self.psychology_and_relationships,
                self.voice,
                self.reply_style,
                self.conversational_boundaries,
                self.honesty_and_capabilities,
            )
        )
        referenced = set(_REFERENCE.findall(template))
        adapted = set(self.adapted_rules)
        missing = (referenced | adapted) - manner.rules.keys()
        if missing:
            raise ValueError(f"人设引用了不存在的通用聊天规则：{sorted(missing)}")
        if referenced & adapted:
            raise ValueError("通用聊天规则不能同时引用和改写")
        inherited = tuple(
            rule
            for key, rule in manner.rules.items()
            if key not in referenced and key not in adapted
        )
        sections = (
            _REFERENCE.sub(lambda match: manner.rules[match[1]], template),
            *inherited,
            *(f"{example.title}\n{example.transcript}" for example in self.dialogue_examples),
        )
        return "\n\n".join(sections)


class CharacterVoice(_ResourceModel):
    slug: str
    display_name: str
    self_member_id: str
    group_member_aliases: tuple[str, ...]
    fixed_system_prefix: str
    persona_version: str
    character_root: Path | None = Field(default=None, repr=False, exclude=True)


class CharacterPack(_ResourceModel):
    voice: CharacterVoice
    nickname: str
    origin_at: AwareDatetime
    birthday: date
    location: LocationSpec
    body: BodySpec
    calendar: CalendarSpec
    npcs: tuple[NpcSpec, ...]
    storylines: tuple[StorylineSpec, ...]
    facts: FactsSpec
    slang: SlangSpec
    data_version: str
    disclosures: dict[Identifier, DisclosureTopicSpec] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        if self.calendar.terms[0].start_at > self.origin_at:
            raise ValueError("校历必须覆盖角色起点")
        if not _unique(npc.key for npc in self.npcs) or any(npc.key == "self" for npc in self.npcs):
            raise ValueError("NPC 的键必须唯一，并与 self 区别")
        if not _unique(story.key for story in self.storylines):
            raise ValueError("故事线的键必须唯一")
        if any(story.phases[0].start_at != self.origin_at for story in self.storylines):
            raise ValueError("故事线首阶段必须从角色起点生效")
        subjects = {npc.key for npc in self.npcs} | {"self"}
        event_times = {
            f"calendar:{event.key}": event.start_at for event in self.calendar.events
        } | {
            f"storyline:{story.key}:{phase.key}": phase.start_at
            for story in self.storylines
            for phase in story.phases[1:]
        }
        if any(
            fact.subject not in subjects for fact in (*self.facts.initial, *self.facts.transitions)
        ):
            raise ValueError("事实主体必须是 self 或角色包内的 NPC")
        if len(all_facts_at(self.facts.initial, self.origin_at)) != len(self.facts.initial):
            raise ValueError("初始事实必须在角色起点生效")
        if any(fact.effective_from <= self.origin_at for fact in self.facts.transitions):
            raise ValueError("事实转换必须晚于角色起点")
        branches = {
            f"storyline:{story.key}:{phase.key}": story.key
            for story in self.storylines
            for phase in story.phases[1:]
            if phase.branch is not None
        }
        self.facts.validate_transitions(event_times, branches)
        return self


def _unique[T](values: Iterable[T]) -> bool:
    values = tuple(values)
    return len(values) == len(set(values))


def _version(resources: dict[str, bytes], *names: str) -> str:
    content = blake2b(digest_size=20)
    for name in names:
        payload = resources[name]
        content.update(name.encode("utf-8"))
        content.update(b"\0")
        content.update(len(payload).to_bytes(8, "big"))
        content.update(payload)
    return content.hexdigest()


def load_character(
    slug: str = DEFAULT_CHARACTER, *, character_root: Path | None = None
) -> CharacterPack:
    """读取随包角色或显式提供的额外角色目录。"""
    if not isinstance(slug, str) or _SLUG.fullmatch(slug) is None:
        raise CharacterPackError(f"无效角色标识：{slug!r}")
    return _load_character(slug, character_root.resolve() if character_root is not None else None)


@cache
def _load_character(slug: str, character_root: Path | None) -> CharacterPack:
    root = files("human.characters")
    character = root.joinpath(slug)
    external_root = None
    if not character.is_dir() and character_root is not None:
        character = character_root / slug
        external_root = character_root
    if not character.is_dir():
        raise CharacterPackError(f"未知角色：{slug}")

    try:
        names = ("character", "persona", "facts", "calendar", "npcs", "storylines", "slang")
        resources = {name: character.joinpath(f"{name}.yaml").read_bytes() for name in names}
        resources["chat_manner"] = root.joinpath("_base", "chat_manner.yaml").read_bytes()
        raw = {
            name: yaml.load(payload, Loader=_ResourceLoader) for name, payload in resources.items()
        }
        disclosure_file = character.joinpath("disclosures.yaml")
        disclosures = (
            TypeAdapter(dict[Identifier, DisclosureTopicSpec]).validate_python(
                yaml.load(disclosure_file.read_bytes(), Loader=_ResourceLoader)
            )
            if disclosure_file.is_file()
            else {}
        )
        metadata = _CharacterSpec.model_validate(raw["character"])
        if metadata.slug != slug:
            raise ValueError("角色元数据的 slug 与目录名不一致")
        manner = _ChatMannerSpec.model_validate(raw["chat_manner"])
        persona = _PersonaSpec.model_validate(raw["persona"])
        voice = CharacterVoice(
            slug=slug,
            display_name=metadata.display_name,
            self_member_id=metadata.self_member_id or slug,
            group_member_aliases=metadata.group_member_aliases,
            fixed_system_prefix=persona.render(manner),
            persona_version=_version(resources, "chat_manner", "character", "persona", "slang"),
            character_root=external_root,
        )
        return CharacterPack(
            voice=voice,
            nickname=metadata.nickname,
            origin_at=metadata.origin_at,
            birthday=metadata.birthday,
            location=metadata.location,
            body=metadata.body,
            calendar=CalendarSpec.model_validate(raw["calendar"]),
            npcs=TypeAdapter(tuple[NpcSpec, ...]).validate_python(raw["npcs"]),
            storylines=TypeAdapter(tuple[StorylineSpec, ...]).validate_python(raw["storylines"]),
            facts=FactsSpec.model_validate(raw["facts"]),
            slang=SlangSpec.model_validate(raw["slang"]),
            data_version=_version(resources, "chat_manner", *names),
            disclosures=disclosures,
        )
    except (OSError, yaml.YAMLError, ValueError) as exc:
        raise CharacterPackError(f"角色包 {slug!r} 无效：{exc}") from exc
