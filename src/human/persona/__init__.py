"""随包角色、人设提示词和时刻级事实。"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from typing import Protocol

from human.core.clock import TZ
from human.persona.facts import FactEntry, FactViolation, all_facts_at, check_key_facts, facts_at
from human.persona.pack import (
    DEFAULT_CHARACTER,
    CharacterPack,
    CharacterPackError,
    CharacterVoice,
    DisclosureStageSpec,
    DisclosureTopicSpec,
    LocationSpec,
    load_character,
)

__all__ = [
    "DEFAULT_CHARACTER",
    "CharacterPack",
    "CharacterPackError",
    "CharacterVoice",
    "DisclosureStageSpec",
    "DisclosureTopicSpec",
    "FactEntry",
    "FactViolation",
    "LocationSpec",
    "WorldSnapshot",
    "all_facts_at",
    "check_key_facts",
    "facts_at",
    "load_character",
    "render_world_context",
]


class WorldSnapshot(Protocol):
    @property
    def character_slug(self) -> str: ...

    @property
    def world_progress_at(self) -> datetime: ...

    @property
    def facts(self) -> Iterable[FactEntry]: ...


def render_world_context(pack: CharacterPack, state: WorldSnapshot) -> str:
    """从已推进的快照读取到这一刻为止的自身事实。"""
    if state.character_slug != pack.voice.slug:
        raise ValueError("世界快照角色与当前人设不一致")
    current = facts_at(state.facts, state.world_progress_at, subject="self")
    today = state.world_progress_at.astimezone(TZ).date()
    year_difference = today.year - pack.birthday.year
    before_birthday = (today.month, today.day) < (pack.birthday.month, pack.birthday.day)
    age = year_difference - before_birthday
    fact_order = dict.fromkeys(
        [fact.fact_key for fact in pack.facts.initial if fact.subject == "self"] + list(current)
    )
    statements = "".join(current[key].statement for key in fact_order if key in current)
    return f"你最近的近况\n你现在 {age} 岁。{statements}"
