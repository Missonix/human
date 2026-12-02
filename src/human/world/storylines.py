"""Select and apply role-specific storyline phases and fact transitions."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import groupby

from pydantic import AwareDatetime, BaseModel, ConfigDict

from human.persona.facts import FactEntry
from human.persona.pack import StorylineSpec
from human.world.seed import effect_number


class StorylineState(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    stage: str
    started_at: AwareDatetime
    statement: str
    branch: str | None = None

    @property
    def effect_key(self) -> str:
        return f"storyline:{self.key}:{self.stage}"


def select_phases(
    storylines: Iterable[StorylineSpec], *, world_seed: int, rules_version: str
) -> tuple[StorylineState, ...]:
    """Resolve alternatives at the same instant using a stable storyline effect key."""
    selected = []
    for story in storylines:
        for at, candidates_iter in groupby(story.phases, key=lambda phase: phase.start_at):
            candidates = tuple(candidates_iter)
            if len(candidates) == 1:
                phase = candidates[0]
            else:
                key = f"storyline:{story.key}:{at.isoformat()}"
                phase = candidates[effect_number(world_seed, rules_version, key) % len(candidates)]
            selected.append(
                StorylineState(
                    key=story.key,
                    stage=phase.key,
                    started_at=at,
                    statement=phase.statement,
                    branch=phase.branch,
                )
            )
    return tuple(sorted(selected, key=lambda item: (item.started_at, item.key)))


def apply_fact_transitions(
    history: tuple[FactEntry, ...], changes: Iterable[FactEntry]
) -> tuple[FactEntry, ...]:
    entries = list(history)
    for change in changes:
        key = (change.subject, change.fact_key)
        for index in range(len(entries) - 1, -1, -1):
            last = entries[index]
            if key != (last.subject, last.fact_key):
                continue
            if last.effective_from >= change.effective_from:
                raise ValueError(f"事实转换顺序错误：{key}")
            if last.effective_until is None or change.effective_from < last.effective_until:
                entries[index] = last.model_copy(update={"effective_until": change.effective_from})
            break
        entries.append(change)
    return tuple(entries)
