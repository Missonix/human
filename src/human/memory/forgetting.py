"""Project memory strength from its baseline and record discrete reinforcements."""

from collections.abc import Set
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from math import exp
from uuid import UUID

from human.memory.models import Episode

type RecallKey = tuple[UUID, UUID]


def is_important(episode: Episode) -> bool:
    return episode.importance >= 0.7 or episode.emotion_intensity >= 0.7


def strength_at(episode: Episode, at: datetime) -> float:
    if is_important(episode):
        return episode.base_strength
    baseline = episode.base_at or episode.occurred_at
    days = (at.astimezone(UTC) - baseline.astimezone(UTC)) / timedelta(days=1)
    decay_per_day = 0.30 * (1.0 - episode.importance)
    return max(0.05, episode.base_strength * exp(-decay_per_day * max(0.0, days)))


def project_forgetting(episode: Episode, at: datetime) -> Episode:
    """Project the displayed strength while retaining the same decay baseline."""
    return replace(episode, strength=strength_at(episode, at))


def deepen_at_bedtime(episode: Episode, at: datetime) -> Episode:
    if episode.consolidated_at is not None or episode.deepened_at is not None:
        return episode
    if not is_important(episode):
        return episode
    strength = min(1.0, episode.base_strength + 0.20)
    return replace(episode, strength=strength, base_strength=strength, deepened_at=at)


def reinforce_recall(
    episode: Episode, *, thought_id: UUID, at: datetime, recalled: Set[RecallKey]
) -> Episode:
    """Apply a new recall. Persist its key and the result atomically within a character."""
    if (thought_id, episode.episode_id) in recalled:
        return episode
    baseline = episode.base_at or episode.occurred_at
    new_baseline = max(baseline.astimezone(UTC), at.astimezone(UTC))
    current = strength_at(episode, new_baseline)
    strength = min(1.0, current + 0.15 * (1.0 - current))
    return replace(
        episode,
        base_strength=strength,
        strength=strength,
        base_at=new_baseline,
        recall_count=episode.recall_count + 1,
        last_recalled_at=max(
            at, episode.last_recalled_at or at, key=lambda instant: instant.astimezone(UTC)
        ),
    )
