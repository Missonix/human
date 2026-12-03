from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest

from human.memory.forgetting import deepen_at_bedtime, project_forgetting, reinforce_recall
from human.memory.models import Episode
from human.memory.privacy import SELF_AUDIENCE

pytestmark = pytest.mark.unit

OCCURRED = datetime(2026, 12, 1, tzinfo=UTC)
EPISODE_ID, THOUGHT_ID = UUID(int=1), UUID(int=2)


def test_day_by_day_projection_equals_catchup_and_keeps_baseline():
    original = Episode(EPISODE_ID, "下楼买早餐", OCCURRED, SELF_AUDIENCE, importance=0.2)
    assert original.base_strength == original.strength == 0.60
    assert original.base_at == OCCURRED
    advanced = original
    for day in range(1, 4):
        advanced = project_forgetting(advanced, OCCURRED + timedelta(days=day))
    three_days = OCCURRED + timedelta(days=3)
    catchup = project_forgetting(original, three_days)
    assert catchup == advanced == project_forgetting(catchup, three_days)
    assert catchup.base_strength == 0.60 > catchup.strength > 0.05
    assert project_forgetting(original, OCCURRED + timedelta(days=600)).strength == 0.05


@pytest.mark.parametrize(("importance", "emotion"), [(0.7, 0.2), (0.3, 0.7)])
def test_important_or_emotional_episode_never_decays_and_deepens_only_once(importance, emotion):
    original = Episode(
        EPISODE_ID,
        "拿到录取通知",
        OCCURRED,
        SELF_AUDIENCE,
        importance=importance,
        emotion_intensity=emotion,
    )
    late = OCCURRED + timedelta(days=60)
    assert project_forgetting(original, late).strength == 0.60
    deepened = deepen_at_bedtime(original, late)
    assert deepened.base_strength == deepened.strength == 0.80
    assert deepened.deepened_at == late
    assert deepen_at_bedtime(deepened, late + timedelta(days=1)) == deepened
    assert project_forgetting(deepened, late + timedelta(days=200)) == deepened
    consolidated = replace(original, consolidated_at=late)
    assert deepen_at_bedtime(consolidated, late + timedelta(days=1)) == consolidated


def test_recall_reinforces_current_projected_strength_at_most_once_per_thought():
    original = Episode(EPISODE_ID, "在二楼吃了麻辣烫", OCCURRED, SELF_AUDIENCE)
    late = OCCURRED + timedelta(days=3)
    before = project_forgetting(original, late).strength
    recalled = reinforce_recall(original, thought_id=THOUGHT_ID, at=late, recalled=set())
    assert recalled.strength == before + 0.15 * (1.0 - before)
    assert recalled.base_strength == recalled.strength
    assert recalled.base_at == recalled.last_recalled_at == late
    assert recalled.recall_count == 1
    assert (
        reinforce_recall(
            recalled,
            thought_id=THOUGHT_ID,
            at=late + timedelta(hours=1),
            recalled={(THOUGHT_ID, EPISODE_ID)},
        )
        == recalled
    )
