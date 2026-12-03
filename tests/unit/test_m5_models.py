from dataclasses import replace
from datetime import datetime, timedelta
from uuid import UUID

import pytest

from human.core.clock import TZ
from human.memory.models import AudiencePolicy, SourceScene, VisibilityScope
from human.persona import load_character
from human.social.models import (
    MoodState,
    RelationshipImprint,
    RelationshipStage,
    active_imprints,
    initial_relationship_for_npc,
    initial_relationship_for_tier,
    stage_to_m4_tier,
)

_PERSON = UUID(int=1)
_NOW = datetime(2026, 12, 3, 8, tzinfo=TZ)


def test_npc_initial_relationships_match_the_character_pack() -> None:
    close = (RelationshipStage.CLOSE_FRIEND, 75, 68, 72, 100, True)
    family = (RelationshipStage.CLOSE_FRIEND, 85, 75, 80, 100, False)
    friend = (RelationshipStage.FRIEND, 55, 35, 45, 100, True)
    acquaintance = (RelationshipStage.ACQUAINTANCE, 30, 15, 30, 100, True)
    profiles = {
        "qiqi": close,
        "ruolin": close,
        "dad": family,
        "mom": family,
        "grandma": family,
        "niangao": family,
        "daju": family,
        "xiaoyu": friend,
        "zhao_min": friend,
        "chen_zihao": acquaintance,
        "advisor": acquaintance,
        "counselor": acquaintance,
        "zhou_yi": (RelationshipStage.COLD, 65, -25, 20, 45, True),
    }
    npcs = load_character("jiang-haiyi").npcs
    assert {npc.key for npc in npcs} == profiles.keys()
    for npc in npcs:
        card = initial_relationship_for_npc(_PERSON, npc.key)
        assert card.person_id == _PERSON
        assert (
            card.stage,
            card.familiarity,
            card.affection,
            card.trust,
            card.trust_ceiling,
            card.eligible_for_romance,
        ) == profiles[npc.key]
    assert initial_relationship_for_npc(_PERSON, "external") == initial_relationship_for_tier(
        _PERSON
    )


@pytest.mark.parametrize(
    ("tier", "scores"),
    [
        ("stranger", (0, 0, 15)),
        ("acquaintance", (25, 12, 25)),
        ("friend", (45, 32, 38)),
        ("close_friend", (70, 60, 62)),
    ],
)
def test_legacy_relationship_tiers_initialize_with_preserved_tier_and_scores(tier, scores) -> None:
    card = initial_relationship_for_tier(_PERSON, tier)
    assert stage_to_m4_tier(card.stage) == tier
    assert (card.familiarity, card.affection, card.trust) == scores


def test_m4_projection_covers_every_staged_relationship() -> None:
    assert {stage.value: stage_to_m4_tier(stage) for stage in RelationshipStage} == {
        "stranger": "stranger",
        "acquaintance": "acquaintance",
        "friend": "friend",
        "close_friend": "close_friend",
        "romantic_ambiguous": "close_friend",
        "dating": "close_friend",
        "cold": "stranger",
        "disgusted": "stranger",
        "blocked": "stranger",
    }


def test_imprints_keep_the_four_latest_current_entries_with_their_audience() -> None:
    audience = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (_PERSON,))
    imprints = [
        RelationshipImprint(str(i), audience, _NOW - timedelta(hours=i), _NOW + timedelta(hours=1))
        for i in range(7)
    ]
    expired = replace(imprints[-1], expires_at=_NOW)
    future = replace(imprints[0], created_at=_NOW + timedelta(minutes=2))
    assert active_imprints([expired, future, *reversed(imprints)], _NOW) == tuple(imprints[:4])


def test_social_records_reject_invalid_durable_state() -> None:
    with pytest.raises(ValueError, match="信任"):
        replace(initial_relationship_for_tier(_PERSON), trust=40, trust_ceiling=20)
    with pytest.raises(ValueError, match="忙碌豁免"):
        replace(initial_relationship_for_tier(_PERSON), busy_excuse_until=_NOW)
    with pytest.raises(ValueError, match="三维心情"):
        MoodState(energy=1.1)
