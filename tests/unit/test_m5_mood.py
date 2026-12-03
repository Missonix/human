from dataclasses import replace
from datetime import datetime, timedelta
from uuid import UUID

import pytest

from human.body import BodyState, IllnessState
from human.config import SocialConfig
from human.core.clock import TZ
from human.expression.chat import split_messages
from human.memory.models import AudiencePolicy, SourceScene, VisibilityScope
from human.memory.privacy import PUBLIC_AUDIENCE, SELF_AUDIENCE, UNKNOWN_AUDIENCE
from human.mind.chat import ChatOutput, MessageDraft, NewDetail
from human.social.models import (
    MoodState,
    RelationshipCard,
    RelationshipImprint,
    RelationshipStage,
    SignalKind,
)
from human.social.mood import (
    apply_relationship_mood,
    apply_world_event_mood,
    clamp_reply_messages,
    describe_mood_for_peer,
    mood_glance_multiplier,
    project_mood,
    reply_message_budget,
)
from human.social.prompt import render_social_context
from human.world.director import WorldEvent

pytestmark = pytest.mark.unit
NOW = datetime(2026, 12, 3, 14, tzinfo=TZ)
ALICE = UUID(int=1)
BOB = UUID(int=2)
ALICE_PRIVATE = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (ALICE,))


def test_mood_projects_from_body_and_daylight_then_rebounds_by_dimension() -> None:
    config = SocialConfig()
    healthy = BodyState(last_meal_at=NOW)
    unwell = BodyState(
        last_meal_at=NOW,
        fatigue=80,
        hunger=60,
        cold=50,
        period_pain="high",
        illness=IllnessState(
            kind="感冒", started_at=NOW, expected_end_at=NOW + timedelta(days=2), severity="mild"
        ),
    )
    noon = project_mood(MoodState(), healthy, NOW, config)
    night = project_mood(MoodState(), healthy, NOW + timedelta(hours=12), config)
    tired = project_mood(MoodState(), unwell, NOW, config)
    assert tired.valence < noon.valence
    assert tired.calmness < noon.calmness
    assert tired.energy < night.energy < noon.energy

    marked = MoodState(-0.8, -0.8, -0.8, NOW, ALICE_PRIVATE, "一件只和小 A 有关的事")
    at = NOW + timedelta(hours=12)
    rebound = project_mood(marked, healthy, at, config)
    resting = project_mood(MoodState(), healthy, at, config)
    assert rebound.valence - resting.valence == pytest.approx(-0.4)
    assert rebound.calmness - resting.calmness == pytest.approx(
        (marked.calmness - resting.calmness) / 4
    )
    assert rebound.energy - resting.energy == pytest.approx(
        (marked.energy - resting.energy) * 2 ** (-12 / 8)
    )
    assert (rebound.audience, rebound.reason) == (marked.audience, marked.reason)


def test_events_and_relationship_signals_keep_source_audience() -> None:
    config = SocialConfig()
    healthy = BodyState(last_meal_at=NOW)
    before = project_mood(MoodState(), healthy, NOW, config)
    event = WorldEvent(
        effect_key="exam",
        at=NOW,
        source="director",
        severity="medium",
        valence="negative",
        summary="小 A 家里约好的事落空了",
    )
    after_event = apply_world_event_mood(before, event, healthy, config, audience=ALICE_PRIVATE)
    assert after_event.valence < before.valence
    assert after_event.calmness < before.calmness
    assert after_event.energy < before.energy
    assert after_event.reason == event.summary
    after_support = apply_relationship_mood(
        after_event,
        SignalKind.EMPATHY_SUPPORT,
        healthy,
        NOW,
        config,
        audience=ALICE_PRIVATE,
        reason="小 A 陪她聊了会儿",
    )
    assert after_support.valence > after_event.valence
    assert after_support.calmness > after_event.calmness
    assert after_support.audience == ALICE_PRIVATE
    after_neglect = apply_relationship_mood(
        before, SignalKind.NEGLECT, healthy, NOW, config, audience=ALICE_PRIVATE
    )
    after_weighted_neglect = apply_relationship_mood(
        before, SignalKind.NEGLECT, healthy, NOW, config, audience=ALICE_PRIVATE, weight=1.6
    )
    assert after_weighted_neglect.valence - before.valence == pytest.approx(
        (after_neglect.valence - before.valence) * 1.6
    )


def test_mood_changes_glance_cadence_reply_budget_and_prompt_with_same_peer() -> None:
    config = SocialConfig()
    contact = RelationshipCard(BOB, stage=RelationshipStage.FRIEND)
    dull = MoodState(-0.5, 0.0, -0.5)
    tense = replace(dull, calmness=-0.5)
    neutral = MoodState()
    bright = MoodState(0.65, 0.0, 0.75)
    moods = [tense, dull, neutral, bright]
    budgets = [reply_message_budget(mood, contact.stage, config) for mood in moods]
    assert [(b.preferred_min, b.preferred_max, b.max_messages) for b in budgets] == [
        (1, 1, 1),
        (1, 2, 2),
        (1, 3, 3),
        (2, 4, 4),
    ]
    assert (
        mood_glance_multiplier(tense, config)
        >= mood_glance_multiplier(dull, config)
        > mood_glance_multiplier(neutral, config)
        > mood_glance_multiplier(bright, config)
    )
    for stage in (RelationshipStage.COLD, RelationshipStage.DISGUSTED):
        assert reply_message_budget(bright, stage, config).max_messages == 1
    for mood, budget, phrase in zip(
        moods, budgets, ("心里有点烦", "有点低落", "心情一般", "心情挺好")
    ):
        rendered = render_social_context(
            contact,
            mood,
            now=NOW,
            target_scene="private",
            target_members=frozenset({BOB}),
            config=config,
        )
        assert phrase in rendered
        assert budget.guidance in rendered


def test_reply_clamp_preserves_m2_m4_bound_drafts_and_message_order() -> None:
    messages = [MessageDraft(key=f"m{i}", text=f"第 {i} 句") for i in range(1, 6)]
    mood = MoodState(energy=-0.8)
    budget = reply_message_budget(mood, RelationshipStage.FRIEND, SocialConfig())
    assert clamp_reply_messages(messages, budget) == tuple(messages[:2])
    assert clamp_reply_messages(messages, budget, protected_keys=frozenset({"m5"})) == (
        messages[0],
        messages[4],
    )
    assert clamp_reply_messages(
        messages, budget, protected_keys=frozenset({"m5", "m2", "m3", "unknown"})
    ) == (messages[1], messages[2], messages[4])
    assert clamp_reply_messages(messages[:1], budget) == (messages[0],)


def test_tense_reply_clamp_counts_outbound_parts_and_keeps_protected_sources() -> None:
    budget = reply_message_budget(
        MoodState(calmness=-0.75), RelationshipStage.FRIEND, SocialConfig()
    )
    long_draft = MessageDraft(key="long", text="字" * 81)
    output = ChatOutput(reply="now", inner_thought="回一句", messages=[long_draft])
    parts = split_messages(output)
    assert [(part.source_message_key, len(part.text)) for part in parts] == [
        ("long", 40),
        ("long", 40),
        ("long", 1),
    ]
    assert clamp_reply_messages(parts, budget) == (parts[0],)

    left = MessageDraft(key="left", text="我拿到新雨伞了")
    right = MessageDraft(key="right", text="我下周搬去新宿舍")
    mixed = ChatOutput(
        reply="now",
        inner_thought="有两件新事",
        messages=[left, long_draft, right],
        new_details=[
            NewDetail(message_key=left.key, text=left.text),
            NewDetail(message_key=right.key, text=right.text),
        ],
    )
    mixed_parts = split_messages(mixed)
    bound_keys = frozenset(detail.message_key for detail in mixed.new_details)
    assert clamp_reply_messages(mixed_parts, budget, protected_keys=bound_keys) == (
        mixed_parts[0],
        mixed_parts[-1],
    )
    assert clamp_reply_messages(
        mixed_parts, budget, protected_keys=bound_keys | {long_draft.key}
    ) == tuple(mixed_parts)


def test_context_never_reveals_private_mood_reason_or_imprint_to_another_room() -> None:
    mood = MoodState(
        valence=-0.6, calmness=-0.4, energy=-0.6, audience=ALICE_PRIVATE, reason="家里考试的私事"
    )
    mark = RelationshipImprint(
        "刚提起家人的秘密", ALICE_PRIVATE, NOW - timedelta(hours=1), NOW + timedelta(hours=1)
    )
    expired = RelationshipImprint("失效的旧情绪", ALICE_PRIVATE, NOW - timedelta(days=1), NOW)
    assert mood.reason is not None
    assert mood.reason in describe_mood_for_peer(mood, "private", frozenset({ALICE}))
    assert mood.reason not in describe_mood_for_peer(mood, "group", frozenset({ALICE, BOB}))
    config = SocialConfig()
    contexts = {
        person: render_social_context(
            RelationshipCard(person),
            mood,
            now=NOW,
            target_scene="private",
            target_members=frozenset({person}),
            config=config,
            imprints=(expired, mark),
        )
        for person in (ALICE, BOB)
    }
    assert mood.reason in contexts[ALICE]
    assert mark.text in contexts[ALICE]
    assert expired.text not in contexts[ALICE]
    assert mood.reason not in contexts[BOB]
    assert mark.text not in contexts[BOB]
    assert "有点低落" in contexts[BOB]
    assert "通常回 1 条" in contexts[BOB]


def test_default_mood_reason_requires_explicit_audience_to_render() -> None:
    reason = "一件没标受众的私事"
    mood = MoodState(valence=-0.6, reason=reason)
    members = frozenset({BOB})
    assert MoodState().audience == UNKNOWN_AUDIENCE
    assert mood.audience == UNKNOWN_AUDIENCE
    assert replace(MoodState(), reason=reason).audience == UNKNOWN_AUDIENCE
    assert reason not in describe_mood_for_peer(mood, "private", members)
    context = render_social_context(
        RelationshipCard(BOB),
        mood,
        now=NOW,
        target_scene="private",
        target_members=members,
        config=SocialConfig(),
    )
    assert reason not in context
    assert "有点低落" in context
    assert "通常回 1 到 2 条" in context
    for audience in (SELF_AUDIENCE, PUBLIC_AUDIENCE):
        assert reason in describe_mood_for_peer(
            replace(mood, audience=audience), "private", members
        )


def test_hidden_active_imprints_do_not_make_displaced_imprints_resurface() -> None:
    marks = [
        RelationshipImprint(
            f"新的私聊印记 {index}",
            ALICE_PRIVATE,
            NOW - timedelta(minutes=index),
            NOW + timedelta(hours=1),
        )
        for index in range(4)
    ]
    displaced = RelationshipImprint(
        "原先更早的公开印记",
        PUBLIC_AUDIENCE,
        NOW - timedelta(hours=1),
        NOW + timedelta(hours=1),
    )
    context = render_social_context(
        RelationshipCard(BOB),
        MoodState(),
        now=NOW,
        target_scene="private",
        target_members=frozenset({BOB}),
        config=SocialConfig(),
        imprints=(*marks, displaced),
    )
    assert displaced.text not in context
    assert all(mark.text not in context for mark in marks)
