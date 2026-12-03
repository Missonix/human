from dataclasses import replace
from datetime import datetime, timedelta
from uuid import UUID

import pytest

from human.config import SocialConfig
from human.core.clock import TZ
from human.memory.models import AudiencePolicy, SourceScene, VisibilityScope
from human.memory.privacy import PUBLIC_AUDIENCE, SELF_AUDIENCE
from human.social.models import MoodState, RelationshipCard, RelationshipStage
from human.social.proactive import (
    ProactiveCandidate,
    ProactiveContext,
    ProactiveSource,
    score_proactive_candidate,
    select_proactive_candidate,
)
from human.social.prompt import render_social_context

pytestmark = pytest.mark.unit
NOW = datetime(2026, 12, 3, 14, tzinfo=TZ)
ALICE = UUID(int=1)
BOB = UUID(int=2)
ALICE_PRIVATE = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (ALICE,))


def _context(stage: RelationshipStage = RelationshipStage.CLOSE_FRIEND) -> ProactiveContext:
    return ProactiveContext(
        RelationshipCard(BOB, stage=stage, familiarity=70, affection=63, trust=60),
        MoodState(0.5, 0.4, 0.6),
        "free",
        NOW,
    )


def test_proactive_source_respects_visibility_and_minimum_stage() -> None:
    config = SocialConfig()
    feed = ProactiveCandidate(
        BOB, ProactiveSource.SHARE_FEED, "feed", "看到有趣帖子", PUBLIC_AUDIENCE
    )
    event = ProactiveCandidate(
        BOB, ProactiveSource.SHARE_SELF_EVENT, "event", "刚从图书馆回来", SELF_AUDIENCE
    )
    miss = ProactiveCandidate(
        BOB, ProactiveSource.MISS_PEER, "peer", "想起来上回聊的电影", SELF_AUDIENCE
    )
    acquaintance = _context(RelationshipStage.ACQUAINTANCE)
    friend = _context(RelationshipStage.FRIEND)
    close = _context()
    assert score_proactive_candidate(feed, acquaintance, config) is not None
    assert score_proactive_candidate(event, acquaintance, config) is None
    assert score_proactive_candidate(event, friend, config) is not None
    assert score_proactive_candidate(miss, friend, config) is None
    assert score_proactive_candidate(miss, close, config) is not None
    assert score_proactive_candidate(feed, _context(RelationshipStage.COLD), config) is None

    private_note = replace(event, audience=ALICE_PRIVATE, cue="小 A 的私下日程")
    assert score_proactive_candidate(private_note, close, config) is None
    assert score_proactive_candidate(replace(miss, audience=ALICE_PRIVATE), close, config) is None
    alice_card = replace(close.card, person_id=ALICE)
    assert (
        score_proactive_candidate(
            replace(private_note, target_person_id=ALICE), replace(close, card=alice_card), config
        )
        is None
    )
    assert (
        score_proactive_candidate(
            replace(miss, audience=ALICE_PRIVATE, target_person_id=ALICE),
            replace(close, card=alice_card),
            config,
        )
        is not None
    )


def test_proactive_gates_schedule_mood_counts_cooldown_and_unanswered() -> None:
    config = SocialConfig()
    context = _context()
    card = context.card
    candidate = ProactiveCandidate(
        BOB, ProactiveSource.MISS_PEER, "movie", "想问问电影怎么样", SELF_AUDIENCE
    )
    score = score_proactive_candidate(candidate, context, config)
    assert score is not None
    day = NOW.date()
    blocked_contexts = [
        replace(context, phone_availability="unavailable"),
        replace(context, phone_availability="brief"),
        replace(context, mood=replace(context.mood, energy=-0.75)),
        replace(context, card=replace(card, proactive_today_count=1, proactive_day=day)),
        replace(context, global_today_count=3),
        replace(context, last_proactive_at=NOW - timedelta(hours=6) + timedelta(seconds=1)),
        replace(context, card=replace(card, consecutive_unanswered=2)),
    ]
    assert all(
        score_proactive_candidate(candidate, blocked, config) is None
        for blocked in blocked_contexts
    )
    yesterday = replace(card, proactive_today_count=1, proactive_day=day - timedelta(days=1))
    assert score_proactive_candidate(candidate, replace(context, card=yesterday), config) == score
    assert (
        score_proactive_candidate(
            candidate, replace(context, last_proactive_at=NOW - timedelta(hours=6)), config
        )
        == score
    )
    unanswered = replace(context, card=replace(card, consecutive_unanswered=1))
    decayed = score_proactive_candidate(candidate, unanswered, config)
    assert decayed is not None
    assert decayed.willingness == pytest.approx(score.willingness * 0.4)


def test_selection_is_stable_and_prompt_respects_recipient_and_due_promise() -> None:
    config = SocialConfig()
    context = _context()
    candidate = ProactiveCandidate(
        BOB, ProactiveSource.SHARE_FEED, "a", "想分享那只睡翻了的猫", PUBLIC_AUDIENCE
    )
    later = replace(candidate, source_id="b", cue="想分享新买的杯子")
    hidden = replace(
        candidate, source_id="0", audience=ALICE_PRIVATE, cue="小 A 的私事", strength=1
    )
    selected = select_proactive_candidate([later, hidden, candidate], context, config)
    assert selected is not None and selected.candidate == candidate
    assert select_proactive_candidate([candidate, later, hidden], context, config) == selected
    same_cue = replace(candidate, audience=SELF_AUDIENCE)
    assert select_proactive_candidate([same_cue, candidate], context, config) == selected
    assert select_proactive_candidate([candidate, same_cue], context, config) == selected

    first = render_social_context(
        context.card,
        context.mood,
        now=NOW,
        target_scene="private",
        target_members=frozenset({BOB}),
        config=config,
        proactive_cue=candidate,
        romantic_partner_id=ALICE,
        exclusivity_retry=True,
    )
    assert candidate.cue in first
    assert "绝不说让人内疚的话" in first
    assert "有喜欢的人" in first
    assert "重新想一遍" in first
    assert str(ALICE) not in first
    due = render_social_context(
        context.card,
        context.mood,
        now=NOW,
        target_scene="private",
        target_members=frozenset({BOB}),
        config=config,
        proactive_cue=candidate,
        has_due_promise=True,
    )
    assert candidate.cue not in due
    assert "绝不说让人内疚的话" in due
    wrong_room = render_social_context(
        context.card,
        context.mood,
        now=NOW,
        target_scene="private",
        target_members=frozenset({ALICE}),
        config=config,
        proactive_cue=candidate,
    )
    assert candidate.cue not in wrong_room
