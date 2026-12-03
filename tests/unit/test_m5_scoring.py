from dataclasses import replace
from datetime import datetime, timedelta
from uuid import UUID

import pytest

from human.config import SocialConfig
from human.core.clock import TZ
from human.social.models import (
    RelationshipStage,
    SignalKind,
    initial_relationship_for_npc,
    initial_relationship_for_tier,
)
from human.social.scoring import (
    RelationshipChange,
    apply_relationship_signal,
    decay_affection,
    explain_relationship,
    recover_trust_ceiling,
    settle_inbound,
    settle_neglect_interval,
)

START = datetime(2026, 12, 3, 8, tzinfo=TZ)
PERSON = UUID(int=1)
NPC = UUID(int=2)
CONFIG = SocialConfig()


def test_flattery_uses_rolling_count_and_exhausts_lifetime_cap() -> None:
    initial = initial_relationship_for_tier(PERSON, "close_friend")
    card = replace(initial, affection=69, trust=70)
    events: list[RelationshipChange] = []
    for day in range(21):
        for hour in range(5):
            at = START + timedelta(days=day, hours=hour)
            result = apply_relationship_signal(
                card,
                SignalKind.PRAISE_FLATTERY,
                at,
                CONFIG,
                history=events,
                romantic_intent="accept_ambiguous",
            )
            assert result.change is not None
            events.append(result.change)
            card = result.card

    first, seventh_first = events[0], events[30]
    assert seventh_first.weight == pytest.approx(1 / (1 + 0.25 * 30))
    assert 0 < seventh_first.delta_affection <= 0.30 * first.delta_affection
    assert events[35].weight == pytest.approx(1 / (1 + 0.25 * 34))
    assert card.affection - 69 == pytest.approx(CONFIG.flattery.affection_cap)
    assert events[-1].weight == 0
    assert card.stage == RelationshipStage.CLOSE_FRIEND


def test_flattery_aggregates_can_be_supplied_independently() -> None:
    initial = initial_relationship_for_tier(PERSON, "close_friend")
    first = apply_relationship_signal(initial, SignalKind.PRAISE_FLATTERY, START, CONFIG)
    assert first.change is not None
    at = START + timedelta(days=1)
    recent = apply_relationship_signal(
        first.card, SignalKind.PRAISE_FLATTERY, at, CONFIG, recent_praise_count=30
    )
    assert recent.change is not None
    assert recent.change.delta_affection == pytest.approx(1.5 / 8.5)
    for extras in (
        {"recent_praise_count": 30},
        {"recent_praise_count": 30, "lifetime_praise_affection": 15.95},
        {"lifetime_praise_affection": 15.95},
    ):
        result = apply_relationship_signal(
            first.card, SignalKind.PRAISE_FLATTERY, at, CONFIG, history=(first.change,), **extras
        )
        assert result.change is not None
        expected = 0.05 if "lifetime_praise_affection" in extras else 1.5 / 8.5
        assert result.change.delta_affection == pytest.approx(expected)
    lifetime_only = apply_relationship_signal(
        first.card,
        SignalKind.PRAISE_FLATTERY,
        at,
        CONFIG,
        history=(first.change,),
        lifetime_praise_affection=3.0,
    )
    assert lifetime_only.change is not None
    assert lifetime_only.change.delta_affection == pytest.approx(1.5 / 1.25)


def test_signal_score_override_drives_the_audited_delta() -> None:
    configured = SocialConfig.model_validate({"signal_scores": {"promise_broken": {"trust": -25}}})
    initial = initial_relationship_for_tier(PERSON, "close_friend")
    result = apply_relationship_signal(initial, SignalKind.PROMISE_BROKEN, START, configured)
    assert result.change is not None
    assert result.change.delta_trust == -25
    assert result.change.delta_affection == -9


@pytest.mark.parametrize("anchor", [100.0, 45.0, 9.0])
def test_relative_trust_recovery_uses_actual_ceiling_and_positive_safe_days(anchor: float) -> None:
    initial = replace(
        initial_relationship_for_tier(PERSON, "close_friend"),
        trust=anchor * 0.7,
        trust_ceiling=anchor,
    )
    betrayed = apply_relationship_signal(initial, SignalKind.BETRAYAL, START, CONFIG)
    card = betrayed.card
    assert card.pre_betrayal_ceiling == anchor
    assert card.betrayal_at == START
    assert card.trust_ceiling == pytest.approx(anchor * 0.30)
    assert card.trust == card.trust_ceiling
    assert betrayed.change is not None
    assert betrayed.change.delta_trust_ceiling == pytest.approx(-0.70 * anchor)

    for positive, new_harm in ((True, True), (False, False)):
        skipped = recover_trust_ceiling(
            card,
            START + timedelta(days=1),
            CONFIG,
            had_positive_maintenance=positive,
            had_new_harm=new_harm,
        )
        assert skipped.card == card
        assert skipped.change is None

    for day in range(1, 31):
        settled = recover_trust_ceiling(
            card,
            START + timedelta(days=day),
            CONFIG,
            had_positive_maintenance=True,
            had_new_harm=False,
        )
        card = settled.card
        assert card.trust_ceiling <= 0.50 * anchor
        assert card.trust_ceiling == pytest.approx(anchor * (0.30 + day * 0.20 / 30 * 0.85))
        assert card.trust == betrayed.card.trust

    late = recover_trust_ceiling(
        card,
        START + timedelta(days=31),
        CONFIG,
        had_positive_maintenance=True,
        had_new_harm=False,
    )
    assert late.card.trust_ceiling - card.trust_ceiling == pytest.approx(anchor * 0.002)
    near_original = replace(late.card, trust_ceiling=anchor * 0.999)
    restored = recover_trust_ceiling(
        near_original,
        START + timedelta(days=400),
        CONFIG,
        had_positive_maintenance=True,
        had_new_harm=False,
    )
    assert restored.card.trust_ceiling == anchor

    betrayed_again = apply_relationship_signal(
        late.card, SignalKind.BETRAYAL, START + timedelta(days=32), CONFIG
    ).card
    assert betrayed_again.pre_betrayal_ceiling == late.card.trust_ceiling
    assert betrayed_again.trust_ceiling == pytest.approx(0.3 * late.card.trust_ceiling)
    assert betrayed_again.betrayal_at == START + timedelta(days=32)


def test_neglect_tracks_contact_habits_and_charges_each_interval_once() -> None:
    acquaintance = replace(
        initial_relationship_for_tier(PERSON, "acquaintance", baseline_contact_hours=24),
        last_inbound_at=START,
    )
    close_friend = replace(
        initial_relationship_for_tier(NPC, "close_friend", baseline_contact_hours=24),
        last_inbound_at=START,
    )

    first = close_friend
    second = acquaintance
    for day in range(7):
        start = START + timedelta(days=day)
        end = start + timedelta(days=1)
        first = settle_neglect_interval(first, start, end, CONFIG).card
        second = settle_neglect_interval(second, start, end, CONFIG).card
        replay = settle_neglect_interval(first, start, end, CONFIG)
        assert replay.card == first and replay.change is None

    acquaintance_loss = acquaintance.affection - second.affection
    assert acquaintance_loss > 0
    assert close_friend.affection - first.affection >= 2 * acquaintance_loss
    assert first.stage == RelationshipStage.COLD

    monthly = replace(close_friend, baseline_contact_hours=720)
    brief_silence = settle_neglect_interval(monthly, START, START + timedelta(days=3), CONFIG)
    assert brief_silence.billable_hours == 0
    assert brief_silence.card.affection == monthly.affection
    assert brief_silence.card.unexcused_silent_hours == 72


def test_busy_excuse_stays_exempt_and_inbound_uses_only_unexcused_interval() -> None:
    initial = replace(
        initial_relationship_for_tier(PERSON, "close_friend", baseline_contact_hours=48),
        last_inbound_at=START,
        last_neglect_checked_at=START,
        consecutive_unanswered=1,
    )
    exam_ends = START + timedelta(days=14)
    notice = apply_relationship_signal(
        initial, SignalKind.BUSY_NOTICE, START, CONFIG, busy_until=exam_ends, reason="考试"
    )
    assert notice.card.affection == initial.affection
    excused = settle_neglect_interval(notice.card, START, exam_ends, CONFIG)
    assert excused.card.unexcused_silent_hours == 0
    next_day = exam_ends + timedelta(days=1)
    ended = settle_neglect_interval(excused.card, exam_ends, next_day, CONFIG)
    assert ended.card.affection == initial.affection
    assert ended.card.unexcused_silent_hours == 24
    inbound = settle_inbound(ended.card, next_day, CONFIG)
    assert inbound.card.baseline_contact_hours == pytest.approx(42)
    assert inbound.card.unexcused_silent_hours == 0
    assert inbound.card.consecutive_unanswered == 0
    assert inbound.card.last_inbound_at == next_day

    urgent = replace(initial, baseline_contact_hours=24)
    inbound_after_silence = settle_inbound(urgent, START + timedelta(hours=60), CONFIG)
    assert inbound_after_silence.billable_hours == 12
    assert inbound_after_silence.card.affection < urgent.affection
    assert inbound_after_silence.card.unexcused_silent_hours == 0


def test_neglect_catchup_matches_daily_midnight_settlement_until_inbound() -> None:
    initial = replace(
        initial_relationship_for_tier(PERSON, "close_friend", baseline_contact_hours=24),
        last_inbound_at=START,
    )
    end = START + timedelta(days=14)
    day = START.replace(hour=0) + timedelta(days=1)
    card = initial
    while day < end:
        card = settle_neglect_interval(
            card, card.last_neglect_checked_at or START, day, CONFIG
        ).card
        day += timedelta(days=1)
    daily = settle_inbound(card, end, CONFIG)
    catchup = settle_inbound(initial, end, CONFIG)
    assert daily.card.stage == catchup.card.stage == RelationshipStage.COLD
    assert daily.card.affection == pytest.approx(catchup.card.affection)
    assert daily.card.baseline_contact_hours == pytest.approx(catchup.card.baseline_contact_hours)
    assert [
        change.stage_after
        for change in catchup.changes
        if change.stage_before != change.stage_after
    ] == [
        RelationshipStage.FRIEND,
        RelationshipStage.COLD,
    ]


def test_overlapping_busy_notice_preserves_the_original_until_replace_or_clear() -> None:
    initial = replace(
        initial_relationship_for_tier(PERSON, "close_friend", baseline_contact_hours=24),
        last_inbound_at=START,
    )
    exam_end = START + timedelta(days=14)
    exam = apply_relationship_signal(
        initial, SignalKind.BUSY_NOTICE, START, CONFIG, busy_until=exam_end, reason="考试"
    ).card
    report_at, trip_end = START + timedelta(days=2), START + timedelta(days=4)
    settled = settle_neglect_interval(exam, START, report_at, CONFIG).card
    merged = apply_relationship_signal(
        settled, SignalKind.BUSY_NOTICE, report_at, CONFIG, busy_until=trip_end, reason="出差"
    ).card
    assert merged.busy_excuse_started_at == START
    assert merged.busy_excuse_until == exam_end
    day_15 = settle_neglect_interval(merged, report_at, exam_end + timedelta(days=1), CONFIG)
    assert day_15.added_unexcused_hours == 24
    assert day_15.billable_hours == 0

    replaced = apply_relationship_signal(
        merged, SignalKind.BUSY_NOTICE, report_at, CONFIG, busy_until=trip_end, busy_mode="replace"
    ).card
    assert replaced.busy_excuse_started_at == report_at
    assert replaced.busy_excuse_until == trip_end
    cleared = apply_relationship_signal(
        replaced, SignalKind.BUSY_NOTICE, report_at, CONFIG, busy_mode="clear"
    ).card
    assert cleared.busy_excuse_started_at is None and cleared.busy_excuse_until is None


def test_same_round_messages_keep_monthly_contact_baseline() -> None:
    initial = replace(
        initial_relationship_for_tier(PERSON, "close_friend", baseline_contact_hours=720),
        last_inbound_at=START,
    )
    return_at = START + timedelta(hours=720)
    card = settle_inbound(initial, return_at, CONFIG).card
    for minute in range(1, 13):
        same_round = settle_inbound(card, return_at + timedelta(minutes=minute), CONFIG)
        card = same_round.card
        assert same_round.added_unexcused_hours == pytest.approx(1 / 60)
        assert card.unexcused_silent_hours == 0
        assert card.baseline_contact_hours == pytest.approx(720)
    assert card.last_baseline_contact_at == return_at
    last_inbound = return_at + timedelta(minutes=12)
    assert card.last_inbound_at == last_inbound
    next_check = settle_neglect_interval(
        card, last_inbound, last_inbound + timedelta(days=3), CONFIG
    )
    assert next_check.billable_hours == 0


def test_stage_hysteresis_and_reconciliation_requires_more_than_an_apology() -> None:
    initial = replace(
        initial_relationship_for_tier(PERSON, "acquaintance"),
        familiarity=40,
        affection=28,
        trust=34,
    )
    friend = apply_relationship_signal(initial, SignalKind.COMPANIONSHIP, START, CONFIG).card
    assert friend.stage == RelationshipStage.FRIEND
    slight_dip = apply_relationship_signal(friend, SignalKind.MINOR_OFFENSE, START, CONFIG).card
    assert slight_dip.stage == RelationshipStage.FRIEND
    larger_dip = apply_relationship_signal(slight_dip, SignalKind.MINOR_OFFENSE, START, CONFIG).card
    assert larger_dip.stage == RelationshipStage.ACQUAINTANCE
    renewed = apply_relationship_signal(larger_dip, SignalKind.COMPANIONSHIP, START, CONFIG).card
    assert renewed.stage == RelationshipStage.ACQUAINTANCE

    cold = replace(
        initial_relationship_for_tier(PERSON, "close_friend"),
        stage=RelationshipStage.COLD,
        affection=12,
        dissatisfaction_warned_at=START,
    )
    apology = apply_relationship_signal(cold, SignalKind.APOLOGY, START, CONFIG)
    assert apology.card.stage == RelationshipStage.COLD
    assert apology.change is not None
    assert apology.change.delta_affection <= CONFIG.apology.max_affection
    assert apology.change.delta_trust <= CONFIG.apology.max_trust
    history = (apology.change,)
    good_day = apply_relationship_signal(
        apology.card,
        SignalKind.EMPATHY_SUPPORT,
        START + timedelta(hours=8),
        CONFIG,
        history=history,
    )
    assert good_day.card.stage == RelationshipStage.COLD
    assert good_day.change is not None
    reconciling = apply_relationship_signal(
        good_day.card,
        SignalKind.EMPATHY_SUPPORT,
        START + timedelta(days=1),
        CONFIG,
        history=(*history, good_day.change),
    )
    assert reconciling.card.stage == RelationshipStage.ACQUAINTANCE
    assert reconciling.card.dissatisfaction_warned_at == START
    reconciled = apply_relationship_signal(
        reconciling.card, SignalKind.COMPANIONSHIP, START + timedelta(days=2), CONFIG
    )
    assert reconciled.card.stage == RelationshipStage.FRIEND
    assert reconciled.card.dissatisfaction_warned_at is None


def test_cold_reconciliation_requires_independent_positive_sessions_after_apology() -> None:
    dating = replace(
        initial_relationship_for_tier(PERSON, "close_friend"), stage=RelationshipStage.DATING
    )
    breakup = apply_relationship_signal(dating, SignalKind.BREAKUP, START, CONFIG)
    apology = apply_relationship_signal(
        breakup.card, SignalKind.APOLOGY, START + timedelta(minutes=1), CONFIG
    )
    assert breakup.change is not None and apology.change is not None
    history = [breakup.change, apology.change]
    at = (START + timedelta(days=1)).replace(hour=23, minute=59)
    first = apply_relationship_signal(
        apology.card, SignalKind.COMPANIONSHIP, at, CONFIG, history=history
    )
    assert first.card.stage == RelationshipStage.COLD
    assert first.change is not None
    history.append(first.change)

    same_session = apply_relationship_signal(
        first.card, SignalKind.COMPANIONSHIP, at + timedelta(minutes=1), CONFIG, history=history
    )
    assert same_session.card.stage == RelationshipStage.COLD
    assert same_session.change is not None
    history.append(same_session.change)

    next_session = apply_relationship_signal(
        same_session.card,
        SignalKind.COMPANIONSHIP,
        at + timedelta(hours=6),
        CONFIG,
        history=history,
    )
    assert next_session.card.stage == RelationshipStage.ACQUAINTANCE


def test_romantic_intent_requires_sustained_affection_and_releases_npc_slot() -> None:
    initial = initial_relationship_for_npc(NPC, "qiqi")
    first_signal = apply_relationship_signal(
        initial, SignalKind.ROMANTIC_ADVANCE, START, CONFIG, romantic_intent="accept_ambiguous"
    )
    initial = first_signal.card
    assert initial.stage == RelationshipStage.CLOSE_FRIEND
    assert initial.high_affection_since == START

    dip_at = START + timedelta(days=6)
    dip = apply_relationship_signal(initial, SignalKind.PERFUNCTORY, dip_at, CONFIG)
    assert dip.card.high_affection_since is None
    early = apply_relationship_signal(
        dip.card, SignalKind.MUTUAL_SPARK, dip_at, CONFIG, romantic_intent="accept_ambiguous"
    )
    assert early.card.high_affection_since == dip_at
    assert early.card.stage == RelationshipStage.CLOSE_FRIEND

    at = dip_at + timedelta(days=7)
    occupied = apply_relationship_signal(
        early.card,
        SignalKind.MUTUAL_SPARK,
        at,
        CONFIG,
        romantic_intent="accept_ambiguous",
        romantic_slot_person_id=PERSON,
    )
    assert occupied.card.stage == RelationshipStage.CLOSE_FRIEND
    assert occupied.change is not None and occupied.change.reason == "romantic_slot_occupied"

    ambiguous = apply_relationship_signal(
        early.card, SignalKind.MUTUAL_SPARK, at, CONFIG, romantic_intent="accept_ambiguous"
    )
    assert ambiguous.card.stage == RelationshipStage.ROMANTIC_AMBIGUOUS
    dating = apply_relationship_signal(
        ambiguous.card,
        SignalKind.MUTUAL_SPARK,
        at,
        CONFIG,
        romantic_intent="accept_dating",
        romantic_slot_person_id=NPC,
    )
    assert dating.card.stage == RelationshipStage.DATING
    breakup = apply_relationship_signal(dating.card, SignalKind.BREAKUP, at, CONFIG)
    assert breakup.card.stage == RelationshipStage.COLD
    assert breakup.change is not None and breakup.change.romantic_slot_released
    assert breakup.card.high_affection_since is None

    harmed = apply_relationship_signal(
        replace(ambiguous.card, affection=10), SignalKind.SEVERE_ABUSE, at, CONFIG
    )
    assert harmed.card.stage == RelationshipStage.COLD
    assert harmed.change is not None and harmed.change.romantic_slot_released

    family = initial_relationship_for_npc(NPC, "dad")
    declined = apply_relationship_signal(
        family, SignalKind.MUTUAL_SPARK, at, CONFIG, romantic_intent="accept_ambiguous"
    )
    assert declined.card.stage == RelationshipStage.CLOSE_FRIEND
    assert declined.card.high_affection_since is None


@pytest.mark.parametrize("tier", ["stranger", "acquaintance"])
def test_unclose_severe_abuse_bypasses_warning_and_sets_unfriend_delay(tier: str) -> None:
    if tier == "stranger":
        card = initial_relationship_for_tier(PERSON)
    else:
        card = initial_relationship_for_tier(PERSON, "acquaintance")
    blocked = apply_relationship_signal(card, SignalKind.SEVERE_ABUSE, START, CONFIG)
    assert blocked.card.stage == RelationshipStage.BLOCKED
    assert blocked.card.blocked_at == START
    assert blocked.card.pending_unfriend_at == START + timedelta(hours=24)


def test_regular_block_needs_delivered_warning_and_new_harm() -> None:
    card = replace(
        initial_relationship_for_tier(PERSON, "friend"),
        stage=RelationshipStage.DISGUSTED,
        affection=-64,
    )
    harm = apply_relationship_signal(card, SignalKind.MINOR_OFFENSE, START, CONFIG)
    assert harm.card.stage == RelationshipStage.DISGUSTED
    assert harm.card.pending_unfriend_at is None

    warned = replace(harm.card, dissatisfaction_warned_at=START)
    later = START + timedelta(minutes=1)
    crossed_threshold = apply_relationship_signal(warned, SignalKind.PERFUNCTORY, later, CONFIG)
    assert crossed_threshold.card.stage == RelationshipStage.BLOCKED

    comfort = apply_relationship_signal(warned, SignalKind.APOLOGY, later, CONFIG)
    assert comfort.card.stage == RelationshipStage.DISGUSTED
    simultaneous = apply_relationship_signal(
        warned, SignalKind.BOUNDARY_PUSH, later, CONFIG, event_time=START
    )
    assert simultaneous.card.stage == RelationshipStage.DISGUSTED
    assert simultaneous.change is not None
    assert simultaneous.change.applied_world_time == later

    repeated = apply_relationship_signal(warned, SignalKind.BOUNDARY_PUSH, later, CONFIG)
    assert repeated.card.stage == RelationshipStage.BLOCKED

    at_floor = replace(warned, stage=RelationshipStage.COLD, affection=-100)
    further_harm = apply_relationship_signal(at_floor, SignalKind.MINOR_OFFENSE, later, CONFIG)
    assert further_harm.card.stage == RelationshipStage.BLOCKED


def test_affection_decay_has_a_distinct_audit_record() -> None:
    initial = replace(initial_relationship_for_tier(PERSON, "close_friend"), affection=90)
    after = decay_affection(initial, START, CONFIG)
    assert after.change is not None
    assert after.change.kind == SignalKind.AFFECTION_DECAY
    assert after.change.delta_affection == pytest.approx(-0.90)
    explanation = explain_relationship([after.change])
    assert len(explanation) == 1
    assert "affection_decay" in explanation[0]
    assert "好感 -0.90" in explanation[0]
