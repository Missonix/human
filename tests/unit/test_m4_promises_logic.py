from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from uuid import UUID

import pytest

from human.memory.models import AudiencePolicy, SourceScene, VisibilityScope
from human.memory.privacy import SELF_AUDIENCE, UNKNOWN_AUDIENCE, group_by_audience
from human.memory.promises_logic import (
    DigestMessage,
    ExclusiveEntities,
    PromiseAction,
    PromiseCandidate,
    PromiseEvent,
    PromiseEvidenceKey,
    PromiseKind,
    PromiseReceipt,
    PromiseState,
    check_promise_gate,
    decide_promise_registration,
    digest_due,
    event_fingerprint,
    freeze_digest_batch,
    receipt_matches_current_run,
    transition_promise,
)

pytestmark = pytest.mark.unit
DUE = datetime(2026, 12, 3, 12, tzinfo=UTC)


@pytest.mark.parametrize("active", ["pending", "asking", "awaiting"])
@pytest.mark.parametrize("action", ["reschedule", "cancel", "satisfy"])
def test_active_promise_changes_cover_every_inflight_phase(
    active: str, action: PromiseAction
) -> None:
    state = PromiseState(UUID(int=1), DUE)
    old = PromiseReceipt(state.promise_id, state.run_seq)
    if active != "pending":
        asked = transition_promise(state, "claim")
        assert asked is not None and asked.state.status == "asking"
        state = asked.state
    if active == "awaiting":
        unresolved = transition_promise(state, "uncertain", receipt=old)
        assert unresolved is not None and unresolved.state.status == "awaiting"
        state = unresolved.state

    due = DUE + timedelta(days=1)
    changed = transition_promise(state, action, due_world_time=due)
    assert changed is not None
    assert changed.cancel_unstarted_outbox == (active == "asking")
    assert changed.reconcile_old_run_seq == (old.asking_run_seq if active == "awaiting" else None)
    assert changed.state.chances_used == state.chances_used
    if action == "reschedule":
        assert changed.state.due_world_time == due
        assert changed.state.run_seq == state.run_seq + 1
        assert changed.state.status == "pending"
        assert changed.alarm == "schedule"
        reasked = transition_promise(changed.state, "claim")
        assert reasked is not None
        assert transition_promise(reasked.state, "confirmed", receipt=old) is None
        assert (
            transition_promise(
                reasked.state, "retry", expected_run_seq=reasked.state.run_seq, receipt=old
            )
            is None
        )
    else:
        assert changed.state.status == {"cancel": "cancelled", "satisfy": "satisfied"}[action]
        assert changed.alarm == "remove"
        assert transition_promise(changed.state, "confirmed", receipt=old) is None


def test_promise_requires_its_own_receipt_and_retries_can_exhaust() -> None:
    pending = PromiseState(UUID(int=1), DUE, chances_used=2)
    claimed = transition_promise(pending, "claim")
    assert claimed is not None
    asking = claimed.state
    receipt = PromiseReceipt(asking.promise_id, asking.run_seq)
    assert receipt_matches_current_run(asking, receipt)
    wrong_receipt = replace(receipt, promise_id=UUID(int=21))
    assert transition_promise(asking, "confirmed", receipt=wrong_receipt) is None
    assert transition_promise(asking, "retry", expected_run_seq=asking.run_seq) is None
    assert transition_promise(asking, "confirmed") is None
    outcome = transition_promise(asking, "confirmed", receipt=receipt)
    assert outcome is not None and outcome.state.status == "fulfilled"
    assert transition_promise(outcome.state, "confirmed", receipt=receipt) is None
    exhausted = transition_promise(
        asking, "retry", expected_run_seq=asking.run_seq, receipt=receipt
    )
    assert exhausted is not None and exhausted.state.status == "exhausted"
    assert exhausted.state.chances_used == 3


def test_retry_requires_failure_round_and_replays_do_not_consume_chances() -> None:
    pending = PromiseState(UUID(int=1), DUE)
    with pytest.raises(ValueError, match="expected_run_seq"):
        transition_promise(pending, "retry")
    seq = pending.run_seq
    requeued = transition_promise(pending, "retry", expected_run_seq=seq)
    assert requeued is not None and requeued.alarm == "schedule"
    assert requeued.state.chances_used == 1 and requeued.state.run_seq == seq + 1
    for _ in range(3):
        replay = transition_promise(requeued.state, "retry", expected_run_seq=seq)
        assert replay is not None and replay.state is requeued.state and replay.alarm == "unchanged"

    resumed = replace(requeued.state)
    next_failure = transition_promise(resumed, "retry", expected_run_seq=resumed.run_seq)
    assert next_failure is not None and next_failure.state.chances_used == 2
    assert next_failure.state.status == "pending"


def test_care_gate_expiry_satisfaction_skip_and_recovery_order() -> None:
    care = PromiseState(UUID(int=1), DUE, "care")
    cutoff = DUE + timedelta(hours=48)
    assert check_promise_gate(care, now=cutoff, relationship_tier="friend").may_ask
    expired = check_promise_gate(care, now=cutoff + timedelta(microseconds=1))
    assert expired.transition is not None and expired.transition.state.status == "forgotten"
    stranger = check_promise_gate(care, now=DUE)
    assert stranger.transition is not None and stranger.transition.state.status == "skipped"
    skipped = check_promise_gate(care, now=DUE, relationship_tier="friend", asked=False)
    assert skipped.transition is not None and skipped.transition.state.status == "skipped"
    assert skipped.transition.state.chances_used == 0 and skipped.transition.alarm == "remove"
    already = check_promise_gate(
        care, now=DUE, relationship_tier="friend", asked=False, already_satisfied=True
    )
    assert already.transition is not None and already.transition.state.status == "satisfied"
    receipt = PromiseReceipt(care.promise_id, care.run_seq)
    in_flight = replace(care, status="awaiting", asking_run_seq=receipt.asking_run_seq)
    assert check_promise_gate(in_flight, now=cutoff + timedelta(hours=1)).transition is None
    settled = transition_promise(in_flight, "confirmed", receipt=receipt)
    assert settled is not None and settled.state.status == "fulfilled"


def test_promise_dedup_separates_single_source_events_and_mutually_exclusive_entities() -> None:
    room, person, source_id = UUID(int=1), UUID(int=2), UUID(int=3)
    day = date(2026, 12, 3)
    first = PromiseEvent(
        room, person, frozenset(("面试",)), day, ExclusiveEntities(companies=frozenset(("Ａ公司",)))
    )
    second = PromiseEvent(room, person, frozenset(("复诊",)), day + timedelta(days=1))
    other_company = replace(first, entities=ExclusiveEntities(companies=frozenset(("B公司",))))
    other_room = replace(first, conversation_id=UUID(int=33))
    evidence = PromiseEvidenceKey("message", source_id, event_fingerprint(first))
    state = PromiseState(UUID(int=10), DUE, "care")
    ledger = {evidence: state.promise_id}
    assert event_fingerprint(first) != event_fingerprint(second)
    assert event_fingerprint(first) != event_fingerprint(other_company)
    assert event_fingerprint(first) == event_fingerprint(
        replace(first, entities=ExclusiveEntities(companies=frozenset(("a公司",))))
    )

    def register(
        event: PromiseEvent,
        kind: PromiseKind,
        *candidates: PromiseCandidate,
        message: UUID = source_id,
    ) -> str:
        return decide_promise_registration(
            event,
            kind,
            PromiseEvidenceKey("message", message, event_fingerprint(event)),
            registered_evidence=ledger,
            nearby_candidates=candidates,
        ).action

    existing = PromiseCandidate(state, first)
    assert register(first, "care", existing) == "replay"
    assert register(second, "care", existing) == "create"
    assert register(other_company, "care", existing) == "create"
    assert register(other_room, "care", existing, message=UUID(int=6)) == "create"
    assert register(first, "promise", existing, message=UUID(int=6)) == "upgrade"
    terminal = PromiseCandidate(replace(state, status="cancelled"), first)
    assert register(first, "care", terminal, message=UUID(int=6)) == "terminal"
    assert register(first, "care", existing, terminal, message=UUID(int=6)) == "ambiguous"


def test_digest_freezes_half_open_window_and_cuts_on_membership_change() -> None:
    room = UUID(int=1)
    original_audience = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.GROUP, (UUID(int=5),))
    changed_audience = AudiencePolicy(
        VisibilityScope.AUDIENCE, SourceScene.GROUP, (UUID(int=5), UUID(int=6))
    )
    messages = [
        DigestMessage(room, seq, original_audience if seq <= 62 else changed_audience)
        for seq in range(2, 70, 2)
    ]
    messages.append(DigestMessage(UUID(int=2), 1, SELF_AUDIENCE))
    first = freeze_digest_batch(room, 0, reversed(messages))
    assert first is not None and first.message_seqs == tuple(range(2, 62, 2))
    assert not first.contains(first.expected_prev_seq) and first.contains(first.to_ingest_seq)
    assert first.dedupe_key == f"digest:{room}:0:60"
    assert first.can_apply(0) and not first.can_apply(60)

    second = freeze_digest_batch(room, first.to_ingest_seq, messages)
    assert second is not None and second.message_seqs == (62,)
    assert second.audience == original_audience and not second.contains(60)
    third = freeze_digest_batch(room, second.to_ingest_seq, messages)
    assert third is not None and third.message_seqs == (64, 66, 68)
    assert third.audience == changed_audience and not third.contains(62)
    assert freeze_digest_batch(room, 68, messages) is None
    messages.append(DigestMessage(room, 70, UNKNOWN_AUDIENCE))
    unknown = freeze_digest_batch(room, 68, messages)
    assert third.can_supply and unknown is not None and not unknown.can_supply
    assert unknown.can_apply(68) and unknown.to_ingest_seq == 70


def test_mislabeled_private_batch_advances_cursor_without_supplying_text() -> None:
    room = UUID(int=1)
    mislabeled = AudiencePolicy(VisibilityScope.PUBLIC, SourceScene.PRIVATE)
    messages = [
        DigestMessage(room, 4, mislabeled),
        DigestMessage(room, 5, SELF_AUDIENCE),
    ]
    blocked = freeze_digest_batch(room, 3, messages)
    assert blocked is not None and blocked.can_apply(3) and blocked.to_ingest_seq == 4
    assert not blocked.can_supply
    public_batch = freeze_digest_batch(room, blocked.to_ingest_seq, messages)
    assert public_batch is not None and public_batch.can_supply
    assert public_batch.can_apply(4) and public_batch.to_ingest_seq == 5
    assert group_by_audience(messages, lambda message: message.audience) == {
        SELF_AUDIENCE: (messages[1],)
    }


def test_digest_deadlines_choose_count_idle_or_cap() -> None:
    before = DUE
    incoming = before + timedelta(minutes=25)
    assert digest_due(
        now=incoming,
        pending_count=1,
        first_pending_world_time=incoming,
        last_pending_world_time=incoming,
        last_digest_world_time=before,
    ) == before + timedelta(minutes=30)
    assert (
        digest_due(
            now=incoming,
            pending_count=30,
            first_pending_world_time=incoming,
            last_pending_world_time=incoming,
            last_digest_world_time=before,
        )
        == incoming
    )
    assert digest_due(
        now=incoming,
        pending_count=1,
        first_pending_world_time=incoming,
        last_pending_world_time=incoming,
        last_digest_world_time=None,
    ) == incoming + timedelta(minutes=10)
    much_later = before + timedelta(hours=2)
    assert digest_due(
        now=much_later,
        pending_count=1,
        first_pending_world_time=much_later,
        last_pending_world_time=much_later,
        last_digest_world_time=before,
    ) == much_later + timedelta(minutes=10)
    assert (
        digest_due(
            now=much_later,
            pending_count=1,
            first_pending_world_time=incoming,
            last_pending_world_time=incoming,
            last_digest_world_time=before,
        )
        == much_later
    )
