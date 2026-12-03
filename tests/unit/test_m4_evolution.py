from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import NAMESPACE_URL, UUID, uuid5

import pytest

from human.core.clock import TZ
from human.core.events import EventType
from human.memory.evolution import (
    InboundObservation,
    PersonCandidate,
    accepted_term_exposures,
    apply_term_delivery,
    bind_outbox_term_uses,
    candidate_person_bucket,
    evolve_terms,
    promote_people,
    resolve_inbound_sessions,
    scoped_person_profile,
    select_prompt_terms,
)
from human.memory.models import (
    AudiencePolicy,
    BitemporalFact,
    LearnedTerm,
    PersonMention,
    ScopedPersonProfile,
    SourceScene,
    TermExposure,
    VisibilityScope,
)
from human.memory.privacy import PUBLIC_AUDIENCE

pytestmark = pytest.mark.unit

START = datetime(2026, 12, 3, 10, tzinfo=TZ)
NOW = START + timedelta(hours=4)
A = UUID(int=1)
B = UUID(int=2)
A_DM = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (A,))
B_DM = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (B,))
A_GROUP = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.GROUP, (A,))


def _term(key=10, audience=A_DM, *, status="heard", word="星影茶仓"):
    return LearnedTerm(UUID(int=key), word, word, audience, status=status)


def _exposure(term, item, session, *, at=START, origin="room", excerpt=None, **fields):
    message_id = UUID(int=item) if isinstance(item, int) else item
    exposure = TermExposure(
        term.term_id,
        term.audience,
        "inbound_message",
        origin,
        str(message_id),
        session,
        f"聊到{term.term}了" if excerpt is None else excerpt,
        at,
    )
    return replace(exposure, **fields)


def _observation(message_id, audience, at, *, room=None):
    return InboundObservation(
        room or uuid5(NAMESPACE_URL, audience.scope_key), message_id, at, audience
    )


def _evolve(terms, evidence, *, now=NOW, previous=(), fit=True, observations=None):
    if observations is None:
        trusted = {}
        for item in evidence:
            if item.source_kind == "inbound_message":
                message_id = UUID(item.source_item_id)
                trusted.setdefault(
                    message_id, _observation(message_id, item.audience, item.observed_world_time)
                )
        observations = trusted.values()
    return evolve_terms(
        terms,
        evidence,
        role_fit_term_ids={term.term_id for term in terms} if fit else set(),
        recent_adoptions=previous,
        now=now,
        inbound_observations=observations,
    )


def _events(changes, event):
    return tuple(change for change in changes if change.event == event)


def test_thirty_one_inbound_messages_across_digest_batches_are_one_session():
    term = _term()
    conversation = UUID(int=15)
    observations = [
        _observation(
            UUID(int=100 + minute), A_DM, START + timedelta(minutes=minute), room=conversation
        )
        for minute in range(31)
    ]
    sessions = resolve_inbound_sessions(reversed(observations), as_of=NOW)
    assert len({membership.session_key for membership in sessions.values()}) == 1
    exposures = [
        _exposure(term, item.source_message_id, "old", at=item.observed_world_time)
        for item in observations
    ]
    (heard,) = _evolve([term], exposures, observations=observations)
    assert heard.term.status == "heard"
    assert heard.event is None

    at = observations[-1].observed_world_time + timedelta(minutes=30)
    new_message = UUID(int=131)
    (adopted,) = _evolve(
        [heard.term],
        [*exposures, _exposure(term, new_message, "old", at=at)],
        observations=[*observations, _observation(new_message, A_DM, at, room=conversation)],
    )
    assert adopted.term.status == "adopted"
    assert adopted.event == EventType.TERM_ADOPTED


def test_session_boundaries_use_the_world_calendar_and_conversation_identity():
    conversation = UUID(int=15)
    # These timestamps are on the same UTC date and different world dates.
    before = datetime(2026, 12, 3, 15, 59, tzinfo=UTC)
    midnight = before + timedelta(minutes=1)
    first = _observation(UUID(int=201), A_DM, before, room=conversation)
    second = _observation(UUID(int=202), A_DM, midnight, room=conversation)
    other = _observation(UUID(int=203), A_DM, before, room=UUID(int=16))
    sessions = resolve_inbound_sessions([second, other, first, first], as_of=midnight)
    assert len({membership.session_key for membership in sessions.values()}) == 3
    assert resolve_inbound_sessions([second, first], as_of=before).keys() == {
        first.source_message_id
    }
    with pytest.raises(ValueError, match="同一入站消息"):
        resolve_inbound_sessions(
            [first, replace(second, source_message_id=first.source_message_id)], as_of=midnight
        )


def test_delayed_inbound_uses_historical_session_without_unlocking_term_adoption():
    term = _term()
    conversation = UUID(int=15)
    nine = START - timedelta(hours=1)
    first_message, second_message, unrelated, delayed = (
        UUID(int=number) for number in range(201, 205)
    )
    delayed_at = nine + timedelta(minutes=4)
    observations = [
        _observation(first_message, A_DM, nine, room=conversation),
        _observation(second_message, A_DM, nine + timedelta(minutes=3), room=conversation),
        _observation(unrelated, A_DM, START, room=conversation),
        _observation(delayed, A_DM, delayed_at, room=conversation),
    ]
    sessions = resolve_inbound_sessions(observations, as_of=NOW)
    older = sessions[first_message].session_key
    later = sessions[unrelated].session_key
    assert older != later and sessions[delayed].session_key == older
    exposures = [
        _exposure(term, first_message, older, at=nine),
        _exposure(term, second_message, older, at=nine + timedelta(minutes=3)),
        _exposure(term, delayed, later, at=delayed_at),
    ]
    (change,) = _evolve([term], exposures, observations=observations)
    assert change.term.status == "heard"
    assert change.event is None


def test_private_adoption_uses_unique_inbound_items_in_the_exact_bucket():
    term = _term()
    other = _term(11, B_DM)
    first = _exposure(term, 1, "one")
    second = _exposure(term, 2, "two", at=START + timedelta(hours=1))
    invalid = [
        replace(first, session_key="forged", source_origin_key="alias"),
        _exposure(term, 3, "two", source_kind="outbound_message"),
        _exposure(term, 4, "two", audience=B_DM),
        _exposure(term, 5, "two", audience=A_GROUP),
        _exposure(term, 6, "two", excerpt="原文没有提到这个词"),
        _exposure(other, 7, "two"),
    ]
    assert accepted_term_exposures(term, [first, second, *invalid], as_of=NOW) == (first, second)
    assert not _events(_evolve([term, other], [first, second, *invalid]), EventType.TERM_ADOPTED)
    true_third = _exposure(term, 8, "two", at=START + timedelta(hours=1))
    changes = _evolve([term, other], [first, second, true_third, *invalid])
    assert [change.term.term_id for change in _events(changes, EventType.TERM_ADOPTED)] == [
        term.term_id
    ]
    assert not _events(
        _evolve([term], [first, second, true_third], fit=False), EventType.TERM_ADOPTED
    )
    with pytest.raises(ValueError, match="入站历史缺少消息"):
        _evolve([term], [first, second, true_third], observations=())
    mismatched = (
        _observation(UUID(first.source_item_id), A_DM, first.observed_world_time),
        _observation(UUID(second.source_item_id), A_DM, second.observed_world_time),
        _observation(UUID(true_third.source_item_id), B_DM, true_third.observed_world_time),
    )
    with pytest.raises(ValueError, match="受众不一致"):
        _evolve([term], [first, second, true_third], observations=mismatched)


def test_public_adoption_needs_independent_explicit_sources_and_rebuilds_example():
    term = replace(_term(audience=PUBLIC_AUDIENCE), example_text="不该公开的私聊例句")
    feed_one = _exposure(
        term, 1, "", origin="feed-one", source_kind="public_source", is_public_source=True
    )
    feed_two = _exposure(
        term,
        1,
        "",
        at=START + timedelta(hours=1),
        origin="feed-two",
        excerpt="公开频道里的星影茶仓",
        source_kind="public_source",
        is_public_source=True,
    )
    insufficient = [
        feed_one,
        feed_one,
        replace(feed_one, source_item_id="2"),
        replace(feed_one, source_origin_key=" feed-one "),
        replace(feed_two, is_public_source=False),
        replace(feed_two, audience=A_GROUP),
        replace(feed_two, source_kind="inbound_message"),
    ]
    assert not _events(_evolve([term], insufficient), EventType.TERM_ADOPTED)
    (adopted,) = _events(_evolve([term], [*insufficient, feed_two]), EventType.TERM_ADOPTED)
    assert adopted.term.example_text == feed_two.excerpt_text
    assert adopted.term.audience == PUBLIC_AUDIENCE
    assert _events(
        _evolve([term], [feed_one, feed_two], observations=()), EventType.TERM_ADOPTED
    ) == (adopted,)


def test_weekly_term_cap_counts_each_adoption_and_frees_slots_at_seven_days():
    terms = [_term(index, word=f"星影茶仓{index}") for index in range(20, 24)]
    evidence = [
        _exposure(term, index, session, at=START + timedelta(hours=1 if session == "two" else 0))
        for term in terms
        for index, session in enumerate(("one", "one", "two"))
    ]
    result = _evolve(terms, evidence)
    assert len(_events(result, EventType.TERM_ADOPTED)) == 3
    (deferred,) = (change.term for change in result if change.term.status == "heard")
    first_adoptions = (NOW,) * 3
    assert (
        _evolve([deferred], evidence, previous=first_adoptions, now=NOW + timedelta(days=6)) == ()
    )
    assert (
        len(
            _events(
                _evolve(
                    [deferred], evidence, previous=first_adoptions, now=NOW + timedelta(days=7)
                ),
                EventType.TERM_ADOPTED,
            )
        )
        == 1
    )


def test_same_spelling_cooldown_uses_all_and_only_visible_buckets_and_receipts_are_exact():
    a_private = _term(10, A_DM, status="adopted")
    public = _term(11, PUBLIC_AUDIENCE, status="adopted")
    assert select_prompt_terms([a_private, public], "private", frozenset({A}), now=NOW) == (public,)
    assert select_prompt_terms([a_private], "group", frozenset({A}), now=NOW) == ()
    assert select_prompt_terms([a_private], "private", None, now=NOW) == ()
    assert bind_outbox_term_uses(UUID(int=15), "普通回复", [a_private]) == ()
    (use,) = bind_outbox_term_uses(UUID(int=15), "最近爱说星影茶仓", [a_private, a_private])
    assert use.term_id == a_private.term_id
    with pytest.raises(ValueError, match="原始词条桶"):
        apply_term_delivery(public, use, NOW)
    a_private, use = apply_term_delivery(a_private, use, NOW)
    assert a_private.use_count == 1
    assert apply_term_delivery(a_private, use, NOW + timedelta(hours=1)) == (a_private, use)

    (late_use,) = bind_outbox_term_uses(UUID(int=16), "星影茶仓", [a_private])
    a_private, _ = apply_term_delivery(a_private, late_use, NOW - timedelta(hours=1))
    assert a_private.use_count == 2
    assert a_private.last_used_world_time == NOW
    assert select_prompt_terms([a_private, public], "private", frozenset({A}), now=NOW) == ()
    assert select_prompt_terms([a_private, public], "private", frozenset({B}), now=NOW) == (public,)
    assert select_prompt_terms(
        [a_private, public], "private", frozenset({A}), now=NOW + timedelta(hours=24)
    ) == (public,)


def test_term_delivery_matches_the_spelling_and_only_binds_prompt_terms():
    selected = _term(status="adopted", word="ai")
    unselected = _term(11, status="adopted", word="星影茶仓")
    outbox_id = UUID(int=15)
    assert bind_outbox_term_uses(outbox_id, "main里还提到星影茶仓", [selected]) == ()
    (use,) = bind_outbox_term_uses(outbox_id, "今天聊ＡＩ，还提到星影茶仓", [selected])
    assert use.term_id == selected.term_id
    assert use.term_id != unselected.term_id


def test_fade_uses_last_activity_and_reactivates_only_with_strictly_new_exposures():
    term = replace(_term(status="adopted"), last_seen_world_time=START, last_used_world_time=NOW)
    seed = replace(term, term_id=UUID(int=13), origin="seed", audience=PUBLIC_AUDIENCE)
    cutoff = NOW + timedelta(days=30)
    assert _evolve([term, seed], [], now=cutoff) == ()
    faded_at = cutoff + timedelta(seconds=1)
    (change,) = _evolve([term, seed], [], now=faded_at)
    faded = change.term
    assert change.event == EventType.TERM_FADED
    assert faded.faded_at == faded_at
    assert faded.status == "faded"
    old = [
        _exposure(term, 1, "earlier", at=START),
        _exposure(term, 2, "exact", at=faded_at),
        _exposure(term, 3, "recent-one", at=faded_at + timedelta(hours=1)),
    ]
    after = faded_at + timedelta(hours=2)
    assert not _events(_evolve([faded], old, now=after), EventType.TERM_ADOPTED)
    new = _exposure(term, 4, "recent-two", at=after)
    (reactivated,) = _events(_evolve([faded], [*old, new], now=after), EventType.TERM_ADOPTED)
    assert reactivated.term.status == "adopted"
    assert reactivated.term.faded_at is None
    assert reactivated.term.adopted_at == after


def test_recent_term_exposure_requires_its_inbound_message_before_fading():
    term = replace(_term(status="adopted"), last_seen_world_time=NOW - timedelta(days=31))
    exposure = _exposure(term, 101, "old-key", at=NOW)
    args = {"role_fit_term_ids": {term.term_id}, "recent_adoptions": (), "now": NOW}

    with pytest.raises(TypeError, match="inbound_observations"):
        evolve_terms([term], [exposure], **args)
    unrelated = _observation(UUID(int=102), A_DM, NOW)
    for incomplete in ((), (unrelated,)):
        with pytest.raises(ValueError, match=exposure.source_item_id):
            evolve_terms([term], [exposure], inbound_observations=incomplete, **args)

    message = replace(unrelated, source_message_id=UUID(exposure.source_item_id))
    (change,) = evolve_terms([term], [exposure], inbound_observations=(message,), **args)
    assert change.event is None
    assert change.term == replace(term, last_seen_world_time=NOW)


def _person(key=80, audience=A_DM):
    return PersonCandidate(ScopedPersonProfile(UUID(int=key), audience, "老王"))


def _mentions(candidate):
    person = candidate.profile
    return [
        PersonMention(person.person_id, person.audience, UUID(int=101), "one", START),
        PersonMention(
            person.person_id, person.audience, UUID(int=102), "two", START + timedelta(hours=1)
        ),
    ]


def _promote(candidates, mentions=(), facts=(), *, recent=(), observations=None):
    if observations is None:
        trusted = {}
        for mention in mentions:
            if mention.is_inbound:
                trusted.setdefault(
                    mention.source_message_id,
                    _observation(
                        mention.source_message_id, mention.audience, mention.observed_world_time
                    ),
                )
        observations = trusted.values()
    return promote_people(
        candidates,
        mentions,
        facts,
        recent_promotions=recent,
        now=NOW,
        inbound_observations=observations,
    )


def test_fact_promotion_requires_inbound_mention_history_and_preserves_existing_profile():
    candidate = _person()
    (mention, _) = _mentions(candidate)
    profile = replace(
        candidate.profile,
        mention_count=1,
        mention_sessions=1,
        last_mentioned_world_time=mention.observed_world_time,
    )
    candidate = replace(candidate, profile=profile)
    fact = BitemporalFact(
        UUID(int=110),
        "老王",
        "工作",
        "医生",
        A_DM,
        START,
        START,
        subject_person_id=profile.person_id,
    )
    args = {"recent_promotions": (), "now": NOW}
    with pytest.raises(TypeError, match="inbound_observations"):
        promote_people([candidate], [mention], [fact], **args)
    unrelated = _observation(UUID(int=103), A_DM, START)
    for incomplete in ((), (unrelated,)):
        with pytest.raises(ValueError, match=str(mention.source_message_id)):
            promote_people([candidate], [mention], [fact], inbound_observations=incomplete, **args)

    message = replace(unrelated, source_message_id=mention.source_message_id)
    (promotion,) = promote_people(
        [candidate], [mention], [fact], inbound_observations=(message,), **args
    )
    assert promotion.event == EventType.PERSON_PROMOTED
    assert promotion.candidate == PersonCandidate(profile, "active")
    assert promote_people([candidate], [], [fact], inbound_observations=(), **args) == (promotion,)


def test_candidate_mentions_and_bitemporal_facts_must_be_in_the_same_bucket():
    private = _person()
    other = _person(81, B_DM)
    assert candidate_person_bucket("老王", A_DM) != candidate_person_bucket("老王", B_DM)
    first, second = _mentions(private)
    unusable = [
        first,
        replace(second, observed_world_time=START + timedelta(minutes=5)),
        replace(second, source_message_id=UUID(int=103), audience=B_DM),
        replace(second, source_message_id=first.source_message_id),
        replace(second, is_inbound=False),
    ]
    (private_change,) = _promote([private, other], unusable)
    assert private_change.candidate.profile.mention_sessions == 1
    assert private_change.candidate.status == "candidate"
    (private_change,) = _promote([private, other], [first, second])
    assert private_change.event == EventType.PERSON_PROMOTED
    assert private_change.candidate.profile.audience == A_DM
    with pytest.raises(ValueError, match="入站历史缺少消息"):
        _promote([private, other], [first, second], observations=())

    fact = BitemporalFact(
        UUID(int=110),
        "老王",
        "工作",
        "医生",
        A_DM,
        START,
        START,
        subject_person_id=private.profile.person_id,
    )
    assert (
        _promote(
            [private, other],
            facts=[
                replace(fact, audience=B_DM),
                replace(fact, audience=A_GROUP),
                replace(fact, recorded_world_time=NOW + timedelta(seconds=1)),
                replace(fact, valid_until=NOW),
                replace(fact, superseded_world_time=NOW),
            ],
        )
        == ()
    )
    (fact_promotion,) = _promote([private, other], facts=[fact])
    assert fact_promotion.event == EventType.PERSON_PROMOTED
    assert fact_promotion.candidate.profile.person_id == private.profile.person_id


@pytest.mark.parametrize("late_bridge", [False, True])
def test_unrelated_bridge_merges_old_term_and_person_rounds(late_bridge):
    term = _term()
    person = _person()
    nine = START - timedelta(hours=1)
    room = UUID(int=15)
    first, bridge, second, third = (
        _observation(UUID(int=100 + minute), A_DM, nine + timedelta(minutes=minute), room=room)
        for minute in (0, 20, 40, 41)
    )
    observed_without_bridge = (first, second, third)
    previously = resolve_inbound_sessions(observed_without_bridge, as_of=NOW)
    assert (
        previously[first.source_message_id].session_key
        != previously[second.source_message_id].session_key
    )

    exposures = [
        _exposure(
            term,
            item.source_message_id,
            previously[item.source_message_id].session_key,
            at=item.observed_world_time,
        )
        for item in observed_without_bridge
    ]
    mentions = [
        PersonMention(
            person.profile.person_id,
            A_DM,
            item.source_message_id,
            previously[item.source_message_id].session_key,
            item.observed_world_time,
        )
        for item in (first, second)
    ]
    assert _events(
        _evolve([term], exposures, observations=observed_without_bridge), EventType.TERM_ADOPTED
    )
    assert _events(
        _promote([person], mentions, observations=observed_without_bridge),
        EventType.PERSON_PROMOTED,
    )

    observations = (
        (*observed_without_bridge, bridge) if late_bridge else (first, bridge, second, third)
    )
    canonical = resolve_inbound_sessions(observations, as_of=NOW)
    assert {membership.session_key for membership in canonical.values()} == {
        previously[first.source_message_id].session_key
    }
    (term_change,) = _evolve([term], exposures, observations=observations)
    assert term_change.term.status == "heard" and term_change.event is None
    (person_change,) = _promote([person], mentions, observations=observations)
    assert person_change.candidate.status == "candidate" and person_change.event is None
    assert person_change.candidate.profile.mention_count == 2
    assert person_change.candidate.profile.mention_sessions == 1


def test_person_promotion_uses_rolling_ten_person_limit_and_profile_lookup_is_exact():
    candidates = [_person(key) for key in range(80, 91)]
    mentions = [mention for candidate in candidates for mention in _mentions(candidate)]
    assert len(_events(_promote(candidates, mentions), EventType.PERSON_PROMOTED)) == 10
    assert (
        len(
            _events(
                _promote(candidates, mentions, recent=[NOW - timedelta(days=3)] * 9),
                EventType.PERSON_PROMOTED,
            )
        )
        == 1
    )
    assert (
        len(
            _events(
                _promote(candidates, mentions, recent=[NOW - timedelta(days=7)] * 10),
                EventType.PERSON_PROMOTED,
            )
        )
        == 10
    )

    private = candidates[0].profile
    group = replace(private, audience=A_GROUP, display_name="群里的王同学")
    assert scoped_person_profile([private, group], private.person_id, A_DM) == private
    assert scoped_person_profile([private, group], private.person_id, A_GROUP) == group
    assert scoped_person_profile([private, group], private.person_id, B_DM) is None
