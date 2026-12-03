from dataclasses import replace
from datetime import UTC, datetime
from uuid import UUID

import pytest
from pydantic import ValidationError

from human.memory.models import (
    AudiencePolicy,
    ConsolidateOutput,
    DigestOutput,
    MemoryMediaAsset,
    MessageAttachment,
    MessageReference,
    SelfNarrative,
    SourceScene,
    VisibilityScope,
)
from human.memory.privacy import (
    PUBLIC_AUDIENCE,
    SELF_AUDIENCE,
    UNKNOWN_AUDIENCE,
    episode_from_scheduled_block,
    group_by_audience,
    impression_sources,
    intersect_audiences,
    is_visible_to,
    reference_audience,
    require_self_narrative,
    schedule_view,
    scheduled_block_from_plan,
    sticker_audience_for_reply,
    sticker_pool_eligible,
)

pytestmark = pytest.mark.unit

A, B, C, OUTER, PARENT, ATTACHMENT = (UUID(int=index) for index in range(1, 7))
PRIVATE = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (A,))
GROUP_AB = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.GROUP, (B, A, B))
GROUP_BC = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.GROUP, (B, C))
NOW = datetime(2026, 12, 3, tzinfo=UTC)


def test_private_and_group_with_same_members_are_distinct_and_unknown_cannot_grant():
    single_member_group = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.GROUP, (A,))
    assert PRIVATE.scope_key != single_member_group.scope_key
    assert GROUP_AB.audience_person_ids == (A, B)
    assert is_visible_to(PRIVATE, "private", frozenset({A}))
    assert not is_visible_to(PRIVATE, "group", frozenset({A}))
    assert is_visible_to(single_member_group, "group", frozenset({A}))
    assert not is_visible_to(GROUP_AB, "group", frozenset({A, B, C}))
    for missing in (frozenset(), None):
        assert not is_visible_to(PRIVATE, "private", missing)
        assert is_visible_to(PUBLIC_AUDIENCE, "group", missing)
    mislabeled = AudiencePolicy(VisibilityScope.PUBLIC, SourceScene.PRIVATE)
    unknown_scene = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.UNKNOWN, (A,))
    for record in (UNKNOWN_AUDIENCE, unknown_scene, mislabeled):
        assert not is_visible_to(record, "private", frozenset({A}))
    with pytest.raises(ValueError, match="非空"):
        AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.GROUP)


def test_strict_intersections_and_physical_generation_buckets():
    assert intersect_audiences([GROUP_AB, GROUP_BC]) == AudiencePolicy(
        VisibilityScope.AUDIENCE, SourceScene.GROUP, (B,)
    )
    assert intersect_audiences([PUBLIC_AUDIENCE, GROUP_AB, PRIVATE]) == PRIVATE
    assert intersect_audiences([PRIVATE, GROUP_BC]) is None
    assert intersect_audiences([SELF_AUDIENCE, UNKNOWN_AUDIENCE]) is None
    assert intersect_audiences([]) is None
    assert require_self_narrative([SELF_AUDIENCE, PUBLIC_AUDIENCE]) == SELF_AUDIENCE
    with pytest.raises(ValueError, match="self/public"):
        require_self_narrative([PUBLIC_AUDIENCE, PRIVATE])
    with pytest.raises(ValueError, match="self/public"):
        SelfNarrative("朋友的私事", PRIVATE)

    rows = [
        ("自己想的事", SELF_AUDIENCE),
        ("公开新闻", PUBLIC_AUDIENCE),
        ("A 的私事", PRIVATE),
        ("群聊里的事", GROUP_AB),
        ("A 的另一件私事", PRIVATE),
        ("来历不明", UNKNOWN_AUDIENCE),
    ]
    buckets = group_by_audience(rows, lambda row: row[1])
    assert buckets[PRIVATE] == (rows[2], rows[4])
    assert buckets[PUBLIC_AUDIENCE] == (rows[1],)
    assert buckets[GROUP_AB] == (rows[3],)
    assert UNKNOWN_AUDIENCE not in buckets
    assert impression_sources(rows, lambda row: row[1]) == (rows[1],)
    assert impression_sources(rows, lambda row: row[1], person_id=A) == (rows[1], rows[2], rows[4])
    assert impression_sources(rows, lambda row: row[1], person_id=B) == (rows[1],)


def test_attachments_on_quoted_messages_narrow_the_outer_audience_and_fail_closed():
    outer = MessageReference(OUTER, GROUP_AB, reply_to_message_id=PARENT)
    parent = MessageReference(PARENT, PUBLIC_AUDIENCE, attachment_ids=(ATTACHMENT,))
    attached_photo = MessageAttachment(ATTACHMENT, "A 的体检报告", PRIVATE)
    assert reference_audience(outer, {PARENT: parent}, {ATTACHMENT: attached_photo}) == PRIVATE
    assert reference_audience(outer, {PARENT: parent}, {}) is None
    assert reference_audience(outer, {}, {ATTACHMENT: attached_photo}) is None
    assert (
        reference_audience(
            outer,
            {PARENT: replace(parent, reply_to_message_id=OUTER), OUTER: outer},
            {ATTACHMENT: attached_photo},
        )
        is None
    )
    assert (
        reference_audience(
            outer,
            {PARENT: parent},
            {ATTACHMENT: replace(attached_photo, audience=UNKNOWN_AUDIENCE)},
        )
        is None
    )


def test_sticker_is_explicitly_marked_and_keeps_reply_source_policy():
    sticker = MemoryMediaAsset(ATTACHMENT, "hash", "sticker", True, "捂脸", PUBLIC_AUDIENCE)
    assert sticker_pool_eligible(sticker)
    for invalid in (
        replace(sticker, asset_kind="photo"),
        replace(sticker, asset_kind="image"),
        replace(sticker, is_marked_sticker=False),
        replace(sticker, audience=UNKNOWN_AUDIENCE),
    ):
        assert not sticker_pool_eligible(invalid)
        assert sticker_audience_for_reply(invalid, (PRIVATE,), "private", frozenset({A})) is None
    assert sticker_audience_for_reply(sticker, (PRIVATE,), "private", frozenset({A})) == PRIVATE
    assert sticker_audience_for_reply(sticker, (PRIVATE,), "group", frozenset({A})) is None


def test_private_plan_inherits_audience_through_block_and_finished_episode():
    block = scheduled_block_from_plan(PRIVATE, "陪你复诊", location="浙一医院")
    assert schedule_view(block, "private", frozenset({A})) == block
    assert schedule_view(block, "private", frozenset({B})).title == "处理私事"
    assert schedule_view(block, "private", frozenset({B})).location is None

    finished = replace(block, actual_summary="陪 A 复诊完，拿到了体检报告")
    assert schedule_view(finished, "private", frozenset({B})).actual_summary is None
    open_block = scheduled_block_from_plan(SELF_AUDIENCE, "买早餐")
    public_summary = replace(open_block, actual_summary="在食堂买了早饭")
    buckets = group_by_audience((finished, public_summary), lambda item: item.audience)
    assert buckets == {PRIVATE: (finished,), SELF_AUDIENCE: (public_summary,)}
    (private_source,) = buckets[PRIVATE]
    episode = episode_from_scheduled_block(
        private_source, block_id=OUTER, episode_id=PARENT, occurred_at=NOW
    )
    assert episode is not None and episode.audience == PRIVATE
    assert episode.text == private_source.actual_summary
    assert episode.source_effect_key == f"block:{OUTER}"
    assert is_visible_to(episode.audience, "private", frozenset({A}))
    assert not is_visible_to(episode.audience, "private", frozenset({B}))


def test_structured_memory_results_take_provenance_from_the_call_not_model_labels():
    result = DigestOutput.model_validate(
        {
            "episodes": [{"text": "陪你复诊", "occurred_at": NOW.isoformat()}],
            "terms": [{"term": "新词", "source_message_ids": [str(OUTER)], "character_fit": True}],
        }
    )
    assert result.terms[0].source_message_ids == (OUTER,)
    assert result.episodes[0].occurred_at == NOW
    with pytest.raises(ValidationError, match="visibility"):
        DigestOutput.model_validate(
            {"episodes": [{"text": "陪你复诊", "occurred_at": NOW, "visibility": "public"}]}
        )
    with pytest.raises(ValidationError, match="source_message_ids"):
        DigestOutput.model_validate(
            {"terms": [{"term": "新词", "source_message_ids": [], "character_fit": True}]}
        )
    assert (
        ConsolidateOutput.model_validate({"tomorrow_notes": "记得带伞"}).tomorrow_notes
        == "记得带伞"
    )
