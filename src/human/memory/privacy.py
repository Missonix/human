"""Audience checks for source records, derived memory, and prompt views."""

from collections.abc import Callable, Iterable, Mapping
from datetime import datetime
from uuid import UUID

from human.memory.models import (
    AudiencePolicy,
    Episode,
    MemoryMediaAsset,
    MessageAttachment,
    MessageReference,
    ScheduledMemory,
    SourceScene,
    TargetScene,
    VisibilityScope,
)

SELF_AUDIENCE = AudiencePolicy(VisibilityScope.SELF, SourceScene.SELF)
PUBLIC_AUDIENCE = AudiencePolicy(VisibilityScope.PUBLIC, SourceScene.PUBLIC)
UNKNOWN_AUDIENCE = AudiencePolicy(VisibilityScope.UNKNOWN, SourceScene.UNKNOWN)


def _is_restricted(policy: AudiencePolicy) -> bool:
    return (
        policy.visibility_scope == VisibilityScope.AUDIENCE
        and policy.source_scene != SourceScene.UNKNOWN
    )


def can_supply_memory(policy: AudiencePolicy) -> bool:
    """Only known, valid audience and source combinations can supply model input."""
    return policy.is_general or _is_restricted(policy)


def is_visible_to(
    record: AudiencePolicy, target_scene: TargetScene, current_members: frozenset[UUID] | None
) -> bool:
    if target_scene not in ("private", "group"):
        return False
    if record.is_general:
        return True
    return (
        _is_restricted(record)
        and bool(current_members)
        and not (record.source_scene == SourceScene.PRIVATE and target_scene == "group")
        and frozenset(record.audience_person_ids).issuperset(current_members or ())
    )


def intersect_audiences(sources: Iterable[AudiencePolicy]) -> AudiencePolicy | None:
    """Return the strictest common audience, or None when reuse must be rejected."""
    policies = tuple(sources)
    if not policies or not all(map(can_supply_memory, policies)):
        return None
    if all(policy == policies[0] for policy in policies):
        return policies[0]
    limited = [policy for policy in policies if _is_restricted(policy)]
    if not limited:
        return (
            SELF_AUDIENCE
            if any(policy != PUBLIC_AUDIENCE for policy in policies)
            else (PUBLIC_AUDIENCE)
        )
    members = set(limited[0].audience_person_ids)
    for policy in limited[1:]:
        members.intersection_update(policy.audience_person_ids)
    if not members:
        return None
    scenes = {policy.source_scene for policy in limited}
    scene = next(
        scene
        for scene in (SourceScene.PRIVATE, SourceScene.GROUP, SourceScene.SELF, SourceScene.PUBLIC)
        if scene in scenes
    )
    return AudiencePolicy(VisibilityScope.AUDIENCE, scene, tuple(members))


def require_self_narrative(sources: Iterable[AudiencePolicy]) -> AudiencePolicy:
    """Reject private or unknown input before generating self/tomorrow notes."""
    policies = tuple(sources)
    if not policies or not all(policy.is_general for policy in policies):
        raise ValueError("自我叙事只能使用明确的 self/public 来源。")
    return SELF_AUDIENCE


def group_by_audience[T](
    records: Iterable[T], audience_of: Callable[[T], AudiencePolicy]
) -> dict[AudiencePolicy, tuple[T, ...]]:
    """Group valid source records by exact triplet before any model call."""
    buckets: dict[AudiencePolicy, list[T]] = {}
    for record in records:
        policy = audience_of(record)
        if can_supply_memory(policy):
            buckets.setdefault(policy, []).append(record)
    return {audience: tuple(items) for audience, items in buckets.items()}


def impression_sources[T](
    records: Iterable[T],
    audience_of: Callable[[T], AudiencePolicy],
    *,
    person_id: UUID | None = None,
) -> tuple[T, ...]:
    """With no person ID supply public sources, otherwise include that person's DMs."""
    allowed = {PUBLIC_AUDIENCE}
    if person_id is not None:
        allowed.add(AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (person_id,)))
    return tuple(record for record in records if audience_of(record) in allowed)


def reference_audience(
    outer: MessageReference,
    messages: Mapping[UUID, MessageReference],
    attachments: Mapping[UUID, MessageAttachment],
) -> AudiencePolicy | None:
    """Account for attachments on the outer message and on every referenced message."""
    sources: list[AudiencePolicy] = []
    visited: set[UUID] = set()
    message = outer
    while message.message_id not in visited:
        visited.add(message.message_id)
        sources.append(message.audience)
        for attachment_id in message.attachment_ids:
            attachment = attachments.get(attachment_id)
            if attachment is None or attachment.attachment_id != attachment_id:
                return None
            sources.append(attachment.audience)
        reply_to = message.reply_to_message_id
        if reply_to is None:
            return intersect_audiences(sources)
        parent = messages.get(reply_to)
        if parent is None or parent.message_id != reply_to:
            return None
        message = parent
    return None


def sticker_pool_eligible(asset: MemoryMediaAsset) -> bool:
    return (
        asset.asset_kind == "sticker"
        and asset.is_marked_sticker
        and can_supply_memory(asset.audience)
    )


def sticker_audience_for_reply(
    asset: MemoryMediaAsset,
    sources: Iterable[AudiencePolicy],
    target_scene: TargetScene,
    current_members: frozenset[UUID] | None,
) -> AudiencePolicy | None:
    if not sticker_pool_eligible(asset):
        return None
    policy = intersect_audiences((*sources, asset.audience))
    if policy is not None and is_visible_to(policy, target_scene, current_members):
        return policy
    return None


def scheduled_block_from_plan(
    source: AudiencePolicy, title: str, *, location: str | None = None
) -> ScheduledMemory:
    return ScheduledMemory(source, title, location)


def episode_from_scheduled_block(
    block: ScheduledMemory, *, block_id: UUID, episode_id: UUID, occurred_at: datetime
) -> Episode | None:
    if not block.actual_summary:
        return None
    return Episode(
        episode_id,
        block.actual_summary,
        occurred_at,
        block.audience,
        source_effect_key=f"block:{block_id}",
    )


def schedule_view(
    block: ScheduledMemory, target_scene: TargetScene, current_members: frozenset[UUID] | None
) -> ScheduledMemory:
    """Use this single view for both activity and chat world context."""
    if is_visible_to(block.audience, target_scene, current_members):
        return block
    return ScheduledMemory(SELF_AUDIENCE, "处理私事")
