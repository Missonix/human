"""Render social context for the dynamic user message."""

from collections.abc import Iterable
from datetime import datetime
from uuid import UUID

from human.config import SocialConfig
from human.memory.models import AudiencePolicy, TargetScene
from human.memory.privacy import is_visible_to
from human.social.models import (
    MoodState,
    RelationshipCard,
    RelationshipImprint,
    RelationshipStage,
    active_imprints,
)
from human.social.mood import describe_mood_for_peer, reply_message_budget
from human.social.proactive import ProactiveCandidate, proactive_source_eligible

_RELATIONSHIP_DESCRIPTIONS = {
    RelationshipStage.STRANGER: "你们还不熟，按初次见面相处。",
    RelationshipStage.ACQUAINTANCE: "你们已经见过或聊过几次，是熟人。",
    RelationshipStage.FRIEND: "你把对方当朋友，有话可以直接聊。",
    RelationshipStage.CLOSE_FRIEND: "你们是很亲近的朋友，相处起来比较自在。",
    RelationshipStage.ROMANTIC_AMBIGUOUS: "你们对彼此有好感，还没有确认恋爱关系。",
    RelationshipStage.DATING: "你们在谈恋爱。",
    RelationshipStage.COLD: "你最近对这段关系有点冷下来，交流意愿不高。",
    RelationshipStage.DISGUSTED: "你现在对这段关系很反感，想和对方拉开距离。",
    RelationshipStage.BLOCKED: "你已经决定不再和对方联系。",
}


def render_social_context(
    card: RelationshipCard,
    mood: MoodState,
    *,
    now: datetime,
    target_scene: TargetScene,
    target_members: frozenset[UUID] | None,
    config: SocialConfig,
    imprints: Iterable[RelationshipImprint] = (),
    romantic_partner_id: UUID | None = None,
    exclusivity_retry: bool = False,
    proactive: bool = False,
    proactive_cue: ProactiveCandidate | None = None,
    has_due_promise: bool = False,
    restricted: list[tuple[str, AudiencePolicy]] | None = None,
) -> str:
    """Render one peer's social context after filtering source-derived text."""
    description = describe_mood_for_peer(
        mood, target_scene, target_members, config=config, restricted=restricted
    )
    budget = reply_message_budget(mood, card.stage, config)
    lines = [
        _RELATIONSHIP_DESCRIPTIONS[card.stage],
        f"你这会儿{description}",
        budget.guidance,
    ]
    for imprint in active_imprints(imprints, now):
        if is_visible_to(imprint.audience, target_scene, target_members):
            text = " ".join(imprint.text.split())
            lines.append(f"你还记得那时的感受「{text}」。")
            if restricted is not None and not imprint.audience.is_general:
                restricted.append((text, imprint.audience))
    if romantic_partner_id == card.person_id:
        lines.append("你现在唯一的感情对象就是对方。")
    elif romantic_partner_id is not None:
        lines.append("你现在有喜欢的人了，这次跟对方聊天请保持距离，别暧昧。")
    if exclusivity_retry:
        lines.append("这次重新想一遍怎么回，拉开距离，别发暧昧的话。")

    cue = None
    if (
        proactive_cue is not None
        and target_scene == "private"
        and target_members == frozenset({card.person_id})
        and proactive_source_eligible(proactive_cue, card)
    ):
        cue = " ".join(proactive_cue.cue.split())
    if cue and not has_due_promise:
        lines.append(f"你刚冒出个主动联系对方的念头「{cue}」。")
    if proactive or cue or has_due_promise:
        lines.append("可以顺口说说自己的事或关心对方。绝不说让人内疚的话，也不要催对方回消息。")
    return "\n".join(lines)
