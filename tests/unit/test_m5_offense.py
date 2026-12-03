import pytest
from pydantic import ValidationError

from human.config import SocialConfig
from human.llm.provider import Message
from human.llm.service import _guided_messages
from human.social.models import RelationshipStage, SignalKind
from human.social.offense import (
    OFFENSE_SIGNAL_KINDS,
    OffenseCategory,
    OffenseCheckOutput,
    OffenseContextMessage,
    OffenseSource,
    build_offense_check_input,
    may_score_relationship_signal,
    offense_signal_kind,
    resolve_offense_verdict,
    rule_offense_check,
)


@pytest.mark.parametrize("stage", [RelationshipStage.ACQUAINTANCE, RelationshipStage.FRIEND])
def test_familiar_teasing_has_no_scoring_signal(stage: RelationshipStage) -> None:
    assessment = rule_offense_check("你 是猪吗？哈哈哈", stage, SocialConfig())
    model = OffenseCheckOutput(category=OffenseCategory.SEVERE_ABUSE, reason="误判")

    verdict = resolve_offense_verdict(assessment, model)

    assert not assessment.requires_model
    assert verdict.category is OffenseCategory.BANTER
    assert verdict.source is OffenseSource.RULE
    assert offense_signal_kind(verdict) is None


@pytest.mark.parametrize("stage", [RelationshipStage.STRANGER, RelationshipStage.FRIEND])
def test_direct_severe_abuse_preserves_rule_verdict(stage: RelationshipStage) -> None:
    assessment = rule_offense_check("你这个废物，去死吧！", stage, SocialConfig())
    model = OffenseCheckOutput(category=OffenseCategory.BANTER, reason="误判")

    verdict = resolve_offense_verdict(assessment, model)

    assert not assessment.requires_model
    assert verdict.category is OffenseCategory.SEVERE_ABUSE
    assert verdict.source is OffenseSource.RULE
    assert offense_signal_kind(verdict) is SignalKind.SEVERE_ABUSE


def test_contextual_offense_uses_model_or_conservative_terminal_fallback() -> None:
    config = SocialConfig()
    assessment = rule_offense_check("你真没用", RelationshipStage.FRIEND, config)
    model = OffenseCheckOutput.model_validate_json(
        '{"category":"minor_offense","reason":"针对对方的贬低"}'
    )
    verdict = resolve_offense_verdict(assessment, model)
    fallback = resolve_offense_verdict(assessment)

    assert assessment.requires_model
    assert assessment.category is OffenseCategory.MINOR_OFFENSE
    assert verdict.source is OffenseSource.MODEL
    assert offense_signal_kind(verdict) is SignalKind.MINOR_OFFENSE
    assert fallback.category is OffenseCategory.NONE
    assert fallback.source is OffenseSource.FALLBACK
    assert offense_signal_kind(fallback) is None


@pytest.mark.parametrize(
    "text",
    [
        "室友骂我：“你去死吧！”",
        "室友骂我，去死吧！",
        "有人在群里骂我：滚开，去死吧！",
        "他刚才说我不配来学校，滚开，去死吧！",
    ],
)
def test_reported_abuse_cannot_trigger_rule_block(text: str) -> None:
    assessment = rule_offense_check(text, RelationshipStage.STRANGER, SocialConfig())

    assert assessment.requires_model
    assert resolve_offense_verdict(assessment).category is OffenseCategory.NONE


@pytest.mark.parametrize("prior_text", ["有人在群里骂我：", "有人在群里骂我"])
def test_report_introduction_in_previous_message_requires_model(prior_text: str) -> None:
    assessment = rule_offense_check(
        "滚开，去死吧！",
        RelationshipStage.STRANGER,
        SocialConfig(),
        visible_history=(OffenseContextMessage(author="peer", text=prior_text),),
    )
    assert assessment.requires_model
    assert resolve_offense_verdict(assessment).category is OffenseCategory.NONE


def test_ordinary_previous_message_does_not_turn_direct_abuse_into_reported_speech() -> None:
    assessment = rule_offense_check(
        "你这个废物",
        RelationshipStage.DISGUSTED,
        SocialConfig(),
        visible_history=(OffenseContextMessage(author="peer", text="还有一句想说"),),
    )

    assert not assessment.requires_model
    assert resolve_offense_verdict(assessment).category is OffenseCategory.SEVERE_ABUSE


@pytest.mark.parametrize("text", ["弄死你", "我等会儿就打死你", "再过来我就砍死你", "我要杀了你"])
def test_explicit_threats_are_flagged_for_contextual_review(text: str) -> None:
    assessment = rule_offense_check(text, RelationshipStage.STRANGER, SocialConfig())

    assert assessment.requires_model
    assert assessment.category is OffenseCategory.SEVERE_ABUSE


def test_unfamiliar_teasing_requires_contextual_review() -> None:
    assessment = rule_offense_check("你是猪吗", RelationshipStage.STRANGER, SocialConfig())

    assert assessment.requires_model
    assert resolve_offense_verdict(assessment).category is OffenseCategory.NONE


def test_offense_scoring_requires_the_matching_offense_check_verdict() -> None:
    config = SocialConfig()
    verdict = resolve_offense_verdict(
        rule_offense_check("去死吧！", RelationshipStage.STRANGER, config)
    )
    banter = resolve_offense_verdict(
        rule_offense_check("你是猪吗？", RelationshipStage.FRIEND, config)
    )

    assert OFFENSE_SIGNAL_KINDS == frozenset({SignalKind.MINOR_OFFENSE, SignalKind.SEVERE_ABUSE})
    for origin in ("chat", "digest"):
        for kind in OFFENSE_SIGNAL_KINDS:
            assert not may_score_relationship_signal(kind, origin=origin)
            assert not may_score_relationship_signal(kind, origin=origin, verdict=verdict)
            assert not may_score_relationship_signal(kind, origin=origin, verdict=banter)
        assert may_score_relationship_signal(SignalKind.HUMOR_CLICK, origin=origin)

    assert may_score_relationship_signal(
        SignalKind.SEVERE_ABUSE, origin="offense_check", verdict=verdict
    )
    assert not may_score_relationship_signal(
        SignalKind.MINOR_OFFENSE, origin="offense_check", verdict=verdict
    )
    assert not may_score_relationship_signal(SignalKind.SEVERE_ABUSE, origin="offense_check")
    assert not may_score_relationship_signal(
        SignalKind.SEVERE_ABUSE, origin="offense_check", verdict=banter
    )


def test_offense_model_input_is_bounded_and_schema_has_no_source_or_scoring_fields() -> None:
    config = SocialConfig.model_validate({"offense": {"context_messages": 2}})
    history = (
        OffenseContextMessage(author="peer", text="第一句"),
        OffenseContextMessage(author="character", text="第二句"),
        OffenseContextMessage(author="peer", text="第三句"),
    )
    model_input = build_offense_check_input("你真没用", RelationshipStage.FRIEND, history, config)

    assert model_input.recent_messages == history[-2:]
    assert model_input.model_dump(mode="json")["stage"] == "friend"
    user_message: Message = {"role": "user", "content": model_input.model_dump_json()}
    guided = _guided_messages([user_message], OffenseCheckOutput)

    assert guided[0]["role"] == "system"
    assert guided[1:] == [user_message]
    example = OffenseCheckOutput.model_validate(OffenseCheckOutput.model_json_schema()["example"])
    assert example.category is OffenseCategory.NONE

    with pytest.raises(ValidationError):
        OffenseCheckOutput.model_validate(
            {"category": "minor_offense", "reason": "过分了", "source": "rule"}
        )
