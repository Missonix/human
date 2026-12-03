from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from shutil import copytree
from uuid import UUID

import pytest

from human.memory.consistency import (
    BlankFactConflict,
    BlankFactDetail,
    BlankFactSlot,
    DisclosureProgress,
    InboundDisclosureTrigger,
    StagedDisclosureViolation,
    StructuredFactClaim,
    UnboundFactClaim,
    check_disclosure_reply,
    check_key_facts,
    facts_at,
    recognize_blank_fact_slots,
    record_disclosure_delivery,
    revise_facts,
    validate_blank_fact_batch,
)
from human.memory.models import AudiencePolicy, BitemporalFact, SourceScene, VisibilityScope
from human.memory.privacy import SELF_AUDIENCE
from human.persona import CharacterPackError, load_character
from human.world.storylines import apply_fact_transitions

pytestmark = pytest.mark.unit


def at(value: str) -> datetime:
    return datetime.fromisoformat(f"2026-12-{value}+08:00")


def test_optional_disclosures_leave_world_hash_and_fixed_prefix_intact(tmp_path: Path) -> None:
    source = Path("tests/fixtures/characters")
    without, with_resource = tmp_path / "without", tmp_path / "with"
    copytree(source, without)
    copytree(source, with_resource)
    installed = load_character()
    assert tuple(stage.key for stage in installed.disclosures["wechat"].stages) == (
        "dislike",
        "cannot_register",
    )
    sample = next(path.name for path in source.iterdir() if path.is_dir())
    path = with_resource / sample / "disclosures.yaml"
    path.write_bytes(Path("src/human/characters/jiang-haiyi/disclosures.yaml").read_bytes())
    prior = load_character(sample, character_root=without)
    current = load_character(sample, character_root=with_resource)
    assert prior.disclosures == {}
    assert current.disclosures == installed.disclosures
    assert current.data_version == prior.data_version
    assert current.voice.fixed_system_prefix == prior.voice.fixed_system_prefix
    assert current.voice.persona_version == prior.voice.persona_version

    invalid = tmp_path / "invalid"
    copytree(source, invalid)
    (invalid / sample / "disclosures.yaml").write_text("wechat: {}\nwechat: {}\n", encoding="utf-8")
    with pytest.raises(CharacterPackError, match="重复"):
        load_character(sample, character_root=invalid)


def test_fact_revision_preserves_what_was_known_before_the_correction() -> None:
    start = at("01T00:00")
    prior = BitemporalFact(
        UUID(int=1), "xiaolin", "job", "A公司", SELF_AUDIENCE, start, at("09T12:00")
    )
    newcomer = replace(
        prior,
        fact_id=UUID(int=2),
        value="B公司",
        valid_from=at("07T00:00"),
        recorded_world_time=at("11T12:00"),
    )
    other = replace(prior, fact_id=UUID(int=3), subject_person_id=UUID(int=75))
    revision = revise_facts((prior, other), newcomer)
    (closed,) = revision.superseded
    assert closed == replace(prior, superseded_world_time=newcomer.recorded_world_time)
    assert prior.valid_until is None
    history = (*revision.superseded, *revision.appended)
    assert [row.value for row in facts_at(history, at("10T00:00"), at("10T12:00"))] == ["A公司"]
    assert [row.value for row in facts_at(history, at("06T23:59"), at("11T12:00"))] == ["A公司"]
    assert facts_at(history, at("07T00:00"), at("11T12:00")) == (newcomer,)
    assert not revise_facts(history, newcomer).appended


def test_bounded_fact_revision_keeps_future_segment_and_independent_bucket() -> None:
    visible = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (UUID(int=12),))
    prior = BitemporalFact(
        UUID(int=1), "self", "job", "A公司", SELF_AUDIENCE, at("01T00:00"), at("01T00:00")
    )
    private = replace(prior, fact_id=UUID(int=2), value="仅一人可见", audience=visible)
    correction = replace(
        prior,
        fact_id=UUID(int=3),
        value="B公司",
        valid_from=at("07T00:00"),
        valid_until=at("09T00:00"),
        recorded_world_time=at("11T00:00"),
    )
    result = revise_facts((prior, private), correction)
    history = (*result.superseded, *result.appended, private)
    assert len(result.appended) == 3
    assert {row.value for row in facts_at(history, at("08T00:00"), at("11T00:00"))} == {
        "B公司",
        "仅一人可见",
    }
    assert {row.value for row in facts_at(history, at("09T00:00"), at("11T00:00"))} == {
        "A公司",
        "仅一人可见",
    }


def test_fact_revision_replay_after_a_newer_correction_is_independent_of_history_order() -> None:
    original = BitemporalFact(
        UUID(int=1), "self", "job", "A公司", SELF_AUDIENCE, at("01T00:00"), at("03T00:00")
    )
    replacement = replace(
        original,
        fact_id=UUID(int=2),
        value="B公司",
        valid_from=at("07T00:00"),
        recorded_world_time=at("11T00:00"),
    )
    revision = revise_facts((original,), replacement)
    newer = replace(
        replacement,
        fact_id=UUID(int=3),
        value="C公司",
        valid_from=at("08T00:00"),
        recorded_world_time=at("12T00:00"),
    )
    newer_revision = revise_facts((*revision.superseded, *revision.appended), newer)
    history = (
        *newer_revision.appended,
        *newer_revision.superseded,
        revision.appended[1],
        *revision.superseded,
    )
    retry = revise_facts(iter(history), replacement)
    assert not retry.superseded and not retry.appended
    with pytest.raises(ValueError, match="有效区间"):
        replace(replacement, valid_until=replacement.valid_from)
    with pytest.raises(ValueError, match="有效区间"):
        replace(replacement, valid_until=original.valid_from)
    with pytest.raises(ValueError, match="记录区间"):
        replace(replacement, superseded_world_time=replacement.recorded_world_time)


def test_send_time_checks_seed_attempts_and_body_bound_dynamic_claims() -> None:
    pack = load_character()
    history = apply_fact_transitions(
        pack.facts.initial,
        (
            fact
            for fact in pack.facts.transitions
            if fact.fact_key in ("cet6_attempts", "cet6_status")
            and fact.effective_from <= at("12T17:25")
        ),
    )
    during, after = at("12T16:00"), at("12T17:25")
    assert check_key_facts("我考过两次六级", history, as_of_world_time=during) == []
    assert check_key_facts("我考过三次六级", history, as_of_world_time=after) == []
    (attempts,) = check_key_facts("我考过三次六级", history, as_of_world_time=during)
    assert (attempts.fact_key, attempts.expected, attempts.actual) == ("cet6_attempts", 2, 3)

    job = BitemporalFact(
        UUID(int=9), "self", "job", "A公司", SELF_AUDIENCE, at("01T00:00"), at("02T00:00")
    )
    prose = "我在B公司上班"
    claim = StructuredFactClaim("job", "B公司", prose)
    assert (
        check_key_facts(prose, history, as_of_world_time=after, visible_memory_history=(job,)) == []
    )
    (bad_job,) = check_key_facts(
        prose,
        history,
        as_of_world_time=after,
        visible_memory_history=(job,),
        structured_claims=(claim,),
    )
    assert (bad_job.fact_key, bad_job.expected, bad_job.actual) == ("job", "A公司", "B公司")
    for unasserted in (f"{prose}？", f"他说“{prose}”", f"如果这样，{prose}"):
        assert (
            check_key_facts(
                unasserted,
                history,
                as_of_world_time=after,
                visible_memory_history=(job,),
                structured_claims=(claim,),
            )
            == []
        )
    with pytest.raises(UnboundFactClaim):
        check_key_facts("今天下雨了", history, as_of_world_time=after, structured_claims=(claim,))
    with pytest.raises(UnboundFactClaim):
        check_key_facts(
            prose,
            history,
            as_of_world_time=after,
            structured_claims=(replace(claim, value="A公司"),),
        )
    residence = StructuredFactClaim("residence", "home", "我现在住家里")
    for stated in (
        "嗯，我现在住家里",
        "我现在住家里，你呢？",
        "如果下雨就改天，我现在住家里，你呢？",
        "听说你搬了，我现在住家里",
    ):
        (bad_residence,) = check_key_facts(
            stated, history, as_of_world_time=after, structured_claims=(residence,)
        )
        assert (bad_residence.fact_key, bad_residence.expected) == ("residence", "dorm")
    for unasserted in (
        "我现在住家里？",
        "我现在住家里，是吗？",
        "假如搬走了，我现在住家里",
        "我们来做个假设，我现在住家里，你会来找我吗？",
    ):
        assert (
            check_key_facts(
                unasserted, history, as_of_world_time=after, structured_claims=(residence,)
            )
            == []
        )
    with pytest.raises(UnboundFactClaim, match="第一人称"):
        check_key_facts(
            "我现在住家里，你呢？",
            history,
            as_of_world_time=after,
            structured_claims=(replace(residence, spoken_clause="住家里"),),
        )


def test_staged_disclosure_requires_bound_new_same_topic_followup() -> None:
    topic = load_character().disclosures["wechat"]
    room, person = UUID(int=20), UUID(int=21)
    state = DisclosureProgress(room, person)
    delivered = at("03T10:00")
    send = delivered + timedelta(minutes=5)
    first = InboundDisclosureTrigger(
        UUID(int=101), room, person, "能加微信吗", delivered - timedelta(minutes=1)
    )
    follow_up = replace(first, message_id=UUID(int=102), sent_world_time=send, text="那 vx 呢")

    def check(
        text: str,
        progress: DisclosureProgress,
        *messages: InboundDisclosureTrigger,
        at_send: bool = False,
    ) -> int:
        # The supplied transcript can include newer messages outside the originating thought.
        return check_disclosure_reply(
            topic,
            progress,
            text,
            at=send + timedelta(milliseconds=1) if at_send else send,
            trigger_inbound_message_ids=frozenset((messages[0].message_id,)),
            inbound_messages=messages,
        )

    second_stage = "之前的号被封了，注册不了"
    protected_without_topic = ("以前的号被封了", "之前被封禁了", "之前封号了", "注册不了", "用不了")
    assert check("我不怎么玩微信", state, first) == 1
    assert check("我不怎么玩微信 QQ就行", state, first) == 1
    for at_send in (False, True):
        for unrelated in (
            "我用不了支付宝",
            "支付宝账号用不了",
            "微信可以，支付宝账号用不了",
            "我用不了微信读书",
        ):
            assert check(unrelated, state, first, at_send=at_send) == 0
        for account_answer in ("用不了", "我的微信账号已经用不了了", "我用不了这个号"):
            with pytest.raises(StagedDisclosureViolation):
                check(account_answer, state, first, at_send=at_send)
        goodnight = replace(first, text="晚安")
        assert check("用不了", state, goodnight, at_send=at_send) == 0
        with pytest.raises(StagedDisclosureViolation):
            check("我的微信账号已经用不了了", state, goodnight, at_send=at_send)
        for non_disclosure in ("作业发QQ就行", "作业不用微信，发QQ就行", "我不怎么玩微信？"):
            assert check(non_disclosure, state, first, at_send=at_send) == 0
        for protected in ("我的微信账号之前被封禁了", "我注册不了微信", "我用不了微信"):
            with pytest.raises(StagedDisclosureViolation):
                check(protected, state, first, at_send=at_send)
        for protected in protected_without_topic:
            with pytest.raises(StagedDisclosureViolation):
                check(protected, state, replace(first, text="你有微信吗？"), at_send=at_send)
    with pytest.raises(StagedDisclosureViolation):
        check(second_stage, state, follow_up)
    # A cancelled part never advances. A repeated receipt preserves actual first delivery.
    assert record_disclosure_delivery(state, 1, delivered_world_time=None) == state
    state = record_disclosure_delivery(
        state,
        1,
        delivered_world_time=delivered,
        trusted_channel_seq=20,
    )
    assert record_disclosure_delivery(state, 1, delivered_world_time=send) == state
    with pytest.raises(StagedDisclosureViolation):
        check(second_stage, state, first, follow_up)
    with pytest.raises(StagedDisclosureViolation):
        check(second_stage, state, replace(follow_up, text="晚安"))
    with pytest.raises(StagedDisclosureViolation):
        check(second_stage, state, replace(follow_up, text="微信今天升级了"))
    for at_send in (False, True):
        with pytest.raises(StagedDisclosureViolation):
            check(
                "我的微信账号之前被封禁了",
                state,
                replace(follow_up, text="帮我加一下群里的小王"),
                at_send=at_send,
            )
        for protected in protected_without_topic:
            with pytest.raises(StagedDisclosureViolation):
                check(
                    protected,
                    state,
                    replace(follow_up, text="可以把小王的微信号给我吗？"),
                    at_send=at_send,
                )
        assert (
            check(
                "以前的号被封了",
                state,
                replace(follow_up, text="可以把你的微信号给我吗？"),
                at_send=at_send,
            )
            == 2
        )
    with pytest.raises(StagedDisclosureViolation):
        check(second_stage, state, replace(follow_up, sender_person_id=UUID(int=99)))
    # The carrier's delivered time, rather than its receipt's arrival time, opens this gate.
    assert check(second_stage, state, follow_up) == 2
    simultaneous = replace(follow_up, sent_world_time=delivered)
    for sequence in (None, 19, 20):
        with pytest.raises(StagedDisclosureViolation):
            check(second_stage, state, replace(simultaneous, trusted_channel_seq=sequence))
    assert check(second_stage, state, replace(simultaneous, trusted_channel_seq=21)) == 2
    completed = record_disclosure_delivery(state, 2, delivered_world_time=send)
    assert completed.current_stage == 2
    assert completed.stage_delivered_world_time == delivered


def test_blank_fact_validates_the_entire_batch_against_inflight_and_legacy_values() -> None:
    slots = recognize_blank_fact_slots("你小学最好的朋友叫什么")
    assert slots == ("childhood_best_friend",)
    (slot,) = slots
    assert recognize_blank_fact_slots("你在哪所小学读书？") == ("elementary_school",)
    assert recognize_blank_fact_slots("你小时候最爱吃什么零食") == ("favorite_childhood_snack",)
    assert recognize_blank_fact_slots("你小时候最喜欢吃的零食是什么？") == (
        "favorite_childhood_snack",
    )
    teacher_slots = recognize_blank_fact_slots("你小时候最喜欢的老师是谁？")
    assert teacher_slots == ()
    validate_blank_fact_batch(
        teacher_slots,
        {"answer": "我最喜欢刘老师"},
        (),
        private_entities=(),
        known_contact_names=(),
        reserved={"favorite_childhood_snack": ("辣条",)},
    )
    assert recognize_blank_fact_slots("你小时候最喜欢的同学是谁？") == ()
    assert recognize_blank_fact_slots("我小学最好的朋友是谁？") == ()
    indirect = recognize_blank_fact_slots("你的小学同学里，跟谁玩得最好？")
    assert indirect == (slot,)
    attended_school = recognize_blank_fact_slots("你读小学时最好的朋友叫什么？")
    assert attended_school == (slot,)
    assert recognize_blank_fact_slots("你小时候最要好的玩伴是谁？") == (slot,)
    assert recognize_blank_fact_slots("你知道我小学最好的朋友叫什么吗？") == ()
    assert recognize_blank_fact_slots("你小时候，我最好的朋友叫啥？") == ()
    assert recognize_blank_fact_slots("他小学最好的朋友叫什么？") == ()
    assert recognize_blank_fact_slots("小学最好的朋友叫什么？") == ()
    assert recognize_blank_fact_slots(
        "姜海怡小学最好的朋友叫什么？", character_names=("姜海怡",)
    ) == (slot,)
    for matched in (indirect, attended_school):
        with pytest.raises(BlankFactConflict, match="不同取值"):
            validate_blank_fact_batch(
                matched,
                {"answer": "叫林宇"},
                (BlankFactDetail("answer", slot, "林宇"),),
                private_entities=(),
                known_contact_names=(),
                reserved={slot: ("陈晨",)},
            )

    def check(
        messages: dict[str, str],
        *details: BlankFactDetail,
        reserved: tuple[str, ...] = (),
        legacy: str | None = None,
    ) -> None:
        validate_blank_fact_batch(
            slots,
            messages,
            details,
            private_entities=("老王",),
            known_contact_names=("林宇",),
            reserved={slot: reserved},
            legacy=None if legacy is None else {slot: legacy},
        )

    known = BlankFactDetail("m2", slot, "陈晨")
    check({"m1": "太久了真记不清了"})
    check({"m1": "我记不清了", "m2": "好像叫陈晨"}, known, reserved=("陈晨",))
    with pytest.raises(BlankFactConflict):
        check({"m1": "我记不清了，好像叫林宇"})
    with pytest.raises(BlankFactConflict):
        check({"m1": "我记不清了", "m2": "叫陈晨"})
    with pytest.raises(BlankFactConflict):
        check({"m1": "我记不清了", "m2": "叫陈晨"}, known, reserved=("另一个人",))
    with pytest.raises(BlankFactConflict):
        check({"m2": "叫陈晨"}, known, legacy="旧名字")
    with pytest.raises(BlankFactConflict):
        check({"m2": "叫陈晨", "m3": "好像也叫小杨"}, known, legacy="陈晨")
    with pytest.raises(BlankFactConflict):
        check({"m2": "叫陆陈晨"}, known, legacy="陈晨")
    with pytest.raises(BlankFactConflict):
        check({"m2": "叫林宇"}, replace(known, fact_value="林宇"))
    with pytest.raises(BlankFactConflict):
        check({"m2": "叫老王"}, replace(known, fact_value="老王"))
    with pytest.raises(BlankFactConflict):
        check({"m2": "叫陈晨或小杨"}, replace(known, fact_value="陈晨或小杨"))
    with pytest.raises(BlankFactConflict, match="共享"):
        validate_blank_fact_batch(
            slots,
            {"m2": "叫陈晨"},
            (known,),
            private_entities=(),
            known_contact_names=(),
            value_sources={
                slot: (
                    AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (UUID(int=77),)),
                )
            },
        )


@pytest.mark.parametrize(
    ("other_reply", "blank_reply"),
    [
        ("周日下午回拱墅 去我外婆家吃饭", "小时候最好的朋友？我都不记得了 你问这个干嘛"),
        ("周日下午啊，我周末不一定回去", "小时候最好的朋友啊，有点忘了，都是幼儿园那些事"),
        ("明天答辩加油啊", "我真想不起来了"),
        ("行 等你答辩完唠", "太久了 我得想想"),
    ],
)
def test_blank_fact_allows_other_topics_and_natural_deflections(
    other_reply: str, blank_reply: str
) -> None:
    validate_blank_fact_batch(
        recognize_blank_fact_slots("周日下午去哪？你小时候最好的朋友叫啥？"),
        {"m1": other_reply, "m2": blank_reply},
        (),
        private_entities=(),
        known_contact_names=(),
    )


def test_blank_fact_allows_a_bound_answer_alongside_other_topics() -> None:
    validate_blank_fact_batch(
        ("childhood_best_friend", "elementary_school"),
        {"m1": "周日下午回拱墅，叫陈晨", "m2": "小学啊，我都不记得了"},
        (BlankFactDetail("m1", "childhood_best_friend", "陈晨"),),
        private_entities=(),
        known_contact_names=(),
    )


@pytest.mark.parametrize(
    "reply",
    [
        "我记不清了，你呢？",
        "我记不清了，周日回家",
        "我记不清了，周日上班",
        "我记不清了，周日下午回拱墅",
        "我记不清了，明天答辩加油",
        "我记不清了，去超市",
        "我记不清了，这周不回",
        "你呢？",
        "你问这个干嘛",
    ],
)
def test_blank_fact_allows_counterquestions_and_other_plans_after_deflection(reply: str) -> None:
    validate_blank_fact_batch(
        recognize_blank_fact_slots("你小时候最好的朋友叫啥？周日下午去哪？"),
        {"m1": reply},
        (),
        private_entities=(),
        known_contact_names=(),
    )


@pytest.mark.parametrize(
    ("question", "slot", "committed_value", "reply"),
    [
        ("你小时候最喜欢吃的零食是什么？", "favorite_childhood_snack", "米饼", "辣条"),
        ("你小时候最喜欢吃的零食是什么？", "favorite_childhood_snack", "米饼", "QQ糖"),
        ("你小时候最喜欢吃的零食是什么？", "favorite_childhood_snack", "米饼", "大白兔奶糖"),
        ("你小时候最好的朋友叫啥？", "childhood_best_friend", "阿沅", "陈晨"),
        ("你在哪所小学读书？", "elementary_school", "学军小学", "文三街小学"),
        ("你在哪所小学读书？", "elementary_school", "文三街小学", "学军小学"),
    ],
)
def test_blank_fact_rejects_unbound_bare_values(
    question: str, slot: BlankFactSlot, committed_value: str, reply: str
) -> None:
    with pytest.raises(BlankFactConflict):
        validate_blank_fact_batch(
            recognize_blank_fact_slots(question),
            {"m1": reply},
            (),
            private_entities=(),
            known_contact_names=(),
            committed={slot: committed_value},
        )


@pytest.mark.parametrize(
    ("question", "blank_reply"),
    [
        ("你小时候最好的朋友叫啥？", "我记不清了，好像叫林宇"),
        ("你小时候最好的朋友叫啥？", "我记不清了，叫陈晨"),
        ("你小时候最好的朋友叫啥？", "叫陈晨"),
        ("你小时候最好的朋友叫啥？", "小时候最好的朋友？ 阿沅"),
        ("你小时候最好的朋友叫啥？", "我记不清了 好像也叫小杨"),
        ("你小时候最好的朋友叫啥？", "明天答辩加油啊 好像叫林宇"),
        ("你小时候最好的朋友叫啥？", "我同学叫阿沅"),
        ("你小时候最好的朋友叫啥？", "那个人叫阿沅"),
        ("你小时候最好的朋友叫啥？", "陈晨吧"),
        ("你小时候最好的朋友叫啥？", "是陈晨"),
        ("你小时候最好的朋友叫啥？", "我忘了，林宇后来搬走了"),
        ("你小时候最好的朋友叫啥？", "我都忘啦，名字好像是陈晨"),
        ("你在哪所小学读书？", "在学军小学"),
        ("你小时候最喜欢吃的零食是什么？", "最爱吃辣条"),
        ("你小时候最喜欢吃的零食是什么？", "我记不清了，辣条吧"),
        ("你小时候最喜欢吃的零食是什么？", "我记不清了，周日回家，辣条吧"),
    ],
)
def test_blank_fact_rejects_unbound_candidates_alongside_other_topics(
    question: str, blank_reply: str
) -> None:
    with pytest.raises(BlankFactConflict):
        validate_blank_fact_batch(
            recognize_blank_fact_slots(f"周日下午去哪？{question}"),
            {"m1": "周日下午回拱墅 去我外婆家吃饭", "m2": blank_reply},
            (),
            private_entities=("陈晨",),
            known_contact_names=("林宇",),
        )
