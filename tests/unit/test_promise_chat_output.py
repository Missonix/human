from datetime import datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from human.core.clock import TZ
from human.expression.chat import split_messages
from human.mind.chat import (
    ChatLine,
    ChatOutput,
    DuePromise,
    PromiseSnapshot,
    build_chat_prompt,
    chat_output_for,
)
from human.promises.dates import PromiseDateRules

_BASIS = datetime(2026, 11, 30, 20, tzinfo=TZ)
_TURN = {
    "reply": "now",
    "inner_thought": "看看空不空",
    "messages": [{"key": "m1", "text": "面试咋样"}, {"key": "m2", "text": "结果出来了吗"}],
}
_ASK = {"handle": "P7", "asked": True, "message_key": "m1"}
_SKIP = {"handle": "P19", "asked": False}


def _snapshot(*handles: str, basis: datetime = _BASIS, offset: int = 60) -> PromiseSnapshot:
    return PromiseSnapshot(
        due_promises=[
            DuePromise(
                handle=handle,
                promise_id=uuid4(),
                run_seq=1,
                topic="问面试结果",
                when_text="周四晚上",
            )
            for handle in handles
        ],
        validation_basis=basis,
        date_rules=PromiseDateRules(today_offset_minutes=offset),
    )


def test_legacy_output_still_loads_and_empty_snapshot_accepts_no_decisions() -> None:
    legacy = ChatOutput.model_validate(_TURN)
    result = chat_output_for(_snapshot()).model_validate(_TURN)

    assert legacy.promises == result.promises == []
    assert legacy.due_promises == result.due_promises == []
    with pytest.raises(ValidationError, match="所有已到点的编号"):
        chat_output_for(_snapshot()).model_validate({**_TURN, "due_promises": [_ASK]})


@pytest.mark.parametrize("field", ["promises", "cares"])
def test_live_topics_require_a_fingerprint_word_but_archived_output_can_load(field: str) -> None:
    draft = {"topic": "🏀！", "when_text": "明天", "message_key": "m1"}
    turn = {**_TURN, field: [draft]}
    with pytest.raises(ValidationError, match="可区分的事件词项"):
        chat_output_for(_snapshot()).model_validate(turn)
    archived = ChatOutput.model_validate(turn, context="delivered_or_planned_decision")
    expected = draft if field == "promises" else {**draft, "source_message_id": None}
    assert archived.model_dump()[field] == [expected]
    draft["topic"] = "打🏀"
    assert (
        chat_output_for(_snapshot()).model_validate(turn).model_dump()[field][0]["topic"] == "打🏀"
    )


def test_dynamic_example_is_valid_and_includes_real_snapshot_handles() -> None:
    model = chat_output_for(_snapshot("P7", "P19"))
    sample = model.model_validate(model.model_json_schema()["example"])

    assert sample.reply == "now"
    assert len(sample.messages) == 1
    assert sample.messages[0].text.endswith("？")
    assert sample.new_details == []
    assert [(decision.handle, decision.asked) for decision in sample.due_promises] == [
        ("P7", True),
        ("P19", False),
    ]
    assert sample.due_promises[0].message_key == sample.messages[0].key
    with pytest.raises(ValidationError, match="extra_forbidden"):
        model.model_validate({**_TURN, "due_promises": [_ASK, _SKIP], "unexpected": 1})


@pytest.mark.parametrize(
    "overrides",
    [
        {"due_promises": [_ASK]},
        {"due_promises": [_ASK, _SKIP, {"handle": "P9", "asked": False}]},
        {"due_promises": [_ASK, _SKIP, _SKIP]},
        {"due_promises": [{"handle": "P7", "asked": "true", "message_key": "m1"}, _SKIP]},
        {"due_promises": [{"handle": "P7", "asked": True}, _SKIP]},
        {"due_promises": [{**_ASK, "message_key": "missing"}, _SKIP]},
        {"due_promises": [_ASK, {**_SKIP, "message_key": "m2"}]},
        {"due_promises": [_ASK, {**_SKIP, "asked": True, "message_key": "m1"}]},
        {"messages": [{"key": "m1", "text": "哈" * 41}]},
        {"reply": "later", "later_minutes": 1},
        {"reply": "seen_no_reply"},
    ],
)
def test_rejects_incomplete_or_inconsistent_due_decisions(overrides: dict[str, object]) -> None:
    model = chat_output_for(_snapshot("P7", "P19"))
    turn = {**_TURN, "due_promises": [_ASK, _SKIP]}

    ChatOutput.model_validate(turn)
    with pytest.raises(ValidationError):
        model.model_validate({**turn, **overrides})


def test_allows_later_when_each_due_promise_is_explicitly_declined() -> None:
    model = chat_output_for(_snapshot("P19"))
    later = model.model_validate(
        {**_TURN, "reply": "later", "later_minutes": 2, "due_promises": [_SKIP]}
    )

    assert later.reply == "later"
    assert later.due_promises[0].message_key is None


@pytest.mark.parametrize(
    ("drafts", "when", "key"),
    [
        ([{"key": "m1", "text": "好呀"}], "明天", "missing"),
        ([{"key": "m1", "text": "哈" * 41}], "明天", "m1"),
        ([{"key": "m1", "text": "有空问你"}], "有空", "m1"),
    ],
)
def test_rejects_promise_without_a_short_message_and_resolvable_when(
    drafts: list[dict[str, str]], when: str, key: str
) -> None:
    turn = {
        **_TURN,
        "messages": drafts,
        "promises": [{"topic": "面试", "when_text": when, "message_key": key}],
    }

    assert ChatOutput.model_validate(turn).promises
    with pytest.raises(ValidationError):
        chat_output_for(_snapshot()).model_validate(turn)


@pytest.mark.parametrize(
    "drafts",
    [
        [{"key": "m1", "text": "问" * 40}, {"key": "m2", "text": "答" * 40}],
        ["问" * 40, "答" * 40],
    ],
)
def test_validates_with_captured_time_rules_and_keeps_bound_messages_whole(
    drafts: list[dict[str, str]] | list[str],
) -> None:
    turn = {
        **_TURN,
        "messages": drafts,
        "promises": [{"topic": " Ｐ Ａ ", "when_text": "今晚", "message_key": "m2"}],
        "due_promises": [_ASK],
    }
    late = _BASIS.replace(hour=23, minute=50)
    snapshot = _snapshot("P7", basis=late, offset=2)
    recorded = PromiseSnapshot.model_validate_json(snapshot.model_dump_json())
    result = chat_output_for(recorded).model_validate(turn)

    assert result.promises[0].topic == " Ｐ Ａ "
    assert [(part.source_message_key, part.text) for part in split_messages(result)] == [
        ("m1", "问" * 40),
        ("m2", "答" * 40),
    ]
    # Settlement re-validates the stored output against the same snapshot.
    stored = chat_output_for(recorded).model_validate(result.model_dump(mode="json"))
    assert stored.model_dump() == result.model_dump()
    assert [(decision.handle, decision.message_key) for decision in stored.due_promises] == [
        ("P7", "m1")
    ]
    assert [promise.message_key for promise in stored.promises] == ["m2"]
    with pytest.raises(ValidationError, match="when_text"):
        chat_output_for(_snapshot("P7", basis=late)).model_validate(turn)


@pytest.mark.parametrize(
    "markers",
    [
        {"promises": [{"topic": "面试", "when_text": "明天", "message_key": "m1"}]},
        {"due_promises": [_ASK]},
    ],
)
def test_blind_output_splits_long_messages_equally_with_promise_markers(
    markers: dict[str, object],
) -> None:
    turn = {**_TURN, "messages": [{"key": "m1", "text": "哈" * 41}]}
    plain = split_messages(ChatOutput.model_validate(turn))
    marked = split_messages(ChatOutput.model_validate({**turn, **markers}))

    assert marked == plain
    assert [part.text for part in marked] == ["哈" * 40, "哈"]


def test_due_prompt_goes_after_relationship_and_before_history() -> None:
    prompt = build_chat_prompt(
        _BASIS,
        "空闲",
        "小周",
        [ChatLine(_BASIS, "说起面试", 1)],
        read_watermark_seq=1,
        relationship="同学",
        due_promises=_snapshot("P7").due_promises,
        proactive=True,
    )
    context = prompt[1]["content"]
    assert isinstance(context, str)
    assert (
        '你们的关系：同学。\n[P7] 你之前答应过："问面试结果"（当时说的是"周四晚上"），现在到时间了。\n'
        "对方现在没有发新消息。你想起答应过的 [P7]，主动去问问。\n"
        "以下是已经看到的私聊记录。标为「我」的是你（姜海怡）发的，"
        "标为「对方」的是和你聊天的人发的。"
    ) in context
