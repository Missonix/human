from datetime import UTC, datetime, timedelta
from pathlib import Path
from re import DOTALL, findall

import pytest
from pydantic import ValidationError
from yaml import safe_load

from human.core.clock import TZ
from human.expression.chat import first_send_time, next_send_time, split_messages, typing_time
from human.mind.chat import MAX_MESSAGE_LENGTH, ChatLine, ChatOutput, build_chat_prompt
from human.persona.provisional import CORE_PERSONA


def test_persona_preserves_every_dialogue_example() -> None:
    portrait = Path("docs/character/jiang-haiyi.md").read_text(encoding="utf-8")
    speech = portrait.split("### 11.2", 1)[1].split("### 11.3", 1)[0]
    examples = findall(r"\*\*([^\n]+)\*\*\n\n```\n(.*?)\n```", speech, DOTALL)
    persona_examples = [
        paragraph
        for paragraph in CORE_PERSONA.split("\n\n")
        if paragraph.partition("\n")[2].startswith(("她：", "对方：", "琪琪："))
    ]

    assert len(examples) == 13
    assert len(persona_examples) == 13
    for (title, dialogue), actual in zip(examples, persona_examples, strict=True):
        if title == '被问"你是不是 AI"':
            title = "被问「你是不是 AI」（熟一点时的玩笑）"
        assert actual == f"{title}\n{dialogue}"
    assert 1500 <= len(CORE_PERSONA) <= 3500
    assert all(
        fact in CORE_PERSONA
        for fact in ("姜海怡", "杭州师范大学", "软件工程", "大四", "拱墅", "考过两次六级")
    )
    assert "想说的多了会拆成几条发，但不是每次都拆" in CORE_PERSONA
    assert "[微笑] 只用来表示阴阳怪气" in CORE_PERSONA
    assert '玩笑式的催问也算追问，比如"你还没说呢[微笑]"。' in CORE_PERSONA

    topics = ("作业", "面试", "衣服", "照片", "柿饼", "红薯", "饭团", "食堂", "奶茶", "橘子")
    for example in persona_examples[7:]:
        assert not any(topic in example for topic in topics)


def test_persona_does_not_contain_blind_inbound_lines() -> None:
    fixtures = sorted(Path("tests/fixtures/blind").glob("*.yaml"))
    assert fixtures
    for fixture in fixtures:
        script = safe_load(fixture.read_text(encoding="utf-8"))
        for turn in script["turns"]:
            assert turn["text"] not in CORE_PERSONA, fixture.name


def test_output_example_is_a_valid_turn() -> None:
    example = ChatOutput.model_json_schema()["example"]
    result = ChatOutput.model_validate(example)

    assert result.reply == "now"
    assert [message.text for message in result.messages] == ["牛 终于不用补测了"]
    assert result.new_details == []
    assert (
        ChatOutput.model_validate(
            {"reply": "later", "inner_thought": "先吃饭", "later_minutes": 20}
        ).later_minutes
        == 20
    )
    assert (
        ChatOutput.model_validate({"reply": "seen_no_reply", "inner_thought": "没啥可回"}).messages
        == []
    )


def test_new_detail_binds_to_a_short_message_that_was_spoken() -> None:
    text = "我宿舍在三楼"
    result = ChatOutput.model_validate(
        {
            "reply": "now",
            "inner_thought": "她在问宿舍",
            "messages": [{"key": "m1", "text": text}],
            "new_details": [{"message_key": "m1", "text": text}],
        }
    )
    (message,) = result.messages
    (detail,) = result.new_details
    assert detail.message_key == message.key
    assert detail.text == message.text
    assert len(message.text) <= MAX_MESSAGE_LENGTH


@pytest.mark.parametrize(
    "values",
    [
        {"reply": "now", "messages": []},
        {"reply": "later"},
        {"reply": "later", "later_minutes": 0},
        {"reply": "later", "later_minutes": 10**18},
        {"reply": "seen_no_reply", "later_minutes": 15},
        {"new_details": [{"message_key": "missing", "text": "榛果"}]},
        {"messages": [{"key": "m1", "text": "嗯"}, {"key": "m1", "text": "呢"}]},
        {
            "messages": [{"key": "m1", "text": "哈" * 41}],
            "new_details": [{"message_key": "m1", "text": "榛果"}],
        },
    ],
)
def test_output_rejects_invalid_choices_and_reservations(values: dict[str, object]) -> None:
    seed = {
        "reply": "now",
        "inner_thought": "刚闲下来",
        "messages": [{"key": "m1", "text": "好呀"}],
    }
    with pytest.raises(ValidationError):
        ChatOutput.model_validate({**seed, **values})


def test_prompt_keeps_thirty_visible_messages_in_beijing_order() -> None:
    origin = datetime(2026, 11, 30, 16, tzinfo=UTC)
    messages = [
        ChatLine(origin + timedelta(minutes=seq), f"入站{seq:02}", seq) for seq in range(1, 34)
    ]
    messages += [ChatLine(origin + timedelta(minutes=31, seconds=30), "我发过的一句")]

    persona, context = build_chat_prompt(
        origin + timedelta(minutes=34), "空闲", "小陈", messages[::-1], read_watermark_seq=32
    )

    assert persona["role"] == "system"
    assert isinstance(persona["content"], str)
    assert persona["content"].startswith(CORE_PERSONA)
    assert context["role"] == "user"
    rendered = context["content"]
    assert isinstance(rendered, str)
    assert "2026年12月01日 星期二 00:34" in rendered
    assert '对方叫 "小陈"' in rendered
    assert "入站33" not in rendered
    assert "入站03" not in rendered
    assert rendered.count("12月1日 00:") == 30
    assert "12月1日 00:31 对方" in rendered
    assert rendered.index("入站31") < rendered.index("我发过的一句") < rendered.index("入站32")


@pytest.mark.parametrize(
    ("activity", "phrase"), [("空闲", "没什么事"), ("上课", "在上课"), ("睡觉", "在睡觉")]
)
def test_prompt_describes_activity_only_for_reply_timing(activity: str, phrase: str) -> None:
    now = datetime(2026, 11, 30, 10, tzinfo=TZ)
    _, context = build_chat_prompt(now, activity, "小陈", [], read_watermark_seq=0)

    assert isinstance(context["content"], str)
    assert context["content"].splitlines()[1] == (
        "（这是你此刻大概在做的事，影响你是现在回还是晚点回。对方问起才说，没人问不用主动提）"
        f"你此刻{phrase}。"
    )


def test_prompt_explains_when_to_reply_and_when_to_drop_a_topic() -> None:
    now = datetime(2026, 11, 30, 10, tzinfo=TZ)
    system, _ = build_chat_prompt(now, "空闲", "小陈", [], read_watermark_seq=0)

    assert isinstance(system["content"], str)
    instructions = system["content"].removeprefix(CORE_PERSONA)
    assert "你有空又有话，就选 now" in instructions
    assert "手头走不开或者困了，但你心里惦记着，就选 later" in instructions
    assert "或者你今天实在没心思，就可以选 seen_no_reply" in instructions
    assert "普通话题，你问过一次对方没接，就放下" in instructions
    assert "现在到点了的事（due_promises），照下面的规则决定问不问" in instructions
    assert "每条短一点" not in instructions


def test_prompt_renders_relationship_after_peer_name_only_when_available() -> None:
    now = datetime(2026, 11, 30, 10, tzinfo=TZ)
    history = [ChatLine(now, "你好", 1)]
    unknown = build_chat_prompt(
        now, "空闲", "小陈", history, read_watermark_seq=1, relationship=None
    )
    known = build_chat_prompt(
        now, "空闲", "小陈", history, read_watermark_seq=1, relationship="同班同学，还不熟"
    )

    assert known[0] == unknown[0]
    unknown_context = unknown[1]["content"]
    known_context = known[1]["content"]
    assert isinstance(unknown_context, str) and isinstance(known_context, str)
    assert "你们的关系" not in unknown_context
    assert (
        '对方叫 "小陈"。\n你们的关系：同班同学，还不熟。\n以下是已经看到的私聊记录。'
        in known_context
    )


def test_split_drafts_preserves_punctuation_and_original_message_keys() -> None:
    prefix = "刚去食堂结果 queue 排了老长，"
    body = "我又绕到隔壁买了个饭团然后被风吹得好冷"
    suffix = "现在终于坐下吃了。"
    long = prefix + body + "。" + suffix
    detail_text = "我一般周五回拱墅。" * 4
    output = ChatOutput.model_validate(
        {
            "reply": "now",
            "inner_thought": "终于吃上了",
            "messages": [
                {"key": "m1", "text": long},
                {"key": "m2", "text": detail_text},
                {"key": "m3", "text": "哈" * 41},
            ],
            "new_details": [{"message_key": "m2", "text": "一般周五回拱墅"}],
        }
    )

    parts = split_messages(output)

    assert [(part.source_message_key, part.text) for part in parts] == [
        ("m1", prefix + body + "。"),
        ("m1", suffix),
        ("m2", detail_text),
        ("m3", "哈" * 40),
        ("m3", "哈"),
    ]


def test_first_send_waits_for_thought_and_later_sends_use_actual_delivery() -> None:
    read = datetime(2026, 11, 30, 10, tzinfo=TZ)
    thought = read + timedelta(seconds=30)
    typing = typing_time("好呀你呢", jitter_seconds=0.25)

    assert typing == timedelta(seconds=2.25)
    assert first_send_time(read, thought, timedelta(seconds=10), typing) == thought + typing
    assert (
        first_send_time(read, thought, timedelta(seconds=60), typing)
        == read + timedelta(seconds=60) + typing
    )
    actual_delivery = thought + timedelta(seconds=8)
    assert next_send_time(actual_delivery, typing) == actual_delivery + typing
