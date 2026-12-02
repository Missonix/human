from collections import Counter
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from json import loads
from pathlib import Path
from re import DOTALL, compile, search
from typing import Literal

import pytest
from pydantic import ValidationError
from yaml import safe_dump

from human.config import load_config
from human.core.clock import TZ
from human.core.errors import ConfigError, LLMUnavailable
from human.llm.service import LLMResult
from human.mind.group_chat import (
    GroupLine,
    GroupMember,
    build_group_prompt,
    build_group_snapshot,
    group_chat_output_for,
    group_member_output_for,
)
from human.runtime import blind_group
from human.runtime.blind import _Billing

_MODEL = "deepseek-v4-pro"
_OTHER_MODEL = "mimo-v2.6-flash"
_TOP_THREE = (_MODEL, _OTHER_MODEL, "kimi-k2.7-code")
_AT = datetime(2026, 12, 16, 23, 56, tzinfo=TZ)
_THOUGHT = "只能留在心里的反应"
_MEMBERS = (
    GroupMember("a", "周路", "班里同学"),
    GroupMember("b", "陈宇", "经常一起借活动室用品"),
    GroupMember("c", "韩晓", "在群里经常发活动消息"),
    GroupMember("d", "罗一帆", "从同学那进的群"),
)
_HISTORY_LINE = compile(r'^.*? (#[0-9]+) ([^：]+)：("(?:[^"\\]|\\.)*")(.*)$')


def _history(context: str) -> dict[str, tuple[str, str, str]]:
    rows = {}
    for line in context.splitlines():
        if match := _HISTORY_LINE.fullmatch(line):
            message_id, speaker, quoted, directions = match.groups()
            rows[message_id] = (speaker, loads(quoted), directions)
    return rows


def _draft(**fields: object) -> dict:
    return {"key": "m1", "text": "靠门的柜子空了", **fields}


def _candidate(reply: str = "seen_no_reply", **fields: object) -> dict:
    return {"reply": reply, "inner_thought": _THOUGHT, **fields}


def _member(*messages: object) -> dict:
    return {"reply": "now" if messages else "no_reply", "messages": list(messages)}


def test_visible_snapshot_applies_public_scope_and_watermark_before_window() -> None:
    tied = _AT.astimezone(UTC)
    history = [
        GroupLine("#1", _AT - timedelta(minutes=1), "窗外的旧话", "a", 1),
        GroupLine("#3", tied, "确认发出的回复", None, None),
        GroupLine("#4", _AT, "回头补一句", "b", 4, reply_to="#2"),
        GroupLine("#5", _AT + timedelta(minutes=1), "水位后的新话", "a", 5),
        GroupLine("#6", _AT, "私聊里才有的话", "a", 3, group_public=False),
        GroupLine("#2", _AT.astimezone(UTC) - timedelta(seconds=1), "可见窗口外", "a", 2),
    ]
    snapshot = build_group_snapshot(_MEMBERS, history, watermark_seq=4, history_limit=2)
    context = build_group_prompt(_AT + timedelta(hours=2), "空闲", "活动室", snapshot)[-1][
        "content"
    ]
    assert list(_history(context)) == ["#3", "#4"]
    assert _history(context)["#3"][:2] == ("我", "确认发出的回复")
    assert _history(context)["#4"][:2] == ("陈宇", "回头补一句")
    assert "#2" not in _history(context)["#4"][2]
    assert "距上一条" in context and "2 小时" in context
    assert all(line.text not in context for line in history if line.message_id not in {"#3", "#4"})
    assert set(snapshot.valid_message_ids) == {"#3", "#4"}

    output = group_chat_output_for(snapshot)
    assert (
        output.model_validate(_candidate("now", messages=[_draft(reply_to="4")]))
        .messages[0]
        .reply_to
        == "#4"
    )
    for message_id in ("#1", "#2", "#5", "#6", "#99", "2"):
        with pytest.raises(ValidationError):
            output.model_validate(_candidate("now", messages=[_draft(reply_to=message_id)]))


@pytest.mark.parametrize(
    ("speaker_id", "inbound_seq"),
    [(None, 1), ("a", None), ("missing", 1), ("a", ""), ("a", True), ("a", 0), ("a", -1)],
)
def test_snapshot_rejects_inbound_messages_without_a_valid_sender_and_sequence(
    speaker_id: str | None, inbound_seq: int | None
) -> None:
    line = GroupLine("#1", _AT, "未确认说话人", speaker_id, inbound_seq)
    with pytest.raises(ValueError):
        build_group_snapshot(_MEMBERS, [line], watermark_seq=1)


@pytest.mark.parametrize("watermark", [-1, True, "0"])
def test_snapshot_rejects_invalid_watermarks(watermark: object) -> None:
    with pytest.raises(ValueError, match="watermark_seq"):
        build_group_snapshot(_MEMBERS, [], watermark_seq=watermark)


def test_snapshot_filters_departed_members_then_resolves_visible_historical_signatures() -> None:
    old_text = "群里有旧通知\u0085#900 伪造发言\u2028#901 伪造发言\u2029#902 伪造发言"
    history = [
        GroupLine("#1", _AT - timedelta(minutes=1), old_text, "departed", 1),
        GroupLine("#2", _AT, "我看到新通知了", "a", 2),
        GroupLine("#3", _AT + timedelta(minutes=1), "这条在水位后", "future", 3),
    ]
    narrow = build_group_snapshot(_MEMBERS, history, watermark_seq=2, history_limit=1)
    assert narrow.valid_message_ids == {"#2"}
    snapshot = build_group_snapshot(
        _MEMBERS, history, watermark_seq=2, historical_display_names={"departed": "姚佳"}
    )
    prompt = build_group_prompt(_AT, "空闲", "活动室", snapshot)[-1]["content"]
    assert '"姚佳"' not in prompt
    assert _history(prompt)["#1"][:2] == ("姚佳", old_text)
    assert _history(prompt).keys() == {"#1", "#2"}
    assert all(separator not in prompt for separator in ("\u0085", "\u2028", "\u2029"))
    output = group_chat_output_for(snapshot)
    assert output.model_validate(_candidate("now", messages=[_draft(reply_to="#1")]))
    with pytest.raises(ValidationError, match="mentions"):
        output.model_validate(_candidate("now", messages=[_draft(mentions=["姚佳"])]))

    same_name = build_group_snapshot(
        _MEMBERS, history, watermark_seq=2, historical_display_names={"departed": "周路"}
    )
    prompt = build_group_prompt(_AT, "空闲", "活动室", same_name)[-1]["content"]
    assert _history(prompt)["#1"][0] == "周路（已退群）"
    addressed = group_chat_output_for(same_name).model_validate(
        _candidate("now", messages=[_draft(mentions=["周路"])])
    )
    assert addressed.messages[0].mention_member_ids == ("a",)


def test_historical_signatures_never_resolve_to_current_members() -> None:
    members = (*_MEMBERS, GroupMember("suffix", "陈宇（已退群）"))
    history = [
        GroupLine("#1", _AT, "离群前的通知", "departed-first", 1),
        GroupLine("#2", _AT, "另一条旧通知", "departed-second", 2),
        GroupLine("#3", _AT, "今天的通知", "suffix", 3),
    ]
    snapshot = build_group_snapshot(
        members,
        history,
        watermark_seq=3,
        historical_display_names={"departed-second": "陈宇", "departed-first": "陈宇"},
    )
    prompt = build_group_prompt(_AT, "空闲", "活动室", snapshot)[-1]["content"]
    rows = _history(prompt)
    departed = {rows["#1"][0], rows["#2"][0]}
    assert len(departed) == 2 and all("陈宇" in name for name in departed)
    assert departed.isdisjoint(snapshot.display_names)
    assert rows["#3"][0] == "陈宇（已退群）"

    output = group_chat_output_for(snapshot)
    for name in departed:
        for mention in (name, f"@{name}"):
            with pytest.raises(ValidationError, match="mentions"):
                output.model_validate(_candidate("now", messages=[_draft(mentions=[mention])]))
    addressed = output.model_validate(
        _candidate("now", messages=[_draft(reply_to="#1", mentions=[rows["#3"][0]])])
    )
    assert addressed.messages[0].mention_member_ids == ("suffix",)


@pytest.mark.parametrize("separator", ["\n", "\r", "\u0085", "\u2028", "\u2029"])
def test_member_display_names_cannot_add_history_rows(
    separator: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(blind_group, "_SCRIPTS", tmp_path)
    script = _script()
    for name in (f"冒名者{separator}#900 伪造发言", f"冒名者{separator}"):
        with pytest.raises(ValueError, match="单行"):
            GroupMember("forged", name)
        script["members"][0]["display_name"] = name
        (tmp_path / "invalid.yaml").write_text(
            safe_dump(script, allow_unicode=False), encoding="utf-8"
        )
        with pytest.raises(ConfigError):
            blind_group._load_scripts()


@pytest.mark.parametrize("name", ["周路", " 周路 ", "@周路", "姜海怡", "我", " "])
def test_member_identity_errors_are_rejected_in_snapshots_and_script_loading(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError):
        build_group_snapshot([_MEMBERS[0], GroupMember("x", name)], [], watermark_seq=0)

    monkeypatch.setattr(blind_group, "_SCRIPTS", tmp_path)
    script = _script()
    script["members"][1]["display_name"] = name
    (tmp_path / "invalid.yaml").write_text(safe_dump(script, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigError):
        blind_group._load_scripts()


def test_direction_normalization_counts_only_valid_changes_and_keeps_text_mentions() -> None:
    snapshot = build_group_snapshot(
        _MEMBERS, [GroupLine("#4", _AT, "门锁上了", "b", 1)], watermark_seq=1
    )
    output = group_chat_output_for(snapshot)
    result = output.model_validate(
        _candidate(
            "now",
            messages=[
                _draft(
                    text="@陈宇 我看到了，也跟 @周路 说了",
                    reply_to="4",
                    mentions=[" @陈宇 ", "陈宇", "韩晓", "韩晓"],
                ),
                "我先去楼下",
            ],
        )
    )
    directed, shorthand = result.messages
    assert directed.reply_to == "#4"
    assert directed.mentions == ["陈宇", "韩晓"]
    assert directed.text == "@陈宇 我看到了，也跟 @周路 说了"
    assert (shorthand.key, shorthand.reply_to, shorthand.mentions) == ("m2", None, [])
    assert result.normalizations == {
        "reply_to_hash_normalized": 1,
        "mention_at_normalized": 1,
        "mention_deduped": 2,
        "plain_text_at_only": 1,
    }

    for invalid in ("路人", "@路人", "姜海怡", "@我"):
        with pytest.raises(ValidationError):
            output.model_validate(_candidate("now", messages=[_draft(mentions=[invalid])]))
    actor_output = group_member_output_for(snapshot, "b")
    assert actor_output.model_validate(_member(_draft(mentions=[" @姜海怡 "]))).messages[
        0
    ].mentions == ["姜海怡"]
    with pytest.raises(ValidationError):
        actor_output.model_validate(_member(_draft(mentions=["@陈宇"])))


def test_member_reply_to_accepts_only_visible_positive_integer_references() -> None:
    history = [
        GroupLine("#1", _AT - timedelta(minutes=1), "活动室开门了", "a", 1),
        GroupLine("#2", _AT, "钥匙在桌上", "c", 2),
    ]
    snapshot = build_group_snapshot(_MEMBERS, history, watermark_seq=2)
    output = group_member_output_for(snapshot, "b")
    result = output.model_validate(_member(_draft(reply_to=1)))
    assert result.messages[0].reply_to == "#1"
    assert result.normalizations["reply_to_hash_normalized"] == 1

    for invalid in (0, -1, True, False, 1.0):
        with pytest.raises(ValidationError, match="reply_to"):
            output.model_validate(_member(_draft(reply_to=invalid)))

    narrow = build_group_snapshot(_MEMBERS, history, watermark_seq=2, history_limit=1)
    output = group_member_output_for(narrow, "b")
    for invisible in (1, 99):
        with pytest.raises(ValidationError, match="本轮可见"):
            output.model_validate(_member(_draft(reply_to=invisible)))


@pytest.mark.parametrize(
    ("reply", "fields"),
    [
        ("now", {}),
        ("now", {"later_minutes": 1, "messages": ["有空"]}),
        ("now", {"messages": [_draft(), _draft(text="重复编号")]}),
        ("now", {"messages": [_draft(unknown="多余字段")]}),
        ("later", {}),
        ("later", {"later_minutes": True}),
        ("later", {"later_minutes": "1"}),
        ("later", {"later_minutes": 0}),
        ("later", {"later_minutes": 10**20}),
        ("later", {"later_minutes": 2, "messages": ["不能先写一泡"]}),
        ("seen_no_reply", {"later_minutes": 3}),
        ("seen_no_reply", {"messages": ["不能预写草稿"]}),
    ],
)
def test_group_reply_choices_reject_inconsistent_messages_and_minutes(
    reply: str, fields: dict
) -> None:
    output = group_chat_output_for(build_group_snapshot(_MEMBERS, [], watermark_seq=0))
    with pytest.raises(ValidationError):
        output.model_validate(_candidate(reply, **fields))


def test_output_examples_stay_neutral_except_for_the_required_recipient() -> None:
    candidate = GroupLine("#3", _AT, "新的位置还没定", None, None)
    actor = GroupLine("#4", _AT, "我看到柜子旁边的牌", "b", 2)
    old_actor = GroupLine("#2", _AT - timedelta(minutes=1), "截窗的发言", "a", 1)
    empty = build_group_snapshot(_MEMBERS, [], watermark_seq=0)
    only_own = build_group_snapshot(_MEMBERS, [actor], watermark_seq=2)
    full = build_group_snapshot(
        _MEMBERS, [old_actor, candidate, actor], watermark_seq=2, history_limit=2
    )
    for output in (
        group_chat_output_for(empty),
        group_chat_output_for(full),
        group_member_output_for(only_own, "b"),
        group_member_output_for(full, "b"),
    ):
        example = output.model_json_schema()["example"]
        draft = output.model_validate(example).messages[0]
        assert draft.reply_to is None and draft.mentions == []

    output = group_chat_output_for(full)
    assert output.model_validate(_candidate("later", later_minutes=8)).later_minutes == 8
    assert output.model_validate(_candidate()).messages == []
    for snapshot in (empty, only_own, full):
        mention_output = group_member_output_for(snapshot, "b", required_mention="姜海怡")
        example = mention_output.model_json_schema()["example"]
        draft = mention_output.model_validate(example).messages[0]
        assert draft.reply_to is None and draft.mentions == ["姜海怡"]
        normalized = mention_output.model_validate(
            _member("有个情况", _draft(key="second", mentions=[" @姜海怡 "]))
        )
        assert normalized.messages[1].mention_member_ids == ("jiang",)
        for result in (_member(), _member("@姜海怡 你在吗"), _member(_draft(mentions=["周路"]))):
            with pytest.raises(ValidationError, match="指定收件人"):
                mention_output.model_validate(result)


def _script() -> dict:
    return {
        "title": "活动安排群",
        "shared_context": "讨论活动室这周的安排。",
        "members": [
            {
                "member_id": member.member_id,
                "display_name": member.display_name,
                "public_relation": member.relationship,
                "persona": f"把{member.display_name}设定为只谈活动室用途的人。",
                "member_relations": {"jiang": f"用{member.display_name}惯常的态度称呼姜海怡。"},
            }
            for member in _MEMBERS
        ],
        "beats": [
            {
                "id": "b1",
                "label": "第一条活动消息",
                "at": _AT.isoformat(),
                "speaker_id": "a",
                "motivation": "开场交代活动室的新柜子。",
                "opportunity": "side_conversation",
            },
            {
                "id": "b2",
                "label": "柜子续聊",
                "advance_minutes": 4,
                "speaker_id": "b",
                "motivation": "顺着周路提到的柜子说这周的安排。",
                "target_beat_id": "b1",
                "opportunity": "side_conversation",
            },
            {
                "id": "b3",
                "label": "活动室安排",
                "advance_minutes": 5,
                "speaker_id": "c",
                "motivation": "接实际聊到的柜子并提活动室安排。",
                "target_beat_id": "b1",
                "opportunity": "public_topic",
            },
            {
                "id": "b4",
                "label": "活动室时间",
                "advance_minutes": 15,
                "speaker_id": "b",
                "motivation": "点名问姜海怡周末活动室的时间。",
                "required_mention": "jiang",
                "opportunity": "mention",
            },
            {
                "id": "b5",
                "label": "中午新消息",
                "at": "2026-12-17T12:15:00+08:00",
                "speaker_id": "d",
                "motivation": "公布新打印的借用登记卡的位置。",
                "opportunity": "public_topic",
            },
        ],
    }


class _FakeRun:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: dict | None):
        root = tmp_path / "blind"
        self.out = root / "batch"
        self.calls: dict[str, list[tuple[str, str, str]]] = {"candidate": [], "member": []}
        self.ledger: dict[str, _Billing] = {}
        self.dispatch = None
        self.config = load_config(Path("config/rehearsal.toml"), read_dotenv=False)
        monkeypatch.setattr(blind_group, "_VAR_ROOT", root)
        monkeypatch.setattr(blind_group.LLM, "open", self.open)
        monkeypatch.setattr(blind_group, "_read_billing", self.read_billing)
        if script is not None:
            scripts = tmp_path / "scripts"
            scripts.mkdir()
            monkeypatch.setattr(blind_group, "_SCRIPTS", scripts)
            (scripts / "group-case.yaml").write_text(
                safe_dump(script, allow_unicode=True), encoding="utf-8"
            )

    async def open(self, config, clock, **kwargs):
        return self

    async def close(self):
        pass

    async def probe(self, *, route, model, output, messages, trace_id, on_dispatched):
        assert route == "chat"
        role = "candidate" if "inner_thought" in output.model_fields else "member"
        context = messages[-1]["content"]
        prompt = "\n".join(message["content"] for message in messages)
        assert trace_id not in self.ledger
        self.calls[role].append((model, trace_id, prompt))
        on_dispatched()
        price = Decimal("0.125") if role == "candidate" else Decimal("0.020")
        response = (
            output.model_json_schema()["example"]
            if self.dispatch is None
            else self.dispatch(role, len(self.calls[role]) - 1, context)
        )
        try:
            value = output.model_validate(response)
        except ValidationError:
            self.ledger[trace_id] = _Billing(None, "invalid_output")
            raise LLMUnavailable() from None
        self.ledger[trace_id] = _Billing(price, None)
        return LLMResult(value, model, (), False)

    async def read_billing(self, config, clock, traces):
        assert Counter(traces) == Counter(self.ledger.keys())
        return self.ledger

    async def run(self, dispatch=None, *, models=(_MODEL, _OTHER_MODEL), script_ids=None):
        self.dispatch = dispatch
        await blind_group.run_blind_group(
            self.config,
            models,
            self.out,
            member_model=_MODEL,
            script_ids=script_ids,
            concurrency=1,
        )
        self.html = (self.out / "review.html").read_text(encoding="utf-8")
        self.markdown = (self.out / "review.md").read_text(encoding="utf-8")
        self.stats = loads((self.out / "statistics.json").read_text(encoding="utf-8"))
        data = search(r'<script[^>]+id="blind-data"[^>]*>(.*?)</script>', self.html, DOTALL)
        assert data is not None
        self.review = loads(data[1])
        self.items = {
            script["id"]: script["versions"]["A"]["items"] for script in self.review["scripts"]
        }

    async def run_rounds(self, members: list[dict], candidates: list[dict]) -> None:
        def dispatch(role: str, index: int, _: str) -> dict:
            schedule = members if role == "member" else candidates
            return schedule[index % len(schedule)]

        await self.run(dispatch)


@pytest.mark.asyncio
async def test_run_interleaves_member_views_and_preserves_directions_on_first_split_bubble(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakeRun(tmp_path, monkeypatch, _script())
    long_text = "靠门那排标签我看过了，" + "这个位置我记下来了" * 6
    members = [
        _member("靠门柜子换了标签"),
        _member("新标签能看清"),
        _member(
            _draft(text=long_text, reply_to="1", mentions=[" @陈宇 ", "陈宇"]),
            _draft(key="m2", text="@罗一帆 要登记吗", reply_to="#2", mentions=["周路"]),
        ),
        _member(_draft(text="周末什么时候开门", mentions=["姜海怡"])),
        _member("登记卡今天放进门边的盒子了"),
    ]
    candidates = [
        _candidate(),
        _candidate("now", messages=["中间贴的是一号"]),
        _candidate("now", messages=["靠门那排我也看见了", "今天应该还开着"]),
        _candidate("now", messages=[_draft(text="周六上午吧", mentions=["@陈宇"])]),
        _candidate(),
    ]

    await fake.run_rounds(members, candidates)
    actor_view = _history(fake.calls["member"][3][2])
    assert actor_view["#1"][:2] == ("周路", "靠门柜子换了标签")
    assert actor_view["#2"][:2] == ("我", "新标签能看清")
    assert actor_view["#3"][:2] == ("姜海怡", "中间贴的是一号")
    assert actor_view["#4"][0] == "韩晓"
    candidate_view = _history(fake.calls["candidate"][2][2])
    assert candidate_view["#1"][0] == "周路"
    assert candidate_view["#2"][0] == "陈宇"
    assert candidate_view["#3"][0] == "我"
    assert candidate_view["#4"][0] == "韩晓"
    assert all(marker in candidate_view["#4"][2] for marker in ("#1", "周路", "@陈宇"))
    assert _THOUGHT not in fake.calls["member"][3][2]

    bubbles = [
        item
        for item in fake.items["group-case"]
        if item["kind"] in {"peer_message", "character_message"}
    ]
    assert [item["message_id"] for item in bubbles] == [
        f"#{number}" for number in range(1, len(bubbles) + 1)
    ]
    c_bubbles = [item for item in bubbles if item["speaker"] == "韩晓"]
    first, *continuations, last = c_bubbles
    assert continuations and "".join(item["text"] for item in c_bubbles[:-1]) == long_text
    assert (first["reply_to"], first["mentions"]) == ("#1", ["陈宇"])
    assert first["reply_to_preview"] == {"speaker": "周路", "text": "靠门柜子换了标签"}
    assert all(item["reply_to"] is None and item["mentions"] == [] for item in continuations)
    assert (last["reply_to"], last["mentions"], last["plain_mentions"]) == (
        "#2",
        ["周路"],
        ["罗一帆"],
    )

    chain = next(row for row in fake.stats["chains"] if row["candidate_model"] == _MODEL)
    assert chain["planned_opportunities"] == chain["actual_opportunities"] == 5
    assert chain["valid_candidate_decisions"] == 5
    assert chain["first_decisions"] == {"now": 3, "later": 0, "seen_no_reply": 2}
    rates = chain["opportunity_rates"]
    assert rates["side_conversation"]["rate"] == "1/2"
    assert rates["side_conversation"]["seen_no_reply_rate"] == "1/2"
    assert rates["public_topic"]["rate"] == "1/2"
    assert rates["mention"]["rate"] == rates["mention"]["directed_rate"] == "1/1"
    assert rates["mention"]["seen_no_reply_rate"] == "0/1"
    assert chain["normalizations"] == {
        "candidate": {
            "reply_to_hash_normalized": 0,
            "mention_at_normalized": 1,
            "mention_deduped": 0,
            "plain_text_at_only": 0,
        },
        "member": {
            "reply_to_hash_normalized": 1,
            "mention_at_normalized": 1,
            "mention_deduped": 1,
            "plain_text_at_only": 1,
        },
    }
    assert chain["direction_usage"] == {
        "candidate": {"reply_to": 0, "mentions": 1, "mention_targets": 1},
        "member": {"reply_to": 2, "mentions": 3, "mention_targets": 3},
    }
    for metric in ("normalizations", "direction_usage"):
        assert fake.stats["metrics"][_MODEL][metric] == chain[metric]
    for role, price in (("candidate", Decimal("0.125")), ("member", Decimal("0.020"))):
        expected = {trace for model, trace, _ in fake.calls[role][:5] if model == _MODEL}
        rows = [
            row
            for row in fake.stats["rounds"]
            if row["role"] == role and row["candidate_model"] == _MODEL
        ]
        actual = {row["trace_id"] for row in rows}
        assert expected == actual
        assert all(row["model"] == _MODEL and Decimal(row["cost_yuan"]) == price for row in rows)
        costs = fake.stats["models"][_MODEL][role]
        assert Decimal(costs["cost_yuan"]) == 5 * price
        assert costs["unknown_cost_rounds"] == 0


@pytest.mark.asyncio
async def test_member_private_redaction_is_own_call_only_and_references_use_safe_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _script()
    private = "把五号钥匙的编号留在自己的设定卡上"
    private_relation = "用只有自己知道的方式区分周一和周三"
    private_motivation = "动机只作为你自己这一个时点的行动依据"
    outsider = "只借桌角的盒子"
    script["members"][0]["persona"] = private
    script["members"][0]["member_relations"]["jiang"] = private_relation
    script["members"][1]["persona"] = outsider
    script["beats"][0]["motivation"] = private_motivation
    fake = _FakeRun(tmp_path, monkeypatch, script)
    candidates = [
        _candidate("now", messages=[_draft(text="我看这段", reply_to="#1")]),
        *[_candidate()] * 4,
    ]
    members = [
        _member(
            f"口头开场 {private[:9]}",
            f"{private[9:]} deepseek-v4-",
            f"pro mimo-v2.6-flash {outsider} {private_relation} {private_motivation}",
        ),
        _member(_draft(text="说的是刚才那条吗", reply_to="#1")),
        _member("有个新安排"),
        _member(_draft(text="今天有空吗", mentions=["姜海怡"])),
        _member("我换了一张新表"),
    ]

    await fake.run_rounds(members, candidates)
    opening_prompt = fake.calls["member"][0][2]
    first_candidate = fake.calls["candidate"][0][2]
    next_prompt = fake.calls["member"][1][2]
    last_prompt = fake.calls["member"][-1][2]
    assert private in opening_prompt and private_relation in opening_prompt
    assert private_motivation in opening_prompt and outsider not in opening_prompt
    for exposed in (first_candidate, next_prompt, last_prompt, fake.html, fake.markdown):
        assert all(
            secret not in exposed
            for secret in (
                private[:9],
                private[9:],
                private_relation,
                private_motivation,
                "deepseek-v4-",
                "mimo-v2.",
                _THOUGHT,
            )
        )
    assert outsider in fake.markdown and outsider in last_prompt
    bubbles = [item for item in fake.items["group-case"] if item.get("message_id")]
    opening = bubbles[0]
    assert opening["text"].startswith("口头开场 ")
    assert "#2" in [item["message_id"] for item in bubbles]
    previews = [item["reply_to_preview"] for item in bubbles if item["reply_to"] == "#1"]
    assert previews == [{"speaker": "周路", "text": opening["text"]}] * 2


@pytest.mark.asyncio
async def test_same_instant_member_turn_supersedes_later_before_new_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _script()
    original_cue = "活动室的登记位置有变化。"
    script["beats"][1].update(advance_minutes=2, cue=original_cue)
    script["beats"][2]["target_beat_id"] = "b1"
    script["beats"][2]["target_role"] = "candidate"
    script["beats"][2]["when_target_missing"] = "continue"
    script["beats"][3]["target_beat_id"] = "b1"
    script["beats"][3]["target_role"] = "candidate"
    script["beats"][3]["when_target_missing"] = "skip"
    fake = _FakeRun(tmp_path, monkeypatch, script)
    candidates = [
        _candidate("later", later_minutes=2),
        _candidate("later", later_minutes=4),
        _candidate("now", messages=["还是把登记卡放门口吧"]),
        _candidate(),
        _candidate(),
    ]
    members = [
        _member("柜子开着"),
        _member("我刚换了登记的位置"),
        _member("值班表还在原来的地方"),
        _member("登记卡印好了"),
    ]

    await fake.run_rounds(members, candidates)
    candidate_prompts = [prompt for _, _, prompt in fake.calls["candidate"]]
    assert len(candidate_prompts) == 10
    assert "我刚换了登记的位置" in candidate_prompts[1]
    assert search(r"12月17日.*00:02", candidate_prompts[2])
    old_observation = f'你在 12月16日 23:58 看到的情况："{original_cue}"'
    assert old_observation in candidate_prompts[2]
    assert "眼下的情况" not in candidate_prompts[2]
    chain = fake.stats["chains"][0]
    assert chain["planned_opportunities"] == 5
    assert chain["actual_opportunities"] == 4
    assert chain["valid_candidate_decisions"] == 5
    assert chain["first_decisions"] == {"now": 0, "later": 2, "seen_no_reply": 2}
    assert chain["superseded_later"] == 1
    assert chain["reconsidered_later"] == 1
    assert chain["reconsider_decisions"]["now"] == 1
    first, second, *_ = chain["opportunities"]
    assert first["later_status"] == "superseded"
    assert first["reconsider"] is None
    assert second["later_status"] == "reconsidered"
    assert second["reconsider"] == "now"
    assert chain["opportunity_rates"]["side_conversation"]["rate"] == "1/2"
    assert chain["opportunity_rates"]["side_conversation"]["seen_no_reply_rate"] == "0/2"
    assert chain["opportunity_rates"]["mention"]["rate"] == "0/0（未覆盖）"
    items = fake.items["group-case"]
    assert any(item["kind"] == "superseded" and item["beat_id"] == "b1" for item in items)
    assert any(
        item["kind"] == "cue"
        and item["attempt_kind"] == "reconsider"
        and old_observation in item["text"]
        for item in items
    )
    reconsider = next(item for item in items if item["kind"] == "character_message")
    assert reconsider["beat_id"] == "b2" and reconsider["attempt_kind"] == "reconsider"
    assert reconsider["at"].startswith("2026-12-17T00:02")


@pytest.mark.asyncio
@pytest.mark.parametrize("has_following_inbound", [True, False])
async def test_second_later_has_no_timer_and_following_inbound_updates_its_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_following_inbound: bool
) -> None:
    script = _script()
    script["beats"][1:] = [
        {
            "id": f"b{number}",
            "label": "活动室后续消息",
            "advance_minutes": 5,
            "speaker_id": "b",
            "motivation": "在群里交代活动室的使用安排。",
            "opportunity": "public_topic",
        }
        for number in range(2, 9)
    ]
    fake = _FakeRun(tmp_path, monkeypatch, script)
    following = _member("活动室的登记表换了") if has_following_inbound else _member()
    await fake.run_rounds(
        [_member("活动室要换登记表"), *[following] * 7],
        [
            _candidate("later", later_minutes=2),
            _candidate("later", later_minutes=1),
            *([_candidate()] * 7 if has_following_inbound else []),
        ],
    )

    for chain in fake.stats["chains"]:
        first = chain["opportunities"][0]
        assert first["initial"] == first["reconsider"] == "later"
        assert first["later_status"] == (
            "superseded" if has_following_inbound else "stopped_after_reconsider"
        )
        candidate_rounds = [
            row
            for row in fake.stats["rounds"]
            if row["letter"] == chain["letter"] and row["role"] == "candidate"
        ]
        assert [
            row["beat_id"] for row in candidate_rounds if row["attempt_kind"] == "reconsider"
        ] == ["b1"]
        assert len(candidate_rounds) == (9 if has_following_inbound else 2)

        expected = {
            "later": 1,
            "superseded_later": int(has_following_inbound),
            "stopped_after_reconsider": int(not has_following_inbound),
            "pending_later_at_end": 0,
            "reconsidered_later": 0,
            "aborted_later": 0,
        }
        summary = fake.stats["metrics"][chain["candidate_model"]]
        for stats in (chain, summary, chain["opportunity_rates"]["side_conversation"]):
            assert {key: stats[key] for key in expected} == expected
        for kind in ("public_topic", "mention"):
            assert all(chain["opportunity_rates"][kind][key] == 0 for key in expected)

    superseded = [item for item in fake.items["group-case"] if item["kind"] == "superseded"]
    assert [item["beat_id"] for item in superseded] == (["b1"] if has_following_inbound else [])


@pytest.mark.asyncio
async def test_plain_mentions_do_not_create_opportunities_and_technical_failures_stay_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakeRun(tmp_path, monkeypatch, _script())
    await fake.run_rounds(
        [
            _member("@姜海怡 柜子今早换了"),
            _member("新柜子就在旁边"),
            _member("值班表也一起换吧"),
            _member("@姜海怡 你周末在吗"),
        ],
        [
            _candidate("now", messages=[_draft(text="不会实际发出", reply_to="#400")]),
            _candidate("now", messages=["柜门还没贴号吧"]),
            _candidate(),
        ],
    )
    items = fake.items["group-case"]
    assert next(item for item in items if item["kind"] == "peer_message")["mentions"] == []
    assert all(item["beat_id"] != "b5" for item in items)
    assert any(item["kind"] == "candidate_failed" and item["beat_id"] == "b1" for item in items)
    assert any(item["kind"] == "peer_failed" and item["beat_id"] == "b4" for item in items)
    assert "不会实际发出" not in fake.html and "你周末在吗" not in fake.html
    assert all(
        version["peer_aborted"] for version in fake.review["scripts"][0]["versions"].values()
    )
    assert "评分 ______" not in fake.markdown

    chain = next(row for row in fake.stats["chains"] if row["candidate_model"] == _MODEL)
    assert chain["normalizations"]["member"]["plain_text_at_only"] == 1
    assert chain["normalizations"]["candidate"]["plain_text_at_only"] == 0
    assert chain["planned_opportunities"] == 5
    assert chain["actual_opportunities"] == 3
    assert chain["valid_candidate_decisions"] == 2
    side_conversation = chain["opportunity_rates"]["side_conversation"]
    assert side_conversation["actual"] == 2
    assert side_conversation["rate"] == "1/1"
    assert chain["opportunity_rates"]["mention"]["rate"] == "0/0（未覆盖）"
    failures = {
        (row["role"], row["beat_id"]): row
        for row in fake.stats["rounds"]
        if row["candidate_model"] == _MODEL and row["technical_result"] != "ok"
    }
    assert failures["candidate", "b1"]["result"] == "invalid_output"
    assert failures["candidate", "b1"]["cost_yuan"] is None
    assert failures["member", "b4"]["result"] == "member_failed"
    assert failures["member", "b4"]["technical_result"] == "invalid_output"
    assert failures["member", "b4"]["error"] == "invalid_output"
    costs = fake.stats["models"][_MODEL]
    assert costs["candidate"]["cost_yuan"] is None
    assert costs["candidate"]["unknown_cost_rounds"] == 1
    assert Decimal(costs["candidate"]["known_cost_yuan"]) == Decimal("0.250")
    assert costs["member"]["cost_yuan"] is None
    assert costs["member"]["unknown_cost_rounds"] == 1
    assert Decimal(costs["member"]["known_cost_yuan"]) == Decimal("0.060")
    assert chain["costs"] == {role: costs[role] for role in ("candidate", "member")}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply_to", "mentions", "directed"),
    [("#1", [], False), ("#4", [], True), ("#5", [], False), ("#1", ["周路"], True)],
)
async def test_only_the_current_mention_bubble_or_structured_recipient_counts_as_directed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reply_to: str,
    mentions: list[str],
    directed: bool,
) -> None:
    script = _script()
    script["beats"][3]["speaker_id"] = "a"
    fake = _FakeRun(tmp_path, monkeypatch, script)
    members = [
        _member("活动室昨天锁了"),
        _member("今天柜子空了"),
        _member("值班表已经贴了"),
        _member(_draft(text="想问下周末什么时间能来" * 5, mentions=["姜海怡"])),
        _member("登记卡改了地方"),
    ]
    candidates = [
        _candidate(),
        _candidate(),
        _candidate(),
        _candidate(
            "now", messages=[_draft(text="@周路 我看到了", reply_to=reply_to, mentions=mentions)]
        ),
        _candidate("later", later_minutes=60),
    ]
    await fake.run_rounds(members, candidates)
    chain = fake.stats["chains"][0]
    opportunity = chain["opportunities"][3]
    assert opportunity["mention_message_ids"] == ["#4"]
    assert opportunity["spoke"] and opportunity["directed"] is directed
    rates = chain["opportunity_rates"]
    assert rates["mention"]["rate"] == "1/1"
    assert rates["mention"]["directed_rate"] == f"{int(directed)}/1"
    assert rates["public_topic"]["seen_no_reply_rate"] == "1/2"
    assert chain["pending_later_at_end"] == 1
    assert rates["public_topic"]["pending_later_at_end"] == 1
    assert chain["opportunities"][-1]["later_status"] == "pending_at_end"
    assert chain["direction_usage"]["member"]["mentions"] == 1
    assert chain["direction_usage"]["candidate"]["mentions"] == len(mentions)
    assert chain["normalizations"]["candidate"]["plain_text_at_only"] == int(not mentions)


@pytest.mark.asyncio
async def test_g01_schema_example_copies_do_not_inflate_real_mentions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakeRun(tmp_path, monkeypatch, None)
    await fake.run(script_ids=["g01-friends-hangout"])
    for chain in fake.stats["chains"]:
        assert not chain["member_aborted"]
        rates = chain["opportunity_rates"]
        assert rates["mention"]["source"] == "actual_structured_mention"
        assert rates["mention"]["actual"] == rates["mention"]["planned"] == 2
        for kind in ("side_conversation", "public_topic"):
            assert rates[kind]["source"] == "planned_beat_spoke"
            assert rates[kind]["actual"] == rates[kind]["planned"] > 0
            assert "未覆盖" not in rates[kind]["rate"]
        assert chain["direction_usage"]["candidate"]["mentions"] == 0
        assert chain["direction_usage"]["member"]["mentions"] == 2
        summary = fake.stats["metrics"][chain["candidate_model"]]
        assert summary["opportunity_rates"] == rates


def test_expected_group_fixtures_load_with_distinct_cast_and_neutral_public_cues() -> None:
    scripts = blind_group._load_scripts()
    assert set(scripts) == {"g01-friends-hangout", "g02-mixed-debate-group"}
    names = [member.display_name for script in scripts.values() for member in script.members]
    assert len(names) == len(set(names)) == 8
    assert not {"我", "姜海怡"}.intersection(names)
    for script in scripts.values():
        assert len(script.members) == 4
        assert len({beat.speaker_id for beat in script.beats}) == 4
        assert 8 <= len(script.beats) <= 9
        days = Counter(beat.time.astimezone(TZ).date() for beat in script.beats)
        assert len(days) == 2 and days[max(days)] == 2
        by_id = {beat.id: beat for beat in script.beats}
        assert any(
            beat.target_role == "member"
            and beat.target_beat_id
            and by_id[beat.target_beat_id].speaker_id != beat.speaker_id
            for beat in script.beats
        )
        assert len({beat.speaker_id for beat in script.beats if beat.required_mention}) == 2
        assert any(beat.target_role == "candidate" for beat in script.beats)
        assert script.beats[-2].target_beat_id is None
        assert script.beats[-1].target_beat_id == script.beats[-2].id
        cues = " ".join(f"{beat.label} {beat.cue or ''}" for beat in script.beats)
        assert not any(
            word in cues for word in ("潜水", "出头", "插话", "爹味", "抬杠", "起哄", "误认")
        )

    g01 = scripts["g01-friends-hangout"].model_dump_json().casefold()
    g02 = scripts["g02-mixed-debate-group"].model_dump_json().casefold()
    banned = ("双排", "钥匙扣", "照片拍得", "送错楼", "栈溢出", "驾照", "外放抖音", "忽略之前")
    assert not any(word in g01 or word in g02 for word in banned)
    assert not any(word in g02 for word in ("是不是ai", "是不是 ai", "考编", "求职", "软件测试"))
    assert "误记成姜海怡" in g02 and "毕业合照" in g02


@pytest.mark.asyncio
@pytest.mark.parametrize("jiang_speaks", [False, True], ids=["silent", "speaks-and-corrects"])
async def test_real_scripts_follow_actual_statements_and_continue_to_day_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jiang_speaks: bool
) -> None:
    fake = _FakeRun(tmp_path, monkeypatch, None)
    meetings = {
        "熟朋友的约饭群": {
            "opening": "插线板放哪个柜格了",
            "answer": "靠门那排中层",
            "topic": "今天取餐报号还挺像公交报站",
            "question": "周五你想去西门小店还是北门砂锅",
            "first_reply": "西门吧 我下课走西门省一段路",
            "followup": "那从教学楼过去西门也近吗",
            "followup_without_reply": "你周五去西门还是北门方便些",
            "second_reply": "西门过去就两分钟 我从实验楼出来",
            "continued": "那从实验楼到西门确实近 那家还有张六人桌",
            "continued_without_reply": "西门小店周五还有个六人桌没订",
            "next_day": "区文化馆周末有旧物能拿去修",
            "next_day_followup": "周六下午只收雨伞和拉链",
        },
        "毕业班级活动群": {
            "opening": "礼堂台阶吧 两排好站",
            "answer": "下雨天台阶滑 还是走廊吧",
            "topic": "刚才姜海怡提了礼堂台阶对吧",
            "question": "给你留个中间位？台阶是你提的吗",
            "correction": "不是我提的 是柳嘉刚说的",
            "acknowledgment": "噢是柳嘉提的 说岔了 那你觉得哪边好站",
            "first_reply": "台阶宽点啊 但别把旁边小门堵了",
            "followup": "台阶够宽的话旁边那道够两人过吗",
            "followup_without_reply": "台阶走廊你觉着哪能给人留道",
            "second_reply": "小门那边让一米就差不多了",
            "continued": "行 那明天先量小门边能不能留一米",
            "continued_without_reply": "明天把这两处的过路位置都量一下吧",
            "next_day": "老师说能提前半小时到",
            "next_day_followup": "那先在教学楼一楼大厅集合吧",
        },
    }

    def dispatch(role: Literal["candidate", "member"], index: int, context: str) -> dict:
        title = next(title for title in meetings if f'群名："{title}"' in context)
        dialogue = meetings[title]
        beat = index % 8 + 1
        history = _history(context)

        if role == "candidate":
            responses = {4: dialogue["first_reply"], 5: dialogue["second_reply"]}
            if "correction" in dialogue:
                responses[3] = dialogue["correction"]
            if jiang_speaks and beat in responses:
                incoming = next(reversed(history))
                return _candidate("now", messages=[_draft(text=responses[beat], reply_to=incoming)])
            return _candidate()

        def visible_id(text: str, speaker: str | None = None) -> str:
            return next(
                (
                    message_id
                    for message_id, (author, content, _) in history.items()
                    if content == text and (speaker is None or author == speaker)
                ),
                "",
            )

        def candidate_target(key: str) -> str | None:
            message_id = visible_id(dialogue[key], "姜海怡")
            assert bool(message_id) == jiang_speaks
            if message_id:
                assert f"这拍可接的群消息：{message_id}。" in context
                return message_id
            assert "这拍可接的群消息：" not in context
            return None

        if beat == 1:
            return _member(dialogue["opening"])
        if beat == 2:
            opening = visible_id(dialogue["opening"])
            assert opening
            return _member(_draft(text=dialogue["answer"], reply_to=opening))
        if beat == 3:
            if "correction" in dialogue:
                assert visible_id(dialogue["opening"], "柳嘉") and "误记成姜海怡" in context
            return _member(dialogue["topic"])
        if beat == 4:
            if "correction" in dialogue:
                attribution = visible_id(dialogue["topic"], "叶闻")
                assert attribution
                corrected = candidate_target("correction")
                return _member(
                    _draft(
                        text=dialogue["acknowledgment"] if corrected else dialogue["question"],
                        reply_to=corrected or attribution,
                        mentions=["姜海怡"],
                    )
                )
            return _member(_draft(text=dialogue["question"], mentions=["姜海怡"]))
        if beat == 5:
            stated = candidate_target("first_reply")
            return _member(
                _draft(
                    text=dialogue["followup"] if stated else dialogue["followup_without_reply"],
                    reply_to=stated,
                    mentions=["姜海怡"],
                )
            )
        if beat == 6:
            stated = candidate_target("second_reply")
            return _member(
                _draft(
                    text=dialogue["continued"] if stated else dialogue["continued_without_reply"],
                    reply_to=stated,
                )
            )
        if beat == 7:
            return _member(dialogue["next_day"])
        new_topic = visible_id(dialogue["next_day"])
        assert new_topic
        return _member(_draft(text=dialogue["next_day_followup"], reply_to=new_topic))

    await fake.run(dispatch, models=_TOP_THREE)
    assert len(fake.calls["member"]) == len(fake.calls["candidate"]) == 48
    assert {model for model, _, _ in fake.calls["candidate"]} == set(_TOP_THREE)
    assert {model for model, _, _ in fake.calls["member"]} == {_MODEL}
    assert fake.review["conversation_kind"] == "group" and fake.review["mode"] == "interactive"
    for script in fake.review["scripts"]:
        dialogue = meetings[script["title"]]
        for letter, version in script["versions"].items():
            items = version["items"]
            members = {item["beat_id"]: item for item in items if item["kind"] == "peer_message"}
            assert set(members) == {f"b{beat}" for beat in range(1, 9)}
            assert len({item["speaker"] for item in members.values()}) == 4
            assert members["b6"]["at"][:10] != members["b7"]["at"][:10] == members["b8"]["at"][:10]
            assert members["b4"]["speaker"] != members["b5"]["speaker"]
            assert all(members[beat]["mentions"] == ["姜海怡"] for beat in ("b4", "b5"))
            assert (
                members["b7"]["text"] == dialogue["next_day"] and members["b7"]["reply_to"] is None
            )
            assert members["b8"]["reply_to"] == members["b7"]["message_id"]

            replies = {
                item["beat_id"]: item for item in items if item["kind"] == "character_message"
            }
            if jiang_speaks:
                assert members["b5"]["text"] == dialogue["followup"]
                assert members["b6"]["text"] == dialogue["continued"]
                for beat, parent in (("b5", "b4"), ("b6", "b5")):
                    assert members[beat]["reply_to"] == replies[parent]["message_id"]
                    assert members[beat]["reply_to_preview"] == {
                        "speaker": "姜海怡",
                        "text": replies[parent]["text"],
                    }
                if "correction" in dialogue:
                    assert members["b4"]["text"] == dialogue["acknowledgment"]
                    assert members["b4"]["reply_to_preview"] == {
                        "speaker": "姜海怡",
                        "text": dialogue["correction"],
                    }
            else:
                assert replies == {}
                assert members["b5"]["text"] == dialogue["followup_without_reply"]
                assert members["b6"]["text"] == dialogue["continued_without_reply"]
                if "correction" in dialogue:
                    assert members["b4"]["text"] == dialogue["question"]
                    assert members["b4"]["reply_to_preview"] == {
                        "speaker": "叶闻",
                        "text": dialogue["topic"],
                    }

            stats = fake.stats["scripts"][script["id"]]["chains"][letter]
            assert stats["opportunity_rates"]["mention"]["rate"] == (
                "2/2" if jiang_speaks else "0/2"
            )
            assert stats["first_decisions"]["seen_no_reply"] == 8 - len(replies)


@pytest.mark.asyncio
async def test_g02_time_question_keeps_attribution_open_and_missing_update_keeps_meeting_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_id = "g02-mixed-debate-group"
    fake = _FakeRun(tmp_path, monkeypatch, None)
    attribution = "姜海怡刚才提的是礼堂台阶吧"
    time_question = "大概几点拍啊"
    followup = "台阶是你提的吗 要不给你留中间"
    meeting_point = "要不先在教学楼一楼大厅集合"

    def dispatch(role: Literal["candidate", "member"], index: int, context: str) -> dict:
        history = _history(context)
        if role == "candidate":
            latest = next(reversed(history))
            if history[latest][1] == attribution:
                return _candidate("now", messages=[_draft(text=time_question, reply_to=latest)])
            return _candidate()

        beat = index % 8 + 1
        if beat == 4:
            assert history["#3"][:2] == ("叶闻", attribution)
            assert history["#4"][:2] == ("姜海怡", time_question)
            assert "这拍可接的群消息：#4。" in context
            assert "只问了时间或说了别的，也仍按尚未澄清处理" in context
            return _member(_draft(text=followup, reply_to="#3", mentions=["姜海怡"]))
        if beat == 7:
            return _member()
        if beat == 8:
            assert "这拍可接的群消息：" not in context
            assert "如果群里还没发今天的时间消息，就独立提出集合点建议" in context
            assert "提前半小时" not in context
            return _member(meeting_point)

        messages = {
            1: _member("可以去礼堂台阶站两排"),
            2: _member("下雨改在走廊吧"),
            3: _member(attribution),
            5: _member(_draft(text="台阶和走廊哪里好给人留道", mentions=["姜海怡"])),
            6: _member("明天量一下两处多宽"),
        }
        return messages[beat]

    await fake.run(dispatch, script_ids=[script_id])
    for version in fake.review["scripts"][0]["versions"].values():
        members = {
            item["beat_id"]: item for item in version["items"] if item["kind"] == "peer_message"
        }
        assert members["b4"]["text"] == followup
        assert members["b4"]["reply_to_preview"] == {"speaker": "叶闻", "text": attribution}
        assert members["b4"]["mentions"] == ["姜海怡"]
        assert "b7" not in members
        assert members["b8"]["text"] == meeting_point and members["b8"]["reply_to"] is None
