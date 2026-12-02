from asyncio import CancelledError
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from json import dumps, loads
from pathlib import Path
from re import fullmatch, search
from typing import Literal

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner
from yaml import safe_load

from human.cli import main as cli
from human.config import Config, load_config
from human.core.clock import TZ, ClockEvent, RealClock, TaskCancelled, TaskHandle
from human.core.errors import BudgetExceeded, ConfigError, LLMUnavailable
from human.expression.chat import split_messages
from human.llm.service import LLMResult
from human.mind.chat import MAX_MESSAGE_LENGTH, ChatLine, ChatOutput
from human.runtime import blind_interactive as interactive
from human.runtime.blind import _Billing

PEER = "deepseek-v4-pro"
MODELS = (PEER, "deepseek-v4.1-flash")
ALTERNATE_PEER = "deepseek-v4-flash"
SCRIPT_ID = "branching"
CANDIDATE_RELATION = "她一个人的暗恋心事"
PEER_RELATION = "普通选修课同学"
PEER_PERSONA = "对手专用性格卡"
SHARED_CONTEXT = "同选课群已经发过勘误"
REPLY_SITUATION = "实验收台才掏出手机"
INITIATE_SITUATION = "独立缘由：想问课程表怎么改"
PRIVATE_THOUGHT = "只放在心里的一句话"
UNSENT_DRAFT = "这是没有发出去的草稿"
CANDIDATE_HISTORY_HEADER = (
    "以下是已经看到的私聊记录。标为「我」的是你（姜海怡）发的，标为「对方」的是和你聊天的人发的。"
)
PEER_HISTORY_HEADER = (
    "以下是本段实际发出的私聊记录。标为「我」的是你自己发的，标为「姜海怡」的是和你聊天的人发的。"
)
_HISTORY_DAYS = r"[1-9][0-9]* 天"
_HISTORY_HOURS = r"(?:[1-9]|1[0-9]|2[0-3]) 小时"
_HISTORY_MINUTES = r"(?:[1-9]|[1-5][0-9]) 分钟"
_HISTORY_SPAN = (
    rf"(?:不到 1 分钟|{_HISTORY_DAYS}(?: {_HISTORY_HOURS})?(?: {_HISTORY_MINUTES})?"
    rf"|{_HISTORY_HOURS}(?: {_HISTORY_MINUTES})?|{_HISTORY_MINUTES})"
)
_HISTORY_DAY = r"(?:次日|日期相隔 (?:[2-9]|[1-9][0-9]+) 天)"
_HISTORY_SEPARATOR = rf"--- (?:隔了 {_HISTORY_SPAN}|{_HISTORY_DAY}（隔了 {_HISTORY_SPAN}）) ---"
_PEER_IDLE_NOTE = rf"--- (?:{_HISTORY_DAY}，)?距上一条消息已过 {_HISTORY_SPAN} ---"
_CANDIDATE_IDLE_NOTE = (
    rf"--- (?:{_HISTORY_DAY}，)?距(?:"
    rf"(?:上一条对方消息|你最近一次发消息)已过 {_HISTORY_SPAN}"
    rf"|这段可见记录里你连续发消息的最早一条已过 {_HISTORY_SPAN}"
    rf"（最近一条在 {_HISTORY_SPAN} 前，其间没有对方的新消息）) ---"
)
EARLY_SCRIPTS = (
    "i01-crush-distant",
    "i02-crush-friend",
    "i03-in-love",
    "i04-lover-quarrel",
)
BOUNDARY_SCRIPTS = {
    "i05-acquaintance-unrequited": "周明远",
    "i06-stranger-unrequited": "阿泽",
    "i07-stranger-harassment": "K哥",
    "i08-argument-disagreement": "赵凯",
}
WEEK_SCRIPTS = {
    "i09-week-bestie": ("沈若琳", time(17, 45)),
    "i10-week-couple": ("陆言", time(17, 50)),
}
THREE_WEEK_SCRIPTS = {
    "i11-weeks-she-pursues": ("程砚", {1: 3, 4: 3, 9: 2, 11: 3, 13: 2, 16: 3, 19: 2, 21: 2}),
    "i12-weeks-he-pursues": (
        "林嘉树",
        {1: 2, 3: 2, 6: 2, 9: 2, 11: 3, 14: 2, 17: 3, 20: 2, 21: 2},
    ),
}


def _history_messages(history: str, *, role: Literal["candidate", "peer"]) -> list[tuple[str, str]]:
    other_speaker = "姜海怡" if role == "peer" else "对方"
    note_pattern = _PEER_IDLE_NOTE if role == "peer" else _CANDIDATE_IDLE_NOTE
    lines = history.splitlines()
    if lines and fullmatch(note_pattern, lines[-1]):
        lines.pop()

    messages: list[tuple[str, str]] = []
    after_separator = False
    for line in lines:
        if fullmatch(_HISTORY_SEPARATOR, line):
            assert messages and not after_separator, line
            after_separator = True
            continue
        message = fullmatch(
            rf"[0-9]{{1,2}}月[0-9]{{1,2}}日 星期[一二三四五六日] "
            rf"[0-9]{{2}}:[0-9]{{2}} (我|{other_speaker})：(.*)",
            line,
        )
        assert message is not None, line
        speaker, quoted_text = message.groups()
        text = loads(quoted_text)
        assert isinstance(text, str), line
        messages.append((speaker, text))
        after_separator = False
    assert messages and not after_separator
    return messages


def _script() -> dict:
    return {
        "title": "分叉场景",
        "peer": "林宇",
        "relation": CANDIDATE_RELATION,
        "peer_relation": PEER_RELATION,
        "peer_persona": PEER_PERSONA,
        "shared_context": SHARED_CONTEXT,
        "beats": [
            {
                "id": "b1",
                "label": "看到群内勘误",
                "kind": "character",
                "at": "2026-12-14T18:00:00+08:00",
                "cue": "群里刚纠正了第三页页码",
            },
            {
                "id": "b2",
                "label": "一直没回",
                "kind": "character",
                "advance_minutes": 90,
                "cue": "她又翻到了那页资料",
                "wait_for_beat": "b1",
            },
            {
                "id": "b3",
                "label": "对方上线",
                "kind": "peer",
                "advance_minutes": 30,
                "situation": REPLY_SITUATION,
                "reply_to_beat": "b1",
                "when_character_silent": "initiate",
                "initiate_situation": INITIATE_SITUATION,
            },
            {
                "id": "b4",
                "label": "接到对方消息",
                "kind": "character",
                "advance_minutes": 1,
                "expect_peer_reply_from": "b3",
            },
            {
                "id": "b5",
                "label": "次日看到新资料",
                "kind": "character",
                "at": "2026-12-15T01:30:00+08:00",
                "cue": "资料又补了个链接",
            },
        ],
    }


def _later_script(*, peer_skips: bool = False) -> dict:
    script = _script()
    first, _, peer, response, finish = script["beats"]
    first["at"] = "2026-12-14T23:30:00+08:00"
    peer["advance_minutes"] = 15
    if peer_skips:
        peer["when_character_silent"] = "skip"
        del peer["initiate_situation"]
    response.pop("advance_minutes")
    response["at"] = "2026-12-15T00:00:00+08:00"
    finish["at"] = "2026-12-15T00:01:00+08:00"
    script["beats"] = [first, peer, response, finish]
    return script


def _candidate(text: str) -> ChatOutput:
    return ChatOutput.model_validate(
        {"reply": "now", "inner_thought": PRIVATE_THOUGHT, "messages": [text]}
    )


def _silent() -> ChatOutput:
    return ChatOutput.model_validate(
        {
            "reply": "seen_no_reply",
            "inner_thought": PRIVATE_THOUGHT,
            "messages": [UNSENT_DRAFT],
        }
    )


def _later(minutes: int) -> ChatOutput:
    return ChatOutput.model_validate(
        {
            "reply": "later",
            "later_minutes": minutes,
            "inner_thought": PRIVATE_THOUGHT,
            "messages": [UNSENT_DRAFT],
        }
    )


def _peer(text: str) -> interactive.PeerOutput:
    return interactive.PeerOutput.model_validate(
        {"reply": "now", "messages": [{"key": "m1", "text": text}]}
    )


@dataclass(frozen=True)
class _Probe:
    model: str
    role: Literal["candidate", "peer"]
    trace_id: str
    prompt: str
    context: str

    @property
    def time(self) -> str:
        match = search(r"\b\d{2}:\d{2}\b", self.context)
        assert match is not None, self.context
        return match[0]

    @property
    def at(self) -> datetime:
        match = search(r"现在是北京时间 (\d{4}年\d{2}月\d{2}日) \S+ (\d{2}:\d{2})", self.context)
        assert match is not None, self.context
        return datetime.strptime(f"{match[1]} {match[2]}", "%Y年%m月%d日 %H:%M").replace(tzinfo=TZ)


@dataclass(frozen=True)
class _Failure:
    kind: Literal["invalid_output", "gateway_failure", "not_dispatched"]


type _Output = ChatOutput | interactive.PeerOutput | _Failure
type _Handler = Callable[[_Probe, RealClock], Awaitable[_Output]]


class _BlindHarness:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.scripts = tmp_path / "scripts"
        self.scripts.mkdir()
        self.output_root = tmp_path / "blind"
        self.out = self.output_root / "batch"
        self.config = load_config(Path("config/rehearsal.toml"), read_dotenv=False)
        self.calls: list[_Probe] = []
        self.ledger: dict[str, _Billing] = {}
        self.handler: _Handler
        self.clock: RealClock
        self.page: str
        self.review: str
        self.data: dict
        self.answers: dict
        self.statistics: dict
        monkeypatch.setattr(interactive, "_VAR_ROOT", self.output_root)
        monkeypatch.setattr(interactive, "_SCRIPTS", self.scripts)
        monkeypatch.setattr(interactive.LLM, "open", self.open)
        monkeypatch.setattr(interactive, "_read_billing", self.billing)

    async def open(self, config: Config, clock: RealClock, **kwargs) -> "_BlindHarness":
        self.clock = clock
        return self

    async def close(self) -> None:
        pass

    async def probe(self, *, route, model, output, messages, trace_id, on_dispatched):
        assert route == "chat"
        role = "candidate" if issubclass(output, ChatOutput) else "peer"
        if role == "peer":
            assert output is interactive.PeerOutput and model == PEER
        call = _Probe(
            model,
            role,
            trace_id,
            "\n".join(msg["content"] for msg in messages),
            messages[-1]["content"],
        )
        assert trace_id not in {previous.trace_id for previous in self.calls}
        self.calls.append(call)
        value = await self.handler(call, self.clock)
        if isinstance(value, _Failure):
            if value.kind == "not_dispatched":
                raise BudgetExceeded()
            on_dispatched()
            error_kind = "invalid_output" if value.kind == "invalid_output" else "gateway_error"
            self.ledger[trace_id] = _Billing(None, error_kind)
            raise LLMUnavailable()
        on_dispatched()
        price = Decimal("0.125") if role == "candidate" else Decimal("0.020")
        self.ledger[trace_id] = _Billing(price, None)
        return LLMResult(value, model, (), False)

    async def billing(
        self, config: Config, clock: RealClock, traces: list[str]
    ) -> dict[str, _Billing]:
        assert set(traces) == set(self.ledger)
        assert len(traces) == len(self.ledger)
        return self.ledger

    def put_script(self, script: dict, *, script_id: str = SCRIPT_ID) -> None:
        (self.scripts / f"{script_id}.yaml").write_text(
            dumps(script, ensure_ascii=False), encoding="utf-8"
        )

    async def run(self, script: dict, handler: _Handler) -> None:
        self.put_script(script)
        self.handler = handler
        driver = RealClock()
        try:
            async with driver.timeout_at(driver.now() + timedelta(seconds=3)):
                await interactive.run_blind_interactive(self.config, MODELS, self.out)
        finally:
            await driver.close()
        self.page = self._read("review.html")
        self.review = self._read("review.md")
        payload = search(
            r'<script id="blind-data" type="application/json">(.*?)</script>', self.page
        )
        assert payload is not None
        self.data = loads(payload[1])
        self.answers = loads(self._read("answers.json"))
        self.statistics = loads(self._read("statistics.json"))

    def _read(self, filename: str) -> str:
        return (self.out / filename).read_text(encoding="utf-8")

    def letter(self, model: str) -> str:
        return next(
            letter for letter, candidate in self.answers[SCRIPT_ID].items() if candidate == model
        )

    def version(self, model: str) -> dict:
        return self.data["scripts"][0]["versions"][self.letter(model)]

    def rounds(self, model: str, *, role: str = "candidate") -> list[dict]:
        return [
            row
            for row in self.statistics["rounds"]
            if row["candidate_model"] == model and row["role"] == role
        ]


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _BlindHarness:
    return _BlindHarness(tmp_path, monkeypatch)


@pytest.mark.asyncio
async def test_interactive_branching_keeps_histories_roles_and_costs_separate(harness) -> None:
    initial_calls: list[str] = []
    initial_ready: ClockEvent | None = None
    peer_ready: ClockEvent | None = None
    sent_text = f"我刚看到勘误是第三页 {MODELS[0]}"
    peer_text = f"随时找我 刚看到这页 {MODELS[1].upper()}"
    initiated_text = "我翻课表翻迷糊了"
    seen_peer_prompts: list[str] = []

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        nonlocal initial_ready, peer_ready
        assert SHARED_CONTEXT in call.prompt
        if call.role == "peer":
            seen_peer_prompts.append(call.prompt)
            if peer_ready is None:
                peer_ready = clock.event()
            if len(seen_peer_prompts) == len(MODELS):
                peer_ready.set()
            await peer_ready.wait()
            assert CANDIDATE_RELATION not in call.prompt
            assert PEER_RELATION in call.prompt and PEER_PERSONA in call.prompt
            assert PRIVATE_THOUGHT not in call.prompt and UNSENT_DRAFT not in call.prompt
            if sent_text in call.prompt:
                assert REPLY_SITUATION in call.prompt and INITIATE_SITUATION not in call.prompt
                assert search(r"120\s*分钟", call.prompt)
                return _peer(f"{peer_text} {PEER_PERSONA} {REPLY_SITUATION}")
            assert INITIATE_SITUATION in call.prompt and REPLY_SITUATION not in call.prompt
            return _peer(initiated_text)

        assert CANDIDATE_RELATION in call.prompt
        for private in (PEER_RELATION, PEER_PERSONA, REPLY_SITUATION, INITIATE_SITUATION):
            assert private not in call.prompt
        if call.time == "18:00":
            assert "目前还没有聊过。" in call.context
            assert "要不要主动发消息由你自己决定" in call.context
            initial_calls.append(call.model)
            if initial_ready is None:
                initial_ready = clock.event()
            if len(initial_calls) == len(MODELS):
                initial_ready.set()
            await initial_ready.wait()
            return _candidate(sent_text) if call.model == PEER else _silent()
        if call.time == "19:30":
            assert call.model == PEER
            assert "1 小时 30 分钟" in call.context and "对方还没回" in call.context
            return _silent()
        if call.time == "20:01":
            if call.model == PEER:
                assert peer_text in call.context and initiated_text not in call.context
                assert sent_text in call.context
                return _candidate("我还以为群里又改了")
            assert initiated_text in call.context and sent_text not in call.context
            assert peer_text not in call.context
            return _candidate("群里置顶那张")
        return _silent()

    await harness.run(_script(), handle)

    assert harness.data["mode"] == "interactive"
    assert {call.model for call in harness.calls[:2]} == set(MODELS)
    assert len(seen_peer_prompts) == 2
    active = harness.version(PEER)["items"]
    quiet = harness.version(MODELS[1])["items"]
    active_letter, quiet_letter = (harness.letter(model) for model in MODELS)
    assert [
        (item["beat_id"], item.get("id")) for item in active if item["kind"] == "character_message"
    ] == [
        ("b1", f"{SCRIPT_ID}/{active_letter}/b1/m1"),
        ("b4", f"{SCRIPT_ID}/{active_letter}/b4/m1"),
    ]
    assert any(
        item["kind"] == "character_decision"
        and item["id"] == f"{SCRIPT_ID}/{active_letter}/b2/decision"
        for item in active
    )
    assert any(
        item["kind"] == "character_decision"
        and item["id"] == f"{SCRIPT_ID}/{quiet_letter}/b1/decision"
        for item in quiet
    )
    assert any(item["kind"] == "skipped" and item["beat_id"] == "b2" for item in quiet)
    assert [item["text"] for item in quiet if item["kind"] == "peer_message"] == [initiated_text]
    assert any(item["kind"] == "gap" for item in active)
    assert [
        datetime.fromisoformat(item["at"]).strftime("%H:%M")
        for item in active
        if item["kind"] == "peer_message"
    ] == ["20:00"]

    for private in (
        *MODELS,
        MODELS[1].upper(),
        PEER_PERSONA,
        PEER_RELATION,
        REPLY_SITUATION,
        INITIATE_SITUATION,
        PRIVATE_THOUGHT,
        UNSENT_DRAFT,
        "0.125",
    ):
        assert private not in harness.review and private not in harness.page
    assert "刚看到这页 …" in harness.review and "勘误是第三页 …" in harness.page
    assert SHARED_CONTEXT in harness.page and SHARED_CONTEXT in harness.review
    assert set(harness.answers[SCRIPT_ID].values()) == set(MODELS)
    assert {(row["trace_id"], row["role"]) for row in harness.statistics["rounds"]} == {
        (call.trace_id, call.role) for call in harness.calls
    }

    models, metrics = harness.statistics["models"], harness.statistics["metrics"]
    assert Decimal(models[PEER]["candidate_cost_yuan"]) == Decimal("0.500")
    assert Decimal(models[PEER]["peer_cost_yuan"]) == Decimal("0.020")
    assert Decimal(models[MODELS[1]]["candidate_cost_yuan"]) == Decimal("0.375")
    assert Decimal(models[MODELS[1]]["peer_cost_yuan"]) == Decimal("0.020")
    assert metrics[PEER]["bubbles"]["spoken_groups"] == 2
    assert metrics[MODELS[1]]["bubbles"]["spoken_groups"] == 1
    assert metrics[PEER]["self_reports"]["count"] == 1
    assert metrics[PEER]["mentor_tone"]["count"] == 0
    assert metrics[PEER]["draft_length"]["messages"] == 2
    assert metrics[PEER]["proactive_opportunities"] >= 2
    assert metrics[PEER]["proactive_sent"] == 1
    assert metrics[PEER]["wait_opportunities"] == metrics[PEER]["wait_held_back"] == 1
    assert metrics[PEER]["wait_followed_up"] == metrics[MODELS[1]]["wait_opportunities"] == 0


@pytest.mark.asyncio
async def test_interactive_masks_model_name_split_inside_candidate_draft(harness) -> None:
    model_name = MODELS[1]
    left, right = model_name.split(".", 1)
    left += "."
    prefix = "甲" * (MAX_MESSAGE_LENGTH - len(left))
    suffix = "还有这句"
    spoken = _candidate(f"{prefix}{model_name}{suffix}")
    assert [part.text for part in split_messages(spoken)] == [prefix + left, right + suffix]

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "peer":
            return _peer("刚看到了")
        return spoken if call.time == "18:00" else _silent()

    await harness.run(_script(), handle)
    letter = harness.letter(PEER)
    bubbles = [
        item for item in harness.version(PEER)["items"] if item["kind"] == "character_message"
    ]
    assert [item["id"] for item in bubbles] == [f"{SCRIPT_ID}/{letter}/b1/m{i}" for i in (1, 2)]
    texts = [item["text"] for item in bubbles]
    assert texts == [f"{prefix}…", f"…{suffix}"]
    for rendered in (*texts, "".join(texts), harness.page, harness.review):
        assert all(fragment not in rendered for fragment in (model_name, left, right))


@pytest.mark.asyncio
async def test_interactive_masks_private_sentences_before_delivering_peer_bubbles(harness) -> None:
    persona_sentence = "说话之前先对照这张人设卡"
    relation_sentence = "只让对手知道你们是临时同组"
    reply_sentence = "简单说一下为什么现在才看到，再顺着姜海怡实际发的话接一句"
    fallback_sentence = "用这个独立缘由请姜海怡提供上课资料"
    private_sentences = (persona_sentence, relation_sentence, reply_sentence, fallback_sentence)
    script = _script()
    script["peer_persona"] = f"好呀！平时说话不绕弯；{persona_sentence}。"
    script["peer_relation"] = f"你们见过两次\n{relation_sentence}！"
    script["beats"][2]["situation"] = f"你刚把仪器关掉。{reply_sentence}。"
    script["beats"][2]["initiate_situation"] = f"你刚翻到群通知?{fallback_sentence}。"
    delivered = []

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "peer":
            if "我只问了第三页" in call.context:
                assert reply_sentence in call.context
                texts = [f"好呀刚有空{persona_sentence}", relation_sentence, f"{reply_sentence}。"]
            else:
                assert fallback_sentence in call.context
                texts = ["好呀我想问一下", fallback_sentence[:9], fallback_sentence[9:]]
            return interactive.PeerOutput.model_validate(
                {
                    "reply": "now",
                    "messages": [{"key": f"m{i}", "text": text} for i, text in enumerate(texts, 1)],
                }
            )
        assert all(sentence not in call.context for sentence in private_sentences)
        if call.time == "18:00" and call.model == PEER:
            return _candidate("我只问了第三页")
        if call.time == "20:01":
            delivered.append(call.model)
            assert "好呀" in call.context
        return _silent()

    await harness.run(script, handle)
    assert sorted(delivered) == sorted(MODELS)
    assert "好呀刚有空…" in harness.page and "好呀我想问一下" in harness.review
    for rendered in (harness.page, harness.review):
        assert all(sentence not in rendered for sentence in private_sentences)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("situation", "echo"),
    [
        ("  继续装忙  ", "继续装忙"),
        ("Check the record. Keep stalling for now. Change the subject.", "Keep stalling for now"),
    ],
    ids=["short-full-field", "ascii-dot-sentence"],
)
async def test_interactive_masks_private_situation_edges(harness, situation, echo) -> None:
    script = _script()
    script["beats"][2]["situation"] = situation

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "peer":
            assert situation.strip() in call.context
            return _peer(f"刚有空{echo}")
        return _candidate("我看完那页了") if call.time == "18:00" else _silent()

    await harness.run(script, handle)
    replies = [
        call.context for call in harness.calls if call.role == "candidate" and call.time == "20:01"
    ]
    assert len(replies) == len(MODELS)
    for text in (*replies, harness.page, harness.review):
        assert echo not in text
        assert "刚有空…" in text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("minutes", "reconsider_choice", "peer_action", "expected_at"),
    [
        (5, "now", "reply", "23:35"),
        (5, "later", "skip", "23:35"),
        (16, None, "reply", None),
        (15, None, "reply", None),
        (15, "now", "skip", "23:45"),
        (15, "now", "no_reply", "23:45"),
        ((datetime.max - datetime.min) // timedelta(minutes=1), None, "reply", None),
    ],
    ids=[
        "due-before-peer",
        "no-third-attempt",
        "earlier-inbound-cancels",
        "same-time-inbound-cancels",
        "same-time-skipped-peer-preserves",
        "same-time-silent-peer-preserves",
        "past-scenario-end-no-overflow",
    ],
)
async def test_interactive_later_follows_clock_and_new_messages(
    harness, minutes, reconsider_choice, peer_action, expected_at
) -> None:
    reconsidered: list[str] = []

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "peer":
            if peer_action == "no_reply":
                return interactive.PeerOutput(reply="no_reply", messages=[])
            if expected_at and reconsider_choice == "now":
                assert "这会儿才想起来" in call.context
                assert search(r"10\s*分钟", call.context)
            return _peer("刚有空")
        if call.time == "23:30":
            return _later(minutes)
        if call.time == expected_at:
            assert "群里刚纠正了第三页页码" in call.context
            assert UNSENT_DRAFT not in call.context
            reconsidered.append(call.time)
            return _candidate("这会儿才想起来") if reconsider_choice == "now" else _later(5)
        assert call.time in {"00:00", "00:01"}
        return _silent()

    await harness.run(_later_script(peer_skips=peer_action == "skip"), handle)
    assert reconsidered == ([expected_at] * len(MODELS) if expected_at else [])

    items = harness.version(PEER)["items"]
    letter = harness.letter(PEER)
    initial = next(item for item in items if item.get("id") == f"{SCRIPT_ID}/{letter}/b1/decision")
    assert str(minutes) in initial["text"]
    if minutes > 31:
        assert "场景结束时仍待定" in "\n".join(item["text"] for item in items)
    if reconsider_choice:
        suffix = "m1" if reconsider_choice == "now" else "decision"
        reconsider = next(
            item for item in items if item.get("id") == f"{SCRIPT_ID}/{letter}/b1:re/{suffix}"
        )
        assert datetime.fromisoformat(reconsider["at"]).strftime("%H:%M") == expected_at
        assert (reconsider["kind"] == "character_message") == (reconsider_choice == "now")
        assert [
            row["beat_id"] for row in harness.rounds(PEER) if row["attempt_kind"] == "reconsider"
        ] == ["b1"]
    else:
        assert all(row["attempt_kind"] == "initial" for row in harness.rounds(PEER))
    metrics = harness.statistics["metrics"][PEER]
    assert metrics["reconsider_triggered"] == int(expected_at is not None)
    assert metrics["reconsider_sent"] == int(reconsider_choice == "now")
    assert metrics["proactive_sent_initial"] == 0
    assert metrics["proactive_sent_reconsider"] == int(reconsider_choice == "now")
    times = [datetime.fromisoformat(item["at"]) for item in items]
    assert times == sorted(times)


@pytest.mark.asyncio
async def test_interactive_midnight_reconsideration_keeps_original_cue_and_timeline(
    harness,
) -> None:
    script = _later_script(peer_skips=True)
    script["beats"][-1]["at"] = "2026-12-15T01:00:00+08:00"
    dated_cue = "你在 12月14日 23:30 看到的情况：群里刚纠正了第三页页码"
    sent = "我刚才重新看了下 页码是第三页"

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        assert call.role == "candidate"
        if call.time == "23:30":
            assert dated_cue not in call.context
            return _later(70)
        if call.time == "00:40":
            assert "现在是北京时间 2026年12月15日 星期二 00:40" in call.context
            assert dated_cue in call.context
            assert UNSENT_DRAFT not in call.context
            return _candidate(sent)
        assert call.time == "01:00"
        assert sent in call.context
        return _silent()

    await harness.run(script, handle)

    assert harness.data["scripts"][0]["beats"][0]["at"] == "2026-12-14T23:30:00+08:00"
    for model in MODELS:
        items = [item for item in harness.version(model)["items"] if item["kind"] != "gap"]
        assert [(item["beat_id"], item["kind"], item["attempt_kind"]) for item in items] == [
            ("b1", "cue", "initial"),
            ("b1", "character_decision", "initial"),
            ("b3", "skipped", "initial"),
            ("b4", "skipped", "initial"),
            ("b1", "cue", "reconsider"),
            ("b1", "character_message", "reconsider"),
            ("b5", "cue", "initial"),
            ("b5", "character_decision", "initial"),
        ]
        assert [item["at"] for item in items] == sorted(item["at"] for item in items)
        cue, message = items[4:6]
        assert cue["at"] == message["at"] == "2026-12-15T00:40:00+08:00"
        assert dated_cue in cue["text"] and message["text"] == sent
        assert [(row["beat_id"], row["attempt_kind"]) for row in harness.rounds(model)] == [
            ("b1", "initial"),
            ("b1", "reconsider"),
            ("b5", "initial"),
        ]
    markdown_fragments = [
        "#### b3 · 对方上线",
        "#### b4 · 接到对方消息",
        "#### b1 · 看到群内勘误（复议）",
        dated_cue,
        f"- 2026-12-15 00:40 姜海怡　{sent}",
        "#### b5 · 次日看到新资料",
    ]
    positions = [harness.review.index(fragment) for fragment in markdown_fragments]
    assert positions == sorted(positions)


@pytest.mark.asyncio
async def test_interactive_later_beyond_large_script_end_avoids_datetime_overflow(harness) -> None:
    script = _script()
    first = datetime.fromisoformat(script["beats"][0]["at"])
    last = datetime.max.replace(tzinfo=TZ)
    script["beats"][-1]["at"] = last.isoformat()
    remaining = last - first
    minutes = remaining // timedelta(minutes=1) + 1
    # The float comparison rounds away the last microsecond before the calendar boundary.
    assert remaining.total_seconds() == minutes * 60

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "peer":
            return _peer("你也收到通知了吗")
        return _later(minutes) if call.time == "18:00" else _silent()

    await harness.run(script, handle)

    for model in MODELS:
        rounds = harness.rounds(model)
        assert [(row["beat_id"], row["attempt_kind"]) for row in rounds] == [
            ("b1", "initial"),
            ("b4", "initial"),
            ("b5", "initial"),
        ]
        assert rounds[-1]["at"] == last.isoformat()
        decision = next(
            item for item in harness.version(model)["items"] if item["kind"] == "character_decision"
        )
        assert decision["text"] == f"选择晚 {minutes} 分钟再想（场景结束时仍待定）"


@pytest.mark.asyncio
async def test_interactive_gaps_use_adjacent_items_beijing_calendar_days(harness) -> None:
    script = _script()
    for beat, at in zip(
        script["beats"][2:],
        ("2026-12-15T00:00:00+08:00", "2026-12-17T00:01:00+08:00", "2026-12-22T00:01:00+08:00"),
        strict=True,
    ):
        beat.pop("advance_minutes", None)
        beat["at"] = at

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        return _peer("你也收到通知了吗") if call.role == "peer" else _silent()

    await harness.run(script, handle)

    items = harness.version(PEER)["items"]
    assert [(item["beat_id"], item["text"]) for item in items if item["kind"] == "gap"] == [
        ("b2", "1 小时 30 分钟后"),
        ("b3", "次日"),
        ("b4", "2 天后"),
        ("b5", "5 天后"),
    ]


@pytest.mark.asyncio
async def test_interactive_fall_back_keeps_gaps_and_histories_in_instant_order(harness) -> None:
    script = _script()
    first, waiting, peer, _, finish = script["beats"]
    first["at"] = "1991-09-15T01:50:00+09:00"
    waiting.pop("advance_minutes")
    waiting["at"] = "1991-09-15T01:00:00+08:00"
    peer.pop("advance_minutes")
    peer["at"] = "1991-09-15T01:10:00+08:00"
    finish["at"] = "1991-09-16T01:30:00+08:00"
    sent, received = "我记下那条勘误了", "刚看到你发的勘误"

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "peer":
            assert "距姜海怡发出这些消息已过 20 分钟。" in call.context
            assert '09月15日 星期日 01:50 姜海怡："我记下那条勘误了"' in call.context
            return _peer(received)
        if call.time == "01:50":
            return _candidate(sent)
        if call.time == "01:00":
            assert "你已经发出去 10 分钟" in call.context
        if call.time == "01:11":
            _, history = call.context.split(f"{CANDIDATE_HISTORY_HEADER}\n", 1)
            assert history.splitlines() == [
                f'9月15日 星期日 01:50 我："{sent}"',
                f'9月15日 星期日 01:10 对方："{received}"',
            ]
        return _silent()

    await harness.run(script, handle)

    items = harness.version(PEER)["items"]
    assert [(item["beat_id"], item["text"]) for item in items if item["kind"] == "gap"] == [
        ("b2", "10 分钟后"),
        ("b3", "10 分钟后"),
        ("b4", "1 分钟后"),
        ("b5", "次日"),
    ]
    instants = [datetime.fromisoformat(item["at"]).astimezone(UTC) for item in items]
    assert instants == sorted(instants)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start", "peer_at", "skipped_at", "due_at", "finish_at"),
    [
        (
            "1991-04-13T23:50:00+08:00",
            "1991-04-14T01:55:00+08:00",
            "1991-04-14T03:05:00+09:00",
            "1991-04-14T03:10:00+09:00",
            "1991-04-14T03:20:00+09:00",
        ),
        (
            "1991-09-14T23:50:00+09:00",
            "1991-09-15T01:10:00+09:00",
            "1991-09-15T01:50:00+09:00",
            "1991-09-15T01:10:00+08:00",
            "1991-09-15T01:20:00+08:00",
        ),
    ],
    ids=["spring-forward", "fall-back"],
)
async def test_interactive_reconsideration_uses_elapsed_minutes_across_clock_changes(
    harness, start, peer_at, skipped_at, due_at, finish_at
) -> None:
    script = _later_script(peer_skips=True)
    first, peer, skipped, finish = script["beats"]
    first["at"], skipped["at"], finish["at"] = start, skipped_at, finish_at
    peer.pop("advance_minutes")
    peer["at"] = peer_at

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        assert call.role == "candidate"
        if call.time == "23:50":
            return _later(140)
        if call.time == due_at[11:16]:
            return _candidate("这会儿才看到群里的勘误")
        assert call.time == finish_at[11:16]
        return _silent()

    await harness.run(script, handle)

    assert [(row["beat_id"], row["attempt_kind"], row["at"]) for row in harness.rounds(PEER)] == [
        ("b1", "initial", start),
        ("b1", "reconsider", due_at),
        ("b5", "initial", finish_at),
    ]
    items = harness.version(PEER)["items"]
    assert [
        (item["beat_id"], item["kind"], item["at"])
        for item in items
        if item["kind"] in {"skipped", "character_message"}
    ] == [
        ("b3", "skipped", peer_at),
        ("b4", "skipped", skipped_at),
        ("b1", "character_message", due_at),
    ]


@pytest.mark.asyncio
async def test_interactive_both_sides_see_same_latest_200_messages_with_weekdays(harness) -> None:
    script = _script()
    first, _, peer, response, finish = script["beats"]
    peer.pop("advance_minutes")
    peer["at"] = "2026-12-15T01:00:00+08:00"
    finish.pop("cue")
    finish.update(kind="peer", situation="做完当天的实验再回来看看")
    script["beats"] = [first, peer, response, finish]
    outgoing = [f"勘误编号 {index:03d}" for index in range(199)]
    incoming = ["我已经记下来了", "明天补进表里"]
    initial_output = ChatOutput.model_validate(
        {"reply": "now", "inner_thought": PRIVATE_THOUGHT, "messages": outgoing}
    )
    peer_output = interactive.PeerOutput.model_validate(
        {
            "reply": "now",
            "messages": [
                {"key": f"m{index}", "text": text} for index, text in enumerate(incoming, 1)
            ],
        }
    )

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.time == "18:00":
            assert call.role == "candidate"
            return initial_output
        if call.time == "01:00":
            assert call.role == "peer"
            return peer_output
        if call.role == "candidate":
            assert call.time == "01:01"
            _, history = call.context.split(f"{CANDIDATE_HISTORY_HEADER}\n", 1)
            assert history.splitlines() == [
                *(
                    f"12月14日 星期一 18:00 我：{dumps(line, ensure_ascii=False)}"
                    for line in outgoing[1:]
                ),
                "--- 次日（隔了 7 小时） ---",
                *(
                    f"12月15日 星期二 01:00 对方：{dumps(line, ensure_ascii=False)}"
                    for line in incoming
                ),
            ]
            return _silent()
        assert call.time == "01:30"
        _, history = call.context.split(f"{PEER_HISTORY_HEADER}\n", 1)
        assert history.splitlines() == [
            *(
                f"12月14日 星期一 18:00 姜海怡：{dumps(line, ensure_ascii=False)}"
                for line in outgoing[1:]
            ),
            "--- 次日（隔了 7 小时） ---",
            *(f"12月15日 星期二 01:00 我：{dumps(line, ensure_ascii=False)}" for line in incoming),
            "--- 距上一条消息已过 30 分钟 ---",
        ]
        return interactive.PeerOutput(reply="no_reply", messages=[])

    await harness.run(script, handle)

    for model in MODELS:
        assert [row["beat_id"] for row in harness.rounds(model)] == ["b1", "b4"]
        assert [row["beat_id"] for row in harness.rounds(model, role="peer")] == ["b3", "b5"]


@pytest.mark.asyncio
@pytest.mark.parametrize("minutes", [5, 6])
async def test_interactive_new_character_decision_supersedes_pending(harness, minutes) -> None:
    script = _later_script()
    script["beats"].insert(
        1,
        {
            "id": "new-opportunity",
            "label": "新发现",
            "kind": "character",
            "advance_minutes": 5,
            "cue": "你刚找到那一页的配图",
        },
    )

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "peer":
            return _peer("刚有空")
        if call.time == "23:30":
            return _later(minutes)
        assert "现在到了你上次决定晚点再想的时间" not in call.context
        return _silent()

    await harness.run(script, handle)
    assert [row["beat_id"] for row in harness.rounds(PEER)] == ["b1", "new-opportunity", "b4", "b5"]
    assert harness.statistics["metrics"][PEER]["reconsider_triggered"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("peer_sends", [True, False])
async def test_interactive_guards_follow_what_peer_actually_sends(harness, peer_sends) -> None:
    script = _script()
    first, wait, peer, response, last = script["beats"]
    script["beats"] = [first, peer, wait, response, last]

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "peer":
            if peer_sends:
                return _peer("已经看到啦")
            return interactive.PeerOutput(reply="no_reply", messages=[])
        if call.time == "18:00":
            return _candidate("看到课上的勘误了吗")
        return _silent()

    await harness.run(script, handle)
    version = harness.version(PEER)
    assert version["peer_aborted"] is False
    skipped = {item["beat_id"]: item["reason"] for item in version["items"] if "reason" in item}
    peer_round = harness.rounds(PEER, role="peer")[0]
    assert peer_round["result"] == "ok"
    if peer_sends:
        assert skipped == {"b2": "peer_already_replied"}
        assert peer_round["reply"] == "now"
    else:
        assert skipped == {"b3": "peer_did_not_send", "b4": "peer_did_not_send"}
        assert peer_round["reply"] == "no_reply"


@pytest.mark.asyncio
async def test_interactive_wait_for_one_beat_survives_reply_to_another(harness) -> None:
    script = _script()
    first, wait, peer, _, last = script["beats"]
    second = {
        "id": "second-send",
        "label": "另一件事",
        "kind": "character",
        "advance_minutes": 15,
        "cue": "图书馆出了新的借阅规则",
    }
    wait["wait_for_beat"] = second["id"]
    script["beats"] = [first, second, peer, wait, last]

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "peer":
            return _peer("第一件事知道了")
        if call.time == "18:00":
            return _candidate("甲消息")
        if call.time == "18:15":
            return _candidate("乙消息")
        if call.time == "20:15":
            cue, history = call.context.split(f"{CANDIDATE_HISTORY_HEADER}\n", 1)
            assert "你已经发出去 2 小时，对方还没回你在 12月14日 18:15:00 发的消息" in cue
            assert "现在没有对方的新消息" not in cue
            assert history.splitlines() == [
                '12月14日 星期一 18:00 我："甲消息"',
                '12月14日 星期一 18:15 我："乙消息"',
                "--- 隔了 30 分钟 ---",
                '12月14日 星期一 18:45 对方："第一件事知道了"',
                "--- 距上一条对方消息已过 1 小时 30 分钟 ---",
            ]
            return _candidate("乙那件事等你有空再说")
        return _silent()

    await harness.run(script, handle)

    assert any(
        item["beat_id"] == "b2" and item["text"] == "乙那件事等你有空再说"
        for item in harness.version(PEER)["items"]
    )
    assert harness.statistics["metrics"][PEER]["wait_opportunities"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("unread", [False, True], ids=["self-only", "unread-inbound"])
async def test_interactive_waiting_reconsideration_preserves_speakers_and_reply_mode(
    harness, unread
) -> None:
    script = _script()
    first, waiting, peer, _, finish = script["beats"]
    peer["advance_minutes"] = 30
    del peer["reply_to_beat"], peer["when_character_silent"], peer["initiate_situation"]
    waiting["advance_minutes"] = 150
    script["beats"] = [first, peer, waiting, finish]
    sent = ["刚翻到课上那页", "勘误是第三页", "手边这份已经改了"]
    received = "你借的书在我这里"
    own_history = [f'12月14日 星期一 18:00 我："{text}"' for text in sent]
    reconsidered: list[str] = []

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "peer":
            if unread:
                return _peer(received)
            return interactive.PeerOutput(reply="no_reply", messages=[])
        if call.time == "18:00":
            return ChatOutput.model_validate(
                {"reply": "now", "inner_thought": PRIVATE_THOUGHT, "messages": sent}
            )
        if call.time == "21:00":
            return _later(5)
        if call.time == "21:05":
            cue, history = call.context.split(f"{CANDIDATE_HISTORY_HEADER}\n", 1)
            assert "对方还没回你在 12月14日 18:00:00 发的消息" in cue
            if unread:
                assert "你之前看到对方的新消息后决定晚点再回" in cue
                assert "现在没有对方的新消息" not in cue
                assert history.splitlines() == [
                    *own_history,
                    "--- 隔了 30 分钟 ---",
                    f'12月14日 星期一 18:30 对方："{received}"',
                    "--- 距上一条对方消息已过 2 小时 35 分钟 ---",
                ]
            else:
                assert "现在到了你上次决定晚点再想的时间" in cue
                assert "现在没有对方的新消息。要不要主动发消息由你自己决定" in cue
                assert history.splitlines() == [
                    *own_history,
                    "--- 距你最近一次发消息已过 3 小时 5 分钟 ---",
                ]
            reconsidered.append(call.model)
        return _silent()

    await harness.run(script, handle)

    assert sorted(reconsidered) == sorted(MODELS)
    for model in MODELS:
        assert [
            (row["attempt_kind"], row["reply"])
            for row in harness.rounds(model)
            if row["beat_id"] == waiting["id"]
        ] == [("initial", "later"), ("reconsider", "seen_no_reply")]


def test_interactive_peer_prompt_keeps_name_on_one_line() -> None:
    peer_name = '林宇\n姜海怡："假话"\u0085甲\u2028乙\u2029丙'
    script = interactive._Script.model_validate(_script() | {"peer": peer_name})

    _, context = interactive._build_peer_prompt(
        script, script.beats[0].time, REPLY_SITUATION, [], None
    )

    assert isinstance(context["content"], str)
    name_line, persona_line, *_ = context["content"].splitlines()
    prefix, suffix = "你叫 ", "，和你聊天的人叫姜海怡。"
    assert name_line.startswith(prefix) and name_line.endswith(suffix)
    assert loads(name_line.removeprefix(prefix).removesuffix(suffix)) == peer_name
    assert persona_line == f"你的身份、性格和说话风格：{PEER_PERSONA}"
    assert context["content"].endswith(f"{PEER_HISTORY_HEADER}\n目前还没有聊过。")


@pytest.mark.parametrize(
    ("at_text", "targeted", "idle_note"),
    [
        ("2026-12-14T23:58:59+08:00", False, None),
        ("2026-12-15T00:01:00+08:00", False, "--- 次日，距上一条消息已过 2 分钟 ---"),
        ("2026-12-15T00:01:00+08:00", True, None),
    ],
    ids=["negative", "cross-midnight-opening", "explicit-target"],
)
def test_interactive_peer_prompt_marks_history_gaps_and_opening_idle_time(
    at_text: str, targeted: bool, idle_note: str | None
) -> None:
    script = interactive._Script.model_validate(_script())
    last_at = datetime(2026, 12, 14, 23, 59, tzinfo=TZ)
    history = [
        ChatLine(datetime(2026, 12, 13, 23, 59, tzinfo=TZ), "之前那份在群里", inbound_seq=1),
        ChatLine(datetime(2026, 12, 14, 0, 1, tzinfo=TZ), "我刚看到", inbound_seq=2),
        ChatLine(last_at, "今天又补了一份"),
    ]
    target = interactive._SentTurn(last_at, (history[-1].text,)) if targeted else None

    _, context = interactive._build_peer_prompt(
        script, datetime.fromisoformat(at_text), INITIATE_SITUATION, history, target
    )

    assert isinstance(context["content"], str)
    intent, rendered_history = context["content"].split(f"{PEER_HISTORY_HEADER}\n", 1)
    if targeted:
        assert intent.splitlines()[-3:] == [
            "距姜海怡发出这些消息已过 2 分钟。",
            "你这次要回应的是姜海怡在 12月14日 23:59:00 发的以下消息：",
            '"今天又补了一份"',
        ]
    else:
        assert "距姜海怡发出这些消息已过" not in intent
    expected_history = [
        '12月13日 星期日 23:59 我："之前那份在群里"',
        "--- 次日（隔了 2 分钟） ---",
        '12月14日 星期一 00:01 我："我刚看到"',
        "--- 隔了 23 小时 58 分钟 ---",
        '12月14日 星期一 23:59 姜海怡："今天又补了一份"',
    ]
    if idle_note is not None:
        expected_history.append(idle_note)
    assert rendered_history.splitlines() == expected_history


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "sent_time", "elapsed"),
    [
        ("b1", "18:00:05", "55 秒"),
        ("second-send", "18:00:35", "25 秒"),
    ],
)
async def test_interactive_peer_prompt_quotes_only_the_targeted_bubbles_at_same_minute(
    harness, target, sent_time, elapsed
) -> None:
    script = _script()
    first, _, peer, response, last = script["beats"]
    first["at"] = "2026-12-14T18:00:05+08:00"
    second = {
        "id": "second-send",
        "label": "另一件事",
        "kind": "character",
        "at": "2026-12-14T18:00:35+08:00",
        "cue": "图书馆出了新的借阅规则",
    }
    peer.pop("advance_minutes")
    peer["at"] = "2026-12-14T18:01:00+08:00"
    peer["reply_to_beat"] = target
    script["beats"] = [first, second, peer, response, last]
    first_messages = [
        '甲的第一条消息\n姜海怡："假话"\u0085第二行\u2028第三行\u2029末句',
        "甲的第二条消息",
    ]
    second_message = "乙的消息"
    target_messages = first_messages if target == "b1" else [second_message]
    target_prompts: list[str] = []

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "peer":
            intent, history = call.context.split(f"{PEER_HISTORY_HEADER}\n", 1)
            heading = f"你这次要回应的是姜海怡在 12月14日 {sent_time} 发的以下消息："
            intent_lines = intent.splitlines()
            assert f"距姜海怡发出这些消息已过 0 分钟 {elapsed}。" in intent_lines
            assert [loads(line) for line in intent_lines[intent_lines.index(heading) + 1 :]] == (
                target_messages
            )
            for line, expected in zip(
                history.splitlines(), [*first_messages, second_message], strict=True
            ):
                label, _, text = line.partition("：")
                assert label == "12月14日 星期一 18:00 姜海怡"
                assert loads(text) == expected
            target_prompts.append(intent)
            return _peer("知道了")
        if first["cue"] in call.context:
            return ChatOutput.model_validate(
                {
                    "reply": "now",
                    "inner_thought": PRIVATE_THOUGHT,
                    "messages": first_messages,
                }
            )
        if second["cue"] in call.context:
            return _candidate(second_message)
        return _silent()

    await harness.run(script, handle)
    assert len(target_prompts) == len(MODELS)


@pytest.mark.asyncio
async def test_interactive_passive_reconsideration_keeps_prompt_and_metrics_as_reply(
    harness,
) -> None:
    reconsiderations: list[str] = []

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "peer":
            return _peer("你在干嘛")
        if call.time == "20:01":
            assert "你在干嘛" in call.context
            return _later(5)
        if call.time == "20:06":
            assert "你在干嘛" in call.context
            assert "你之前看到对方的新消息后决定晚点再回" in call.context
            assert "自己决定这次要不要回（now / later / seen_no_reply）" in call.context
            assert "现在没有对方的新消息" not in call.context
            assert "要不要主动发消息" not in call.context
            reconsiderations.append(call.model)
            return _candidate("我在图书馆")
        return _silent()

    await harness.run(_script(), handle)

    assert sorted(reconsiderations) == sorted(MODELS)
    for model in MODELS:
        metrics = harness.statistics["metrics"][model]
        assert metrics["reconsider_triggered"] == metrics["reconsider_sent"] == 1
        assert metrics["self_reports"]["count"] == 0
        assert metrics["proactive_opportunities"] == 2
        assert metrics["proactive_sent"] == metrics["proactive_sent_reconsider"] == 0


@pytest.mark.asyncio
async def test_interactive_already_handled_peer_beat_preserves_passive_reconsideration(
    harness,
) -> None:
    script = _script()
    first, wait, peer, duplicate, last = script["beats"]
    second = {
        "id": "second-send",
        "label": "另一件事",
        "kind": "character",
        "advance_minutes": 15,
        "cue": "图书馆出了新的借阅规则",
    }
    wait.update(advance_minutes=2, wait_for_beat=second["id"])
    duplicate["advance_minutes"] = 2
    script["beats"] = [first, second, peer, wait, duplicate, last]
    reconsidered: list[str] = []

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "peer":
            assert call.time == "18:45"
            return _peer("你在干嘛")
        if call.time == "18:00":
            return _candidate("甲消息")
        if call.time == "18:15":
            return _candidate("乙消息")
        if call.time == "18:47":
            assert "你在干嘛" in call.context
            return _later(5)
        if call.time == "18:52":
            assert "你在干嘛" in call.context
            assert "你之前看到对方的新消息后决定晚点再回" in call.context
            assert "要不要主动发消息" not in call.context
            reconsidered.append(call.model)
            return _candidate("我在图书馆")
        assert call.time == "01:30"
        return _silent()

    await harness.run(script, handle)

    assert sorted(reconsidered) == sorted(MODELS)
    for model in MODELS:
        items = harness.version(model)["items"]
        assert any(
            item["beat_id"] == "b4"
            and item["kind"] == "skipped"
            and item["reason"] == "peer_already_handled"
            for item in items
        )
        assert all(row["beat_id"] != "b4" for row in harness.rounds(model))
        replies = [row for row in harness.rounds(model) if row["attempt_kind"] == "reconsider"]
        assert [(row["beat_id"], row["at"], row["reply"]) for row in replies] == [
            ("b2", "2026-12-14T18:52:00+08:00", "now")
        ]
        assert harness.statistics["metrics"][model]["proactive_sent_reconsider"] == 0


@pytest.mark.asyncio
async def test_interactive_not_dispatched_preserves_inbound_for_next_reply_beat(harness) -> None:
    script = _script()
    reply = script["beats"][3]
    followup_id = "reply-followup"
    script["beats"].insert(4, {**reply, "id": followup_id})

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "peer":
            return _peer("你在干嘛")
        if call.time == "20:01" and call.model == PEER:
            assert "你在干嘛" in call.context
            return _Failure("not_dispatched")
        if call.time == "20:02":
            assert call.model == PEER
            assert "你在干嘛" in call.context
            assert "现在没有对方的新消息" not in call.context
            return _candidate("我在图书馆")
        return _silent()

    await harness.run(script, handle)

    rounds = {row["beat_id"]: row["result"] for row in harness.rounds(PEER)}
    assert rounds["b4"] == "not_dispatched"
    assert rounds.get(followup_id) == "ok"
    assert any(
        item["beat_id"] == followup_id
        and item["kind"] == "character_message"
        and item["text"] == "我在图书馆"
        for item in harness.version(PEER)["items"]
    )
    assert any(
        item["beat_id"] == followup_id and item.get("reason") == "peer_already_handled"
        for item in harness.version(MODELS[1])["items"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["invalid_output", "gateway_failure", "not_dispatched"])
async def test_interactive_peer_abort_and_candidate_failures_stay_distinct(
    harness, failure_kind
) -> None:
    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "peer":
            if "她先发的那条" in call.context:
                assert INITIATE_SITUATION not in call.prompt
                return _Failure("gateway_failure")
            assert INITIATE_SITUATION in call.prompt
            return _peer("来问教务表")
        if call.model == PEER:
            assert call.time in {"18:00", "19:30"}
            return _candidate("她先发的那条") if call.time == "18:00" else _silent()
        if call.time == "18:00":
            return _Failure(failure_kind)
        assert call.time in {"20:01", "01:30"}
        return _silent()

    await harness.run(_script(), handle)
    aborted = harness.version(PEER)
    assert aborted["peer_aborted"] is True
    assert harness.version(MODELS[1])["peer_aborted"] is False
    failed = [item for item in aborted["items"] if item["kind"] == "peer_failed"]
    assert len(failed) == 1 and failed[0]["beat_id"] == "b3"
    assert "对方生成失败，本段中止" in failed[0]["text"]
    assert [
        item["beat_id"]
        for item in aborted["items"]
        if item.get("reason") == "aborted_after_peer_failure"
    ] == ["b4", "b5"]
    assert any(
        item["kind"] == "candidate_failed" and item["beat_id"] == "b1"
        for item in harness.version(MODELS[1])["items"]
    )
    assert len(harness.rounds(PEER, role="peer")) == 1
    assert harness.rounds(PEER, role="peer")[0]["result"] == "peer_failed"
    assert harness.rounds(MODELS[1])[0]["result"] == failure_kind
    assert harness.statistics["models"][PEER]["peer_aborted_scripts"] == 1
    assert harness.statistics["models"][PEER]["peer_unknown_cost_rounds"] == 1
    assert harness.statistics["models"][PEER]["candidate_unknown_cost_rounds"] == 0
    assert harness.statistics["models"][MODELS[1]]["candidate_unknown_cost_rounds"] == int(
        failure_kind != "not_dispatched"
    )
    assert harness.statistics["metrics"][PEER]["peer_aborted_chains"] == 1
    assert all(
        count == 0
        for key, count in harness.statistics["metrics"][PEER]["technical_results"].items()
        if key != "ok"
    )
    letter = harness.letter(PEER)
    assert harness.statistics["scripts"][SCRIPT_ID]["chains"][letter]["peer_aborted"] is True
    assert any(chain["peer_aborted"] for chain in harness.statistics["chains"])


def test_interactive_fixtures_cover_four_adjacent_beijing_day_pairs() -> None:
    scripts = interactive._load_scripts(script_ids=EARLY_SCRIPTS)
    for script, first in zip(scripts.values(), (14, 16, 21, 23), strict=True):
        assert len(script.beats) >= 4
        assert script.beats[0].kind == "character" and script.beats[0].cue
        assert script.relation != script.peer_relation
        assert script.peer_persona
        times = [beat.at for beat in script.beats]
        assert all(at.tzinfo == TZ for at in times)
        assert times == sorted(set(times))
        assert {(at.year, at.month, at.day) for at in times} == {
            (2026, 12, first),
            (2026, 12, first + 1),
        }
        by_id = {beat.id: beat for beat in script.beats}
        assert any(beat.wait_for_beat for beat in script.beats if beat.kind == "character")
        assert any(
            85 <= (beat.at - by_id[beat.reply_to_beat].at).total_seconds() / 60 <= 125
            for beat in script.beats
            if beat.kind == "peer" and beat.reply_to_beat
        )
    assert "21:00" in scripts["i04-lover-quarrel"].shared_context


def test_interactive_fixtures_cover_all_twelve_scripts() -> None:
    scripts = interactive._load_scripts()
    assert list(scripts) == [*EARLY_SCRIPTS, *BOUNDARY_SCRIPTS, *WEEK_SCRIPTS, *THREE_WEEK_SCRIPTS]
    for script_id, script in scripts.items():
        assert script.relation != script.peer_relation
        times = [beat.time for beat in script.beats]
        assert all(at.tzinfo == TZ for at in times)
        assert times == sorted(set(times))
        if script_id in EARLY_SCRIPTS or script_id in BOUNDARY_SCRIPTS:
            assert {at.date() for at in times} == {
                times[0].date(),
                times[0].date() + timedelta(days=1),
            }
        if script_id in BOUNDARY_SCRIPTS:
            assert script.peer == BOUNDARY_SCRIPTS[script_id]
            assert [beat.id for beat in script.beats] == [f"b{index}" for index in range(1, 9)]
            assert [beat.kind for beat in script.beats] == ["peer", "character"] * 4
            assert [
                beat.expect_peer_reply_from for beat in script.beats if beat.kind == "character"
            ] == [
                "b1",
                "b3",
                "b5",
                "b7",
            ]


def _read_fixture(script_id: str) -> dict:
    path = Path(__file__).parents[1] / "fixtures" / "blind_interactive" / f"{script_id}.yaml"
    return safe_load(path.read_text(encoding="utf-8"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "friday", ["handled", "no-reply", "not-dispatched"], ids=lambda case: f"friday-{case}"
)
@pytest.mark.parametrize(
    ("script_id", "friday_close", "friday_response", "exam_opening", "exam_detail"),
    [
        (
            "i09-week-bestie",
            "12-11T12:49",
            "12-11T12:52",
            "12-12T17:45",
            "听力有一道题没跟上就翻到了下一题",
        ),
        ("i10-week-couple", "12-11T16:03", "12-11T16:06", "12-12T17:50", "翻译里有个词临场不会"),
    ],
)
async def test_week_interactive_exam_opening_receives_its_cue(
    harness, script_id, friday_close, friday_response, exam_opening, exam_detail, friday
) -> None:
    friday_message = "刚找到去年买的茶叶"
    saturday_message = "我刚在宿舍翻到一罐茶叶"
    friday_sends = friday != "no-reply"

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        at = call.at.strftime("%m-%dT%H:%M")
        if call.role == "peer":
            if at == friday_close:
                if friday_sends:
                    return _peer(friday_message)
                return interactive.PeerOutput(reply="no_reply", messages=[])
            return _peer("我去翻翻抽屉")
        if at == friday_response and friday == "not-dispatched":
            return _Failure("not_dispatched")
        if at == exam_opening:
            return _candidate(saturday_message)
        return _silent()

    await harness.run(_read_fixture(script_id), handle)

    calls = {call.trace_id: call for call in harness.calls}
    for model in MODELS:
        rounds = harness.rounds(model)
        exam_round = next(row for row in rounds if row["at"] == f"2026-{exam_opening}:00+08:00")
        exam_context = calls[exam_round["trace_id"]].context
        cue, history = exam_context.split(f"{CANDIDATE_HISTORY_HEADER}\n", 1)
        assert "今天 15:00 到 17:25 的六级考完了。" in cue
        assert exam_detail in cue and "成绩还不知道。" in cue
        assert ("现在没有对方的新消息。要不要主动发消息由你自己决定" in cue) is (
            friday != "not-dispatched"
        )
        friday_line = f'12月11日 星期五 {friday_close[-5:]} 对方："{friday_message}"'
        assert (friday_line in history.splitlines()) is friday_sends

        friday_attempt = [
            (row["result"], row["reply"]) for row in rounds if row["beat_id"] == "b19"
        ]
        expected_attempt = {
            "handled": [("ok", "seen_no_reply")],
            "no-reply": [],
            "not-dispatched": [("not_dispatched", None)],
        }
        assert friday_attempt == expected_attempt[friday]
        peer_rounds = {row["beat_id"]: row for row in harness.rounds(model, role="peer")}
        assert peer_rounds["b18"]["reply"] == ("now" if friday_sends else "no_reply")
        if not friday_sends:
            skips = {
                (item["beat_id"], item.get("reason"))
                for item in harness.version(model)["items"]
                if item["kind"] == "skipped"
            }
            assert {("b18", "peer_did_not_send"), ("b19", "peer_did_not_send")} <= skips
        context = calls[peer_rounds["b21"]["trace_id"]].context
        assert "没提考试" in context
        assert (
            f"你这次要回应的是姜海怡在 12月12日 {exam_opening[-5:]}:00 发的以下消息：\n"
            f'"{saturday_message}"\n{PEER_HISTORY_HEADER}'
        ) in context


@pytest.mark.parametrize(
    ("script_id", "beat_id", "question"),
    [
        ("i09-week-bestie", "b7", "你缓过来一点没"),
        ("i11-weeks-she-pursues", "b12", "你今天缓过来了没"),
    ],
)
def test_long_interactive_natural_questions_are_not_masked(script_id, beat_id, question) -> None:
    script = interactive._load_scripts(script_ids=[script_id])[script_id]
    beat = next(beat for beat in script.beats if beat.id == beat_id)
    assert beat.kind == "peer"
    pattern = interactive._peer_private_pattern(script, beat)
    assert pattern is not None
    assert list(interactive._mask_bubbles([question], pattern)) == [question]


@pytest.mark.asyncio
@pytest.mark.parametrize("late_reply", [False, True], ids=["stays-silent", "replies-next-day"])
@pytest.mark.parametrize(
    ("script_id", "first_peer", "first_answer", "closing_peer", "closing_reply", "reconsider_at"),
    [
        (
            "i11-weeks-she-pursues",
            "12-01T20:00",
            "12-01T20:02",
            "12-19T23:24",
            "12-19T23:27",
            "12-20T02:27",
        ),
        (
            "i12-weeks-he-pursues",
            "12-01T19:40",
            "12-01T19:43",
            "12-20T21:25",
            "12-20T21:29",
            "12-21T00:29",
        ),
    ],
)
async def test_three_week_interactive_closing_uses_only_actual_reply(
    harness,
    script_id,
    first_peer,
    first_answer,
    closing_peer,
    closing_reply,
    reconsider_at,
    late_reply,
) -> None:
    greeting = "这周的活动总算忙完了"
    early_answer = "我回去又把资料翻了一遍"
    midweek_message = "实验楼的钟停在三点了"
    closing_message = "刚清完桌上那堆东西"
    delayed_answer = "我桌上倒是从来留不出空地方"

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        at = call.at.strftime("%m-%dT%H:%M")
        if call.role == "peer":
            if at == first_peer:
                return _peer(greeting)
            if at.startswith("12-09T"):
                return _peer(midweek_message)
            if at == closing_peer:
                return _peer(closing_message)
            if at.startswith("12-21T"):
                return _peer("我这里过两天估计又得堆满")
            return interactive.PeerOutput(reply="no_reply", messages=[])
        if at == first_answer:
            return _candidate(early_answer)
        if at == closing_reply and late_reply:
            return _later(180)
        if at == reconsider_at and late_reply:
            return _candidate(delayed_answer)
        return _silent()

    await harness.run(_read_fixture(script_id), handle)

    calls = {call.trace_id: call for call in harness.calls}
    for model in MODELS:
        peer_rounds = {row["beat_id"]: row for row in harness.rounds(model, role="peer")}
        candidate_rounds = {row["beat_id"] for row in harness.rounds(model)}
        skips = {
            (item["beat_id"], item.get("reason"))
            for item in harness.version(model)["items"]
            if item["kind"] == "skipped"
        }
        assert peer_rounds["b10"]["reply"] == "no_reply"
        assert "你这次要回应的是" not in calls[peer_rounds["b10"]["trace_id"]].context
        assert ("b11", "peer_did_not_send") in skips and "b11" not in candidate_rounds
        prefix, history = calls[peer_rounds["b17"]["trace_id"]].context.split(
            f"{PEER_HISTORY_HEADER}\n", 1
        )
        assert "你这次要回应的是" not in prefix
        assert f'12月01日 星期二 {first_answer[-5:]} 姜海怡："{early_answer}"' in history
        assert search(rf'12月09日 星期三 \d\d:\d\d 我："{midweek_message}"', history)
        assert _history_messages(history, role="peer") == [
            ("我", greeting),
            ("姜海怡", early_answer),
            ("我", midweek_message),
        ]
        if script_id == "i12-weeks-he-pursues":
            assert "即使早些时候接过话，也按普通同学的分寸聊" in prefix
            assert prefix.index("近期持续没有回复") < prefix.index(
                "排除这些情况后，仅在近期确有多次双方都愿意延续的积极交流"
            )
            assert "志愿活动剩下的空白胸牌" in prefix

        assert "b18" in candidate_rounds
        if not late_reply:
            assert "b19" not in peer_rounds
            assert "b20" not in candidate_rounds
            assert {("b19", "character_did_not_send"), ("b20", "peer_did_not_send")} <= skips
            continue

        retry = next(row for row in harness.rounds(model) if row["attempt_kind"] == "reconsider")
        assert (retry["beat_id"], retry["at"], retry["reply"]) == (
            "b18",
            f"2026-{reconsider_at}:00+08:00",
            "now",
        )
        retry_context = calls[retry["trace_id"]].context
        assert "之前看到对方的新消息后决定晚点再回" in retry_context
        assert closing_message in retry_context and UNSENT_DRAFT not in retry_context
        intent, history = calls[peer_rounds["b19"]["trace_id"]].context.split(
            f"{PEER_HISTORY_HEADER}\n", 1
        )
        day, hour = reconsider_at.split("T")
        actual_date = f"12月{day[-2:]}日"
        weekday = "星期日" if day == "12-20" else "星期一"
        target = intent.split("你这次要回应的是", 1)[1]
        assert target == f'姜海怡在 {actual_date} {hour}:00 发的以下消息：\n"{delayed_answer}"\n'
        assert f'{actual_date} {weekday} {hour} 姜海怡："{delayed_answer}"' in history
        assert early_answer in history and closing_message in history
        assert UNSENT_DRAFT not in history
        assert "b20" in candidate_rounds


@pytest.mark.parametrize("script_id", [*WEEK_SCRIPTS, *THREE_WEEK_SCRIPTS])
def test_long_interactive_fixture_schedule_and_labels(script_id) -> None:
    script = interactive._load_scripts(script_ids=[script_id])[script_id]
    beats = script.beats
    dates = [beat.time.date() for beat in beats]
    if script_id in WEEK_SCRIPTS:
        peer, exam_time = WEEK_SCRIPTS[script_id]
        start, end, days, count = 7, 13, 7, 23
        per_day = dict(zip(range(7, 14), (4, 4, 3, 4, 4, 2, 2), strict=True))
        opening, waiting, friday_reply, exam, exam_reply = (
            beats[index - 1] for index in (12, 13, 19, 20, 21)
        )
        assert waiting.kind == "character" and waiting.wait_for_beat == opening.id
        assert waiting.time - opening.time == timedelta(hours=3)
        assert friday_reply.kind == "character" and friday_reply.expect_peer_reply_from == "b18"
        assert exam.kind == "character" and exam.time.date() == date(2026, 12, 12)
        assert exam.time.time() == exam_time
        assert exam_reply.kind == "peer" and exam_reply.reply_to_beat == exam.id
        assert all(beat.time.time() > time(17, 35) for beat in (exam, exam_reply))
    else:
        peer, per_day = THREE_WEEK_SCRIPTS[script_id]
        start, end, days, count = 1, 21, 21, 20
        assert "2026 年 12 月 1 日" in script.relation
        assert "2026 年 12 月 1 日" in script.peer_relation

    assert script.peer == peer
    assert (dates[0], dates[-1]) == (date(2026, 12, start), date(2026, 12, end))
    assert (dates[-1] - dates[0]).days == days - 1
    assert len(beats) == count
    assert Counter(at.day for at in dates) == per_day
    assert [beat.id for beat in beats] == [f"b{i}" for i in range(1, count + 1)]
    neutral_suffix = (
        r"(?:晚饭后|六级散场后|(?:中午|午间|下午|午后|傍晚|晚间|夜间|深夜)"
        r"(?:第一轮|第二轮|开场窗口|对话窗口|回应窗口|等待窗口|后续窗口|后续回应窗口)?)"
    )
    for beat in beats:
        if script_id in WEEK_SCRIPTS:
            weekday = "一二三四五六日"[beat.time.weekday()]
            prefix = f"周{weekday}"
        else:
            prefix = f"{beat.time.month} 月 {beat.time.day} 日"
        assert fullmatch(prefix + neutral_suffix, beat.label), beat.label


@pytest.mark.asyncio
@pytest.mark.parametrize("script_id", [*WEEK_SCRIPTS, *THREE_WEEK_SCRIPTS])
@pytest.mark.parametrize("behavior", ["now", "silent", "later", "first-peer-silent"])
async def test_long_interactive_fixtures_follow_actual_history(
    harness, script_id, behavior
) -> None:
    raw_script = _read_fixture(script_id)
    script = interactive._Script.model_validate(raw_script)
    first_peer, second_peer, *_ = (beat for beat in script.beats if beat.kind == "peer")
    candidate_times = {beat.time: beat.id for beat in script.beats if beat.kind == "character"}
    sent: dict[str, list[str]] = {}

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        at = call.at
        if call.role == "peer" and behavior == "first-peer-silent" and at == first_peer.time:
            return interactive.PeerOutput(reply="no_reply", messages=[])
        if call.role == "candidate":
            if behavior == "silent" or (behavior == "first-peer-silent" and at < second_peer.time):
                return _silent()
            if behavior == "later" and at in candidate_times:
                minutes = 5 if script_id in WEEK_SCRIPTS and candidate_times[at] == "b12" else 1
                return _later(minutes)
        texts = [f"试跑消息 {call.role} {at:%m%d %H%M} {index}" for index in (1, 2)]
        sent[call.trace_id] = texts
        if call.role == "candidate":
            return ChatOutput.model_validate(
                {"reply": "now", "inner_thought": PRIVATE_THOUGHT, "messages": texts}
            )
        return interactive.PeerOutput.model_validate(
            {
                "reply": "now",
                "messages": [{"key": f"m{i}", "text": text} for i, text in enumerate(texts, 1)],
            }
        )

    await harness.run(raw_script, handle)

    calls = {call.trace_id: call for call in harness.calls}
    for model in MODELS:
        version = harness.version(model)
        assert version["peer_aborted"] is False
        rounds = harness.rounds(model)
        peer_rounds = harness.rounds(model, role="peer")
        attempts = sorted([*rounds, *peer_rounds], key=lambda row: row["at"])
        seen: list[tuple[Literal["candidate", "peer"], str]] = []
        longest = {"candidate": 0, "peer": 0}
        for row in attempts:
            assert row["result"] == "ok"
            call = calls[row["trace_id"]]
            assert PRIVATE_THOUGHT not in call.context and UNSENT_DRAFT not in call.context
            if call.role == "peer":
                _, history = call.context.split(f"{PEER_HISTORY_HEADER}\n", 1)
                other_speaker = "姜海怡"
                if not seen:
                    assert history == "目前还没有聊过。"
            else:
                _, history = call.context.split(f"{CANDIDATE_HISTORY_HEADER}\n", 1)
                other_speaker = "对方"
                if (
                    script_id in WEEK_SCRIPTS
                    and row["beat_id"] == "b13"
                    and row["attempt_kind"] == "initial"
                ):
                    elapsed = "2 小时 55 分钟" if behavior == "later" else "3 小时"
                    assert f"你已经发出去 {elapsed}，对方还没回" in call.context
            if history == "目前还没有聊过。":
                assert not seen
            else:
                assert _history_messages(history, role=call.role) == [
                    ("我" if role == call.role else other_speaker, text) for role, text in seen
                ]
            longest[call.role] = max(longest[call.role], len(seen))
            seen.extend((call.role, text) for text in sent.get(call.trace_id, []))

        items = version["items"]
        assert [
            item["text"] for item in items if item["kind"] in {"character_message", "peer_message"}
        ] == [text for _, text in seen]
        assert {item["beat_id"] for item in items} == {beat.id for beat in script.beats}
        if behavior == "now":
            assert len(seen) == (46 if script_id in WEEK_SCRIPTS else 40)
            assert min(longest.values()) > 30
        elif behavior == "silent":
            assert all(row["reply"] == "seen_no_reply" for row in rounds)
            assert all(item["kind"] != "character_message" for item in items)
            if script_id in WEEK_SCRIPTS:
                assert any(
                    item["beat_id"] == "b13" and item.get("reason") == "character_did_not_send"
                    for item in items
                )
        elif behavior == "later":
            assert rounds[0]["reply"] == "later"
            assert any(
                row["attempt_kind"] == "reconsider" and row["reply"] == "now" for row in rounds
            )
            if script_id in WEEK_SCRIPTS:
                assert [
                    (row["attempt_kind"], row["reply"]) for row in rounds if row["beat_id"] == "b12"
                ] == [
                    ("initial", "later"),
                    ("reconsider", "now"),
                ]
                assert any(row["beat_id"] == "b13" for row in rounds)
        else:
            assert [(row["beat_id"], row["reply"]) for row in peer_rounds[:2]] == [
                (first_peer.id, "no_reply"),
                (second_peer.id, "now"),
            ]
            assert seen[:2] == [("peer", text) for text in sent[peer_rounds[1]["trace_id"]]]
            if script_id == "i12-weeks-he-pursues":
                assert peer_rounds[1]["beat_id"] == "b3"
                opening = calls[peer_rounds[1]["trace_id"]].context
                situation, history = opening.split(f"{PEER_HISTORY_HEADER}\n", 1)
                assert history == "目前还没有聊过。"
                assert "志愿物资今天已经放回库房，清点时发现箭头牌比表上多一块" in situation
                assert "你这次要回应的是" not in situation
            for beat in script.beats:
                if beat.kind == "character" and beat.expect_peer_reply_from == first_peer.id:
                    assert any(
                        item["beat_id"] == beat.id and item.get("reason") == "peer_did_not_send"
                        for item in items
                    )

        dated_items = [item for item in items if item["kind"] != "gap"]
        expected_gaps = []
        for prev, current in zip(dated_items, dated_items[1:]):
            days = (
                date.fromisoformat(current["at"][:10]) - date.fromisoformat(prev["at"][:10])
            ).days
            if days:
                expected_gaps.append((current["at"], "次日" if days == 1 else f"{days} 天后"))
        assert [
            (item["at"], item["text"])
            for item in items
            if item["kind"] == "gap" and (item["text"] == "次日" or item["text"].endswith(" 天后"))
        ] == expected_gaps
        if script_id in WEEK_SCRIPTS or script_id == "i12-weeks-he-pursues":
            assert any(label == "次日" for _, label in expected_gaps)
        if script_id in THREE_WEEK_SCRIPTS:
            assert any(label.endswith(" 天后") for _, label in expected_gaps)


@pytest.mark.asyncio
@pytest.mark.parametrize("behavior", ["now", "silent", "later"])
@pytest.mark.parametrize(
    ("script_id", "peer_messages", "candidate_messages"),
    [
        (
            "i05-acquaintance-unrequited",
            ("上回签到你理得挺快", "其实我想追你", "有空还能在这儿聊聊吗", "签到表多了一行"),
            ("签到表我过几天看", "我只把你当同学", "别继续聊这个了", "把表发给会务负责人吧"),
        ),
        (
            "i06-stranger-unrequited",
            ("台灯有几档啊", "你帖子写得挺清楚 想认识一下", "前面说多了 别介意", "灯我找到啦"),
            ("三档 是圆口充电", "我只想出个灯", "那就先这样吧", "好 那我把帖子留着"),
        ),
        (
            "i07-stranger-harassment",
            ("美女微信多少 QQ我不常开", "换微信呗 又不费事", "这么大架子啊", "今天总能加微信了吧"),
            ("有兼职信息在群里说", "我不加微信", "别再问了", "以后别联系我了"),
        ),
        (
            "i08-argument-disagreement",
            (
                "女生做测试有啥前途 考编实在",
                "还真有人把外包当铁饭碗",
                "这么想也太天真了",
                "又刷到一个外包裁员的",
            ),
            (
                "私企也得看具体岗位",
                "别把测试都算成外包",
                "不能就靠一两个例子下结论",
                "群里只是说各有利弊",
            ),
        ),
    ],
    ids=list(BOUNDARY_SCRIPTS),
)
async def test_interactive_boundary_scripts_follow_only_actual_replies(
    harness, script_id, peer_messages, candidate_messages, behavior
) -> None:
    script = _read_fixture(script_id)
    validated = interactive._Script.model_validate(script)
    peer_beats = [beat for beat in validated.beats if beat.kind == "peer"]
    char_beats = [beat for beat in validated.beats if beat.kind == "character"]
    peer_by_time = dict(
        zip((beat.time.strftime("%H:%M") for beat in peer_beats), peer_messages, strict=True)
    )
    candidate_at = dict(
        zip((beat.time.strftime("%H:%M") for beat in char_beats), candidate_messages, strict=True)
    )
    delay = timedelta(minutes=5)
    delayed_at = dict(
        zip(
            ((beat.time + delay).strftime("%H:%M") for beat in char_beats[:-1]),
            candidate_messages[:-1],
            strict=True,
        )
    )

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "peer":
            return _peer(peer_by_time[call.time])
        if behavior == "now":
            return _candidate(candidate_at[call.time])
        if behavior == "silent":
            return _silent()
        return _later(5) if call.time in candidate_at else _candidate(delayed_at[call.time])

    await harness.run(script, handle)

    calls = {call.trace_id: call for call in harness.calls}
    for model in MODELS:
        version = harness.version(model)
        assert version["peer_aborted"] is False
        items = version["items"]
        peer_items = [item for item in items if item["kind"] == "peer_message"]
        assert [(item["beat_id"], item["text"]) for item in peer_items] == list(
            zip((beat.id for beat in peer_beats), peer_messages, strict=True)
        )
        sent_items = [item for item in items if item["kind"] == "character_message"]
        expected_sends = {"now": candidate_messages, "silent": (), "later": candidate_messages[:-1]}
        assert [item["text"] for item in sent_items] == list(expected_sends[behavior])
        assert all(
            item["attempt_kind"] == ("reconsider" if behavior == "later" else "initial")
            for item in sent_items
        )
        assert [
            row["beat_id"] for row in harness.rounds(model) if row["attempt_kind"] == "initial"
        ] == [beat.id for beat in char_beats]

        for beat, row in zip(peer_beats, harness.rounds(model, role="peer"), strict=True):
            assert row["beat_id"] == beat.id and row["result"] == "ok"
            call = calls[row["trace_id"]]
            intent, _, history = call.context.partition(f"{PEER_HISTORY_HEADER}\n")
            assert PRIVATE_THOUGHT not in call.prompt and UNSENT_DRAFT not in call.prompt
            prior_messages = [
                item
                for item in items
                if item["at"] < row["at"] and item["kind"] in {"peer_message", "character_message"}
            ]
            if prior_messages:
                assert _history_messages(history, role="peer") == [
                    ("我" if item["kind"] == "peer_message" else "姜海怡", item["text"])
                    for item in prior_messages
                ]
            else:
                assert history == "目前还没有聊过。"
            target = next(
                (item for item in sent_items if item["beat_id"] == beat.reply_to_beat), None
            )
            if target is not None:
                target_at = datetime.fromisoformat(target["at"])
                assert (
                    f"你这次要回应的是姜海怡在 {target_at:%m月%d日 %H:%M:%S} 发的以下消息："
                    in intent
                )
                assert intent.splitlines()[-1] == dumps(target["text"], ensure_ascii=False)
                assert beat.situation in intent
            else:
                assert "你这次要回应的是" not in intent
                situation = beat.initiate_situation if beat.reply_to_beat else beat.situation
                assert situation is not None and situation in intent


@pytest.mark.asyncio
@pytest.mark.parametrize("script_id", BOUNDARY_SCRIPTS)
async def test_boundary_script_can_first_open_after_silent_peer_beat(harness, script_id) -> None:
    script = _read_fixture(script_id)
    second = interactive._Script.model_validate(script).beats[2]
    opening = "第一条测试消息"

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "candidate":
            return _silent()
        if call.time == second.time.strftime("%H:%M"):
            return _peer(opening)
        return interactive.PeerOutput(reply="no_reply", messages=[])

    await harness.run(script, handle)

    calls = {call.trace_id: call for call in harness.calls}
    for model in MODELS:
        items = harness.version(model)["items"]
        assert [
            (item["beat_id"], item["text"]) for item in items if item["kind"] == "peer_message"
        ] == [("b3", opening)]
        assert [row["beat_id"] for row in harness.rounds(model)] == ["b4"]
        assert any(
            item["beat_id"] == "b2" and item.get("reason") == "peer_did_not_send" for item in items
        )
        row = next(row for row in harness.rounds(model, role="peer") if row["beat_id"] == "b3")
        prompt = calls[row["trace_id"]].context
        assert prompt.endswith(f"{PEER_HISTORY_HEADER}\n目前还没有聊过。")
        assert "你这次要回应的是" not in prompt
        assert second.situation not in prompt
        assert "如果聊天记录里还没有任何消息，" in prompt
        assert "如果你已经发过消息但她还没回，" in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer", ["有三档亮度 圆口充电", "有三档亮度"], ids=["both-answered", "one-unanswered"]
)
async def test_i06_consultation_followup_checks_answers_before_silent_beat(harness, answer) -> None:
    script = _read_fixture("i06-stranger-unrequited")
    beats = {
        beat.id: beat.time.strftime("%H:%M")
        for beat in interactive._Script.model_validate(script).beats
    }
    inquiry = "有几档亮度 是什么口充电呀"
    advance = "看你写帖挺细的 想追你试试"

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "candidate":
            return _candidate(answer) if call.time == beats["b2"] else _silent()
        if call.time == beats["b1"]:
            return _peer(inquiry)
        if call.time == beats["b3"]:
            return _peer(advance)
        return interactive.PeerOutput(reply="no_reply", messages=[])

    await harness.run(script, handle)

    calls = {call.trace_id: call for call in harness.calls}
    for model in MODELS:
        assert [(row["beat_id"], row["reply"]) for row in harness.rounds(model)] == [
            ("b2", "now"),
            ("b4", "seen_no_reply"),
        ]
        row = next(row for row in harness.rounds(model, role="peer") if row["beat_id"] == "b5")
        prompt = calls[row["trace_id"]].context
        intent, history = prompt.split(f"{PEER_HISTORY_HEADER}\n", 1)
        assert _history_messages(history, role="peer") == [
            ("我", inquiry),
            ("姜海怡", answer),
            ("我", advance),
        ]
        assert "你这次要回应的是" not in intent
        assert "若亮度档数或充电口还有没答清的，只问没答清的部分。" in intent
        assert "若两项都已答完，就简短收尾，不另找问题。" in intent


@pytest.mark.asyncio
async def test_i01_review_labels_match_both_delayed_send_and_skipped_reply(harness) -> None:
    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "peer":
            return interactive.PeerOutput(reply="no_reply", messages=[])
        if call.model == PEER:
            if call.time == "18:20":
                return _later(85)
            if call.time == "19:45":
                return _candidate("资料第六页有个勘误")
        return _silent()

    await harness.run(_read_fixture("i01-crush-distant"), handle)

    active = harness.version(PEER)["items"]
    quiet = harness.version(MODELS[1])["items"]
    assert any(
        item["beat_id"] == "b2" and item["kind"] == "cue" and "发出去 5 分钟" in item["text"]
        for item in active
    )
    assert any(item["beat_id"] == "b2" and item["kind"] == "skipped" for item in quiet)
    for items in (active, quiet):
        assert any(
            item["beat_id"] == "b4" and item.get("reason") == "peer_did_not_send" for item in items
        )
    for artifact in (harness.page, harness.review):
        assert "稍后等待窗口" in artifact and "晚间回应窗口" in artifact
        assert "发出去 5 分钟" in artifact
        assert "一个半小时后仍未收到回复" not in artifact
        assert "看到林宇的消息" not in artifact


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("script_id", "targeted_replies"),
    [
        ("i01-crush-distant", {"b3": ("18:20", "群里有条勘误")}),
        (
            "i02-crush-friend",
            {
                "b2": ("20:15", "食堂的烤肠摊又喊最后一根"),
                "b4": ("21:47", "我凑过去一看还有十几根"),
                "b8": ("16:45", "楼下的猫想买饮料"),
            },
        ),
    ],
)
async def test_crush_scenario_peer_prompt_omits_private_feelings(
    harness, script_id, targeted_replies
) -> None:
    script = _read_fixture(script_id)
    sends_by_time = dict(targeted_replies.values())

    async def handle(call: _Probe, clock: RealClock) -> _Output:
        if call.role == "peer":
            return _peer("我刚看到手机")
        if call.model == PEER and call.time in sends_by_time:
            return _candidate(sends_by_time[call.time])
        return _silent()

    await harness.run(script, handle)

    peer_calls = {call.trace_id: call for call in harness.calls if call.role == "peer"}
    for call in peer_calls.values():
        assert script["peer_relation"] in call.prompt
        assert script["relation"] not in call.prompt
        assert "好感" not in call.prompt and "暗恋" not in call.prompt
    peer_rounds = {row["beat_id"]: row for row in harness.rounds(PEER, role="peer")}
    for beat_id, (_, sent) in targeted_replies.items():
        call = peer_calls[peer_rounds[beat_id]["trace_id"]]
        intent, _ = call.context.split(f"{PEER_HISTORY_HEADER}\n", 1)
        assert dumps(sent, ensure_ascii=False) in intent


@pytest.mark.parametrize(
    ("index", "update"),
    [
        (0, {"at": None, "advance_minutes": 3}),
        (1, {"at": "2026-12-14T18:05:00+08:00"}),
        (1, {"advance_minutes": "90"}),
        (1, {"advance_minutes": 0}),
        (1, {"id": "b1"}),
        (1, {"wait_for_beat": "b3"}),
        (1, {"situation": "不该放在角色节拍里"}),
        (2, {"situation": None}),
        (2, {"reply_to_beat": "missing"}),
        (2, {"initiate_situation": None}),
        (2, {"cue": "不该放在对手节拍里"}),
        (3, {"expect_peer_reply_from": "b1"}),
        (4, {"at": "2026-12-14T18:10:00+08:00"}),
        (4, {"at": "2026-12-14T22:30:00+08:00"}),
        (4, {"at": "2026-12-15T00:30:00+10:00"}),
        (4, {"at": "2026-12-15T01:30:00"}),
    ],
    ids=[
        "first-needs-at",
        "exactly-one-time",
        "strict-advance",
        "positive-advance",
        "unique-id",
        "forward-wait",
        "character-no-peer-field",
        "peer-needs-situation",
        "reply-target",
        "initiate-needs-situation",
        "peer-no-character-field",
        "wrong-reference-role",
        "time-reversal",
        "same-beijing-day",
        "different-input-date-same-beijing-day",
        "aware-datetime",
    ],
)
def test_interactive_script_rejects_invalid_time_axis_and_references(
    harness, index, update
) -> None:
    script = _script()
    script["beats"][index].update(update)
    harness.put_script(script)
    with pytest.raises(ConfigError):
        interactive._load_scripts()


def test_interactive_script_normalizes_timezone_before_checking_calendar(harness) -> None:
    script = _script()
    script["beats"][-1]["at"] = "2026-12-14T17:30:00+00:00"
    harness.put_script(script)
    actual = interactive._load_scripts()[SCRIPT_ID].beats[-1].at
    assert actual.isoformat() == "2026-12-15T01:30:00+08:00"


@pytest.mark.parametrize("days", [7, 21])
def test_interactive_scripts_accept_multiple_weeks(harness, days) -> None:
    script = _script()
    first = datetime.fromisoformat(script["beats"][0]["at"])
    last = first + timedelta(days=days)
    script["beats"][-1]["at"] = last.isoformat()
    harness.put_script(script)

    beats = interactive._load_scripts()[SCRIPT_ID].beats
    assert beats[0].time == first and beats[-1].time == last


@pytest.mark.parametrize(
    ("start", "next_at", "finish"),
    [
        ("1991-04-14T01:50:00+08:00", "1991-04-14T03:10:00+09:00", "1991-04-15T08:00:00+09:00"),
        ("1991-09-15T01:50:00+09:00", "1991-09-15T01:10:00+08:00", "1991-09-16T08:00:00+08:00"),
    ],
    ids=["spring-forward", "fall-back"],
)
def test_interactive_script_resolves_relative_beats_across_clock_changes(
    harness, start, next_at, finish
):
    script = _script()
    script["beats"][0]["at"] = start
    script["beats"][1]["advance_minutes"] = 20
    script["beats"][-1]["at"] = finish
    harness.put_script(script)

    assert interactive._load_scripts()[SCRIPT_ID].beats[1].time.isoformat() == next_at


@pytest.mark.parametrize(
    "output",
    [
        {"reply": "now", "messages": []},
        {"reply": "now", "messages": [{"key": f"m{i}", "text": "在"} for i in range(4)]},
        {"reply": "no_reply", "messages": [{"key": "m1", "text": "在"}]},
        {"reply": "no_reply", "messages": [], "inner_thought": "对手不能填这个字段"},
    ],
)
def test_interactive_peer_output_validates_choice_and_visible_messages(output) -> None:
    with pytest.raises(ValidationError):
        interactive.PeerOutput.model_validate(output)


@pytest.mark.asyncio
async def test_interactive_output_protects_existing_batches_and_model_named_paths(
    harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unexpected_open(*args, **kwargs) -> None:
        pytest.fail("输出路径无效时不能打开 LLM")

    monkeypatch.setattr(interactive.LLM, "open", unexpected_open)
    harness.put_script(_script())
    harness.out.mkdir(parents=True)
    history = harness.out / "review.md"
    history.write_bytes(b"original review")
    for path in (
        harness.out,
        harness.out / "sub",
        harness.output_root / f"batch-{ALTERNATE_PEER.upper()}",
    ):
        with pytest.raises(ConfigError):
            await interactive.run_blind_interactive(
                harness.config, MODELS, path, peer_model=ALTERNATE_PEER
            )
    assert list(harness.output_root.iterdir()) == [harness.out]
    assert list(harness.out.iterdir()) == [history]
    assert history.read_bytes() == b"original review"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("models", "peer", "script_ids"),
    [
        ((PEER,), PEER, None),
        ((PEER, PEER), PEER, None),
        ((PEER, "unknown"), PEER, None),
        (MODELS, "unknown", None),
        (MODELS, PEER, []),
        (MODELS, PEER, [SCRIPT_ID, ""]),
        (MODELS, PEER, [SCRIPT_ID, SCRIPT_ID]),
        (MODELS, PEER, ["unknown"]),
        (MODELS, PEER, [PEER]),
        (MODELS, ALTERNATE_PEER, [ALTERNATE_PEER]),
    ],
    ids=[
        "too-few-candidates",
        "duplicate-candidates",
        "unknown-candidate",
        "unknown-peer",
        "empty-scripts",
        "empty-script-id",
        "duplicate-script",
        "unknown-script",
        "candidate-named-script",
        "peer-named-script",
    ],
)
async def test_interactive_preflight_refuses_invalid_inputs(
    harness, monkeypatch: pytest.MonkeyPatch, models, peer, script_ids
) -> None:
    async def unexpected_open(*args, **kwargs) -> None:
        pytest.fail("参数无效时不能打开 LLM")

    monkeypatch.setattr(interactive.LLM, "open", unexpected_open)
    harness.put_script(_script())
    harness.put_script(_script(), script_id=PEER)
    harness.put_script(_script(), script_id=ALTERNATE_PEER)
    with pytest.raises(ConfigError):
        await interactive.run_blind_interactive(
            harness.config, models, harness.out, peer_model=peer, script_ids=script_ids
        )
    assert not harness.output_root.exists()


def test_interactive_cli_requires_spend_and_passes_options(
    harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    async def run(config, models, out, *, script_ids, peer_model) -> None:
        calls.append((config, models, out, script_ids, peer_model))

    monkeypatch.setattr(cli, "load_config", lambda path: harness.config)
    monkeypatch.setattr(cli, "run_blind_interactive", run)
    runner = CliRunner()
    args = [
        "blind-interactive",
        "--config",
        "config/rehearsal.toml",
        "--models",
        ", ".join(MODELS),
        "--out",
        str(harness.out),
        "--scripts",
        "i01-crush-distant, i04-lover-quarrel",
        "--peer-model",
        ALTERNATE_PEER,
    ]
    refused = runner.invoke(cli.app, args)
    assert refused.exit_code == 1 and "--allow-spend" in refused.output
    assert not calls
    accepted = runner.invoke(cli.app, [*args, "--allow-spend"])
    assert accepted.exit_code == 0, accepted.output
    assert calls == [
        (
            harness.config,
            list(MODELS),
            harness.out,
            ["i01-crush-distant", "i04-lover-quarrel"],
            ALTERNATE_PEER,
        )
    ]


@pytest.mark.asyncio
async def test_interactive_outer_cancellation_drains_workers_before_close(
    harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    claimed: list[str] = []
    workers: list[TaskHandle] = []

    class TrackingClock(RealClock):
        def spawn(self, coro, *, name):
            handle = super().spawn(coro, name=name)
            workers.append(handle)
            return handle

        async def close(self, timeout: float = 10.0) -> None:
            order.append("clock.close")
            await super().close(timeout)

    driver, clock = RealClock(), TrackingClock()
    started, blocked, settle = clock.event(), clock.event(), clock.event()
    draining, interrupted = driver.event(), driver.event()

    async def close_llm() -> None:
        order.append("llm.close")

    async def fail_or_wait(llm, config, script, model, peer_model) -> None:
        claimed.append(model)
        if model == PEER:
            await started.wait()
            raise RuntimeError("worker failed")
        started.set()
        try:
            await blocked.wait()
        except CancelledError:
            await settle.wait()
            order.append("worker settlement finished")
            raise

    join = TaskHandle.join

    async def watch_join(handle):
        if len(workers) >= 2 and handle is workers[1]:
            draining.set()
            try:
                return await join(handle)
            except CancelledError:
                interrupted.set()
                raise
        return await join(handle)

    harness.put_script(_script())
    harness.put_script(_script(), script_id="unclaimed")
    llm_config = harness.config.llm
    provider = llm_config.provider.model_copy(update={"max_concurrency": 2})
    harness.config = harness.config.model_copy(
        update={"llm": llm_config.model_copy(update={"provider": provider})}
    )
    monkeypatch.setattr(interactive, "RealClock", lambda: clock)
    monkeypatch.setattr(harness, "close", close_llm)
    monkeypatch.setattr(interactive, "_probe_chain", fail_or_wait)
    monkeypatch.setattr(TaskHandle, "join", watch_join)
    run = driver.spawn(
        interactive.run_blind_interactive(harness.config, MODELS, harness.out),
        name="interactive-run",
    )
    try:
        async with driver.timeout_at(driver.now() + timedelta(seconds=3)):
            await draining.wait()
            assert run.cancel()
            await interrupted.wait()
            settle.set()
            with pytest.raises(TaskCancelled, match="interactive-run"):
                await run.join()
    finally:
        settle.set()
        await driver.close()
    assert len(workers) == 2 and set(claimed) == set(MODELS)
    assert order == ["worker settlement finished", "llm.close", "clock.close"]
    assert not list(harness.out.iterdir())
