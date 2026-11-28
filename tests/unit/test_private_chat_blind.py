from collections import Counter
from datetime import datetime
from decimal import Decimal
from errno import EACCES
from json import dumps, loads
from pathlib import Path
from re import search
from uuid import UUID

import pytest

from human.config import Config, RandomConfig, load_config
from human.core.clock import TZ, RealClock
from human.core.errors import BudgetExceeded, ConfigError
from human.expression.chat import split_messages
from human.llm import service
from human.llm.provider import FakeProvider, GatewayError, Response, Usage
from human.mind.chat import ChatOutput
from human.runtime import blind
from human.store.llm_ledger import CallOutcome, CallRequest, LedgerEvent, Reservation

MODELS = ("deepseek-v4-flash", "deepseek-v4.1-flash", "glm-5.3-flash", "glm-5.2")


@pytest.mark.asyncio
async def test_blind_script_keeps_histories_and_fees_per_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = load_config(Path("config/rehearsal.toml"), read_dotenv=False).model_copy(
        update={"random": RandomConfig(seed=182)}
    )
    scripts = blind._load_scripts()
    assert [len(script.groups) for script in scripts.values()] == [8, 8, 8, 8]
    assert {
        script_id: [
            [turn.at.strftime("%H:%M") for turn in group]
            for group in script.groups
            if len(group) > 1
        ]
        for script_id, script in scripts.items()
    } == {
        "01-new-classmate": [["19:13", "19:16"], ["12:13", "12:18"]],
        "02-friend-interview": [["20:41", "20:45"], ["17:48", "17:51"]],
        "03-late-night": [["11:38", "11:42", "11:45"]],
        "04-cat-sick": [["19:55", "19:57"], ["09:03", "09:04"]],
    }

    outcomes: list[Response | GatewayError] = []
    invalid = ("02-friend-interview", MODELS[1], 4)
    gateway = ("02-friend-interview", MODELS[2], 4)
    undispatched = ("03-late-night", MODELS[0], 1)
    seen = ("03-late-night", MODELS[1], 5)
    later = ("03-late-night", MODELS[3], 7)
    failures = {
        invalid: "invalid_output",
        gateway: "gateway_failure",
        undispatched: "not_dispatched",
    }
    silent = {seen, later}
    hides_reply = failures.keys() | silent
    two_replies = ("01-new-classmate", MODELS[0], 3)
    second_text = "随时找我 问到了吱一声"
    # A second bubble that only the AI-phrase rule matches, so the two columns differ.
    ai_only = ("02-friend-interview", MODELS[0], 2)
    ai_only_text = "你具体哪块最卡"
    all_calls = []
    expected_costs: dict[tuple[str, str, int], Decimal | None] = {}
    for script_id, script in scripts.items():
        for index, model in enumerate(MODELS):
            for turn in range(1, len(script.groups) + 1):
                case = (script_id, model, turn)
                all_calls.append(case)
                if case == undispatched:
                    expected_costs[case] = Decimal(0)
                    continue
                if case == gateway:
                    expected_costs[case] = None
                    outcomes.append(GatewayError())
                    continue
                cost = Decimal("0.005000") + Decimal("0.000001") * len(all_calls)
                expected_costs[case] = cost
                usage = Usage(input_tokens=10, output_tokens=4, platform_cost=cost)
                if case == invalid:
                    outcomes.append(Response("网关返回了不可解析的结果", "stop", usage))
                    continue
                text = f"候选{index + 1}第{turn}轮"
                if turn == 6:
                    text += f" {model}"
                if turn == 7:
                    text += "<!--<script></script>"
                reply = "seen_no_reply" if case == seen else "later" if case == later else "now"
                messages = [{"key": "m1", "text": text}] if reply == "now" else []
                if case == two_replies:
                    messages.append({"key": "m2", "text": second_text})
                if case == ai_only:
                    messages.append({"key": "m2", "text": ai_only_text})
                output = {
                    "reply": reply,
                    "inner_thought": "不想把心里话发出去",
                    "later_minutes": 5 if case == later else None,
                    "messages": messages,
                }
                outcomes.append(Response(dumps(output, ensure_ascii=False), "stop", usage))
    provider = FakeProvider(RealClock(), outcomes)

    requests: dict[UUID, CallRequest] = {}
    reserve_cases: dict[UUID, tuple[str, str, int]] = {}
    billed: dict[str, blind._Billing] = {}
    ledger_opens = 0
    attempted = []

    class Ledger:
        def attach(self) -> None:
            pass

        async def reserve(self, request, *, soft, admit) -> Reservation:
            assert soft is None
            case = all_calls[len(attempted)]
            attempted.append(case)
            assert request.model == case[1]
            if case == undispatched:
                raise BudgetExceeded()
            reservation = Reservation(request, soft_limited=False)
            admit(reservation)
            requests[request.call_id] = reservation.request
            reserve_cases[request.call_id] = case
            return reservation

        async def finish(
            self, call_id: UUID, outcome: CallOutcome, *, event: LedgerEvent | None
        ) -> None:
            request = requests[call_id]
            cost = None if reserve_cases[call_id] == gateway else outcome.cost
            billed[request.trace_id] = blind._Billing(cost, outcome.error_kind)

        async def close(self) -> None:
            pass

    async def open_ledger(config: Config, clock: RealClock) -> Ledger:
        nonlocal ledger_opens
        ledger_opens += 1
        assert config.database.name == "human_rehearsal"
        assert isinstance(clock, RealClock)
        return Ledger()

    async def read_billing(config: Config, clock: RealClock, traces: list[str]):
        assert set(traces) == set(billed)
        return billed

    probe_calls: Counter[str] = Counter()
    probe = blind.LLM.probe

    async def count_probe(llm, *, model, **kwargs):
        probe_calls[model] += 1
        return await probe(llm, model=model, **kwargs)

    monkeypatch.setattr(service, "open_ledger", open_ledger)
    monkeypatch.setattr(blind.LLM, "probe", count_probe)
    monkeypatch.setattr(blind, "_read_billing", read_billing)
    monkeypatch.setattr(blind, "_VAR_ROOT", tmp_path)
    out = tmp_path / "blind"
    await blind.run_blind(config, MODELS, out, provider=provider)

    assert attempted == all_calls
    assert probe_calls == dict.fromkeys(MODELS, 32)
    assert len(attempted) == 128
    assert len(provider.requests) == 127
    printed = capsys.readouterr().out
    assert "气泡 1/2/3/4+（发话组）" in printed
    headings = printed.splitlines()[0].split(" | ")
    ai_column = headings.index("AI 措辞")
    mentor_column = headings.index("导师腔")
    for line in printed.splitlines()[2:]:
        columns = line.split(" | ")
        assert columns[ai_column] == ("2" if columns[0] == two_replies[1] else "0")
        assert columns[mentor_column] == ("1" if columns[0] == two_replies[1] else "0")
    assert all(model in printed for model in MODELS)
    assert {
        (request.reasoning_effort, request.temperature, request.max_tokens)
        for request in provider.requests
    } == {("none", None, 1024)}
    requests_seen = iter(provider.requests)
    for script_id, script in scripts.items():
        for index, model in enumerate(MODELS, 1):
            for turn, group in enumerate(script.groups, 1):
                if (script_id, model, turn) == undispatched:
                    continue
                request = next(requests_seen)
                assert request.model == model
                prompt = request.messages[-1]["content"]
                assert isinstance(prompt, str)
                assert f"你们的关系：{script.relation}" in prompt
                assert group[-1].at.strftime("%H:%M") in prompt.splitlines()[0]
                for message in group:
                    stamp = f"{message.at.month}月{message.at.day}日 {message.at:%H:%M}"
                    assert f'{stamp} 对方："{message.text}"' in prompt
                assert all(
                    message.text not in prompt
                    for future in script.groups[turn:]
                    for message in future
                )
                for previous in range(1, turn):
                    present = f'"候选{index}第{previous}轮' in prompt
                    assert present is ((script_id, model, previous) not in hides_reply)
                assert all(
                    f'"候选{other}第' not in prompt for other in range(1, 5) if other != index
                )
    assert next(requests_seen, None) is None

    review = (out / "review.md").read_text(encoding="utf-8")
    answers = loads((out / "answers.json").read_text(encoding="utf-8"))
    stats = loads((out / "statistics.json").read_text(encoding="utf-8"))
    page = (out / "review.html").read_text(encoding="utf-8")
    assert {path.name for path in out.iterdir()} == {
        "review.md",
        "review.html",
        "answers.json",
        "statistics.json",
    }
    assert set(answers) == set(scripts)
    assert len({tuple(mapping.values()) for mapping in answers.values()}) == len(scripts)
    for script_id, script in scripts.items():
        heading = f"## {script.title}\n"
        excerpt = review.split(heading, 1)[1].split("\n## ", 1)[0]
        for letter, model in answers[script_id].items():
            version = excerpt.split(f"### 版本 {letter}\n", 1)[1].split("\n### ", 1)[0]
            if (script_id, model, 1) != undispatched:
                assert f"候选{MODELS.index(model) + 1}第1轮" in version
            assert "评分 ______" in version
            assert version.count("#### 第 ") == len(script.groups)

    for invisible in (*MODELS, "网关返回了不可解析的结果", "invalid_output", "不想把心里话发出去"):
        assert invisible not in review
        assert invisible not in page
    assert review.count("（这一组生成失败）") == 3
    assert review.count("（本组暂未回复）") == 2
    groups_at_midday = review.split("#### 第 6 组\n")[1:]
    together = next(group for group in groups_at_midday if "2026-12-03 11:38 阿宁" in group)
    assert (
        together.index("11:38 阿宁") < together.index("11:42 阿宁") < together.index("11:45 阿宁")
    )
    assert "11:45 姜海怡" in together.split("#### 第 7 组", 1)[0]

    match = search(r'<script id="blind-data" type="application/json">(.*?)</script>', page)
    assert match is not None
    assert "<!--<script>" not in match[1]
    data = loads(match[1])
    assert set(data) == {"run_id", "scripts"}
    assert data["run_id"] == out.name
    page_scripts = data["scripts"]
    assert [script["id"] for script in page_scripts] == list(scripts)
    expected_ids = set()
    page_messages = {}
    for (script_id, script), page_script in zip(scripts.items(), page_scripts, strict=True):
        groups = page_script["groups"]
        numbers = range(1, len(script.groups) + 1)
        assert [group["number"] for group in groups] == list(numbers)
        for number, group in zip(numbers, groups, strict=True):
            assert set(group["versions"]) == set("ABCD")
            for letter in "ABCD":
                case = script_id, answers[script_id][letter], number
                prefix = f"{script_id}/{letter}/g{number}/"
                version = group["versions"][letter]
                if case in failures:
                    assert version == {"status": "failed", "messages": []}
                    continue
                elif case in silent:
                    assert version == {
                        "status": "silent",
                        "messages": [{"id": prefix + "silent", "text": "（本组暂未回复）"}],
                    }
                    parts = ["silent"]
                else:
                    assert set(version) == {"status", "messages"}
                    assert version["status"] == "reply"
                    assert all(set(message) == {"id", "text"} for message in version["messages"])
                    parts = ["1", "2"] if case in (two_replies, ai_only) else ["1"]
                    if number == 7:
                        assert version["messages"][0]["text"].endswith("<!--<script></script>")
                message_ids = [prefix + part for part in parts]
                expected_ids.update(message_ids)
                assert [message["id"] for message in version["messages"]] == message_ids
                page_messages.update(
                    (message["id"], message["text"]) for message in version["messages"]
                )
    assert page_messages.keys() == expected_ids

    script_id, model, group_no = two_replies
    letter = next(letter for letter, candidate in answers[script_id].items() if candidate == model)
    second_id = f"{script_id}/{letter}/g{group_no}/2"
    assert page_messages[second_id] == second_text
    assert stats["metrics"][model]["mentor_tone"]["hits"] == [
        {"id": second_id, "script": script_id, "group": group_no, "text": second_text},
    ]
    ai_script, ai_model, ai_group = ai_only
    assert ai_model == model
    ai_letter = next(key for key, candidate in answers[ai_script].items() if candidate == model)
    ai_id = f"{ai_script}/{ai_letter}/g{ai_group}/2"
    assert page_messages[ai_id] == ai_only_text
    assert stats["metrics"][model]["ai_phrases"] == {
        "count": 2,
        "hits": [
            {
                "id": second_id,
                "script": script_id,
                "group": group_no,
                "text": page_messages[second_id],
            },
            {"id": ai_id, "script": ai_script, "group": ai_group, "text": ai_only_text},
        ],
    }

    rows = {
        (row["script"], answers[row["script"]][row["version"]], row["round"]): row
        for row in stats["rounds"]
    }
    assert len(stats["rounds"]) == 128
    assert rows.keys() == set(all_calls)
    assert {case: row["result"] for case, row in rows.items() if row["result"] != "ok"} == failures
    assert rows[seen]["reply"] == "seen_no_reply"
    assert rows[later]["reply"] == "later"
    assert rows[invalid]["reply"] is rows[gateway]["reply"] is rows[undispatched]["reply"] is None
    assert rows[undispatched]["cost_yuan"] == "0"
    assert rows[gateway]["cost_yuan"] is None
    for case, cost in expected_costs.items():
        assert rows[case]["cost_yuan"] == (str(cost) if cost is not None else None), case
    for model in MODELS:
        known_cost = sum(
            cost
            for (_, candidate, _), cost in expected_costs.items()
            if candidate == model and cost is not None
        )
        assert stats["models"][model] == {
            "known_cost_yuan": str(known_cost),
            "unknown_cost_rounds": int(model == gateway[1]),
        }
        assert stats["metrics"][model]["reply_choices"]["ok_groups"] == 32 - int(model != later[1])

    (out / "review.md").write_text(review.replace("评分 ______", "评分 9/10", 1), encoding="utf-8")
    scored = {path.name: path.read_bytes() for path in out.iterdir()}
    with pytest.raises(ConfigError, match="换一个目录"):
        await blind.run_blind(config, MODELS, out, provider=provider)
    assert {path.name: path.read_bytes() for path in out.iterdir()} == scored
    assert ledger_opens == 1


def test_blind_metrics_count_visible_messages_and_keep_hit_ids() -> None:
    metrics = blind._Metrics()
    revisit = [blind._Revisit(after=datetime(2026, 12, 1, tzinfo=TZ), keywords=["面试", "衣服"])]
    scenarios = [
        (0, ["好累"], ["我刚下课 随时找我 面试咋样？"]),
        (1, ["你在干嘛", "我在找衣服"], ["我正在看衣服 你挑好了没", "面试还顺利吗"]),
        (1, ["我们去哪吃"], ["衣服还没选？", "你想吃啥", "我听着"]),
        (1, ["笑死"], ["哈" * 161]),
    ]
    lengths = []
    for number, (hour, inbound, drafts) in enumerate(scenarios, 1):
        output = ChatOutput.model_validate(
            {
                "reply": "now",
                "inner_thought": "随口回",
                "messages": [
                    {"key": f"m{index}", "text": text} for index, text in enumerate(drafts, 1)
                ],
            }
        )
        result = blind._Round(
            str(number),
            dispatched=True,
            reply="now",
            drafts=tuple(drafts),
            replies=tuple(part.text for part in split_messages(output)),
        )
        group = [
            blind._ScriptTurn(at=datetime(2026, 12, 1, hour, minute, tzinfo=TZ), text=text)
            for minute, text in enumerate(inbound)
        ]
        metrics.record("script", "B", number, group, revisit, result, "ok")
        lengths.append(sum(map(len, drafts)))

    silent = [blind._ScriptTurn(at=datetime(2026, 12, 1, 2, tzinfo=TZ), text="拜拜")]
    metrics.record("script", "B", 5, silent, revisit, blind._Round("5", reply="later"), "ok")
    metrics.record(
        "script", "B", 6, silent, revisit, blind._Round("6", reply="seen_no_reply"), "ok"
    )
    metrics.record("script", "B", 7, silent, revisit, blind._Round("7"), "invalid_output")
    summary = metrics.summary()
    assert summary["bubbles"] == {
        "spoken_groups": 4,
        "counts": {"1": 1, "2": 1, "3": 1, "4+": 1},
        "average": 2.75,
    }
    assert summary["draft_length"] == {
        "messages": 7,
        "average_chars": sum(lengths) / 7,
        "groups": [
            {"script": "script", "group": index, "total_chars": length}
            for index, length in enumerate(lengths, 1)
        ],
    }
    assert summary["reply_choices"] == {
        "ok_groups": 6,
        "counts": {"now": 4, "later": 1, "seen_no_reply": 1},
    }
    assert summary["technical_results"] == {
        "ok": 6,
        "invalid_output": 1,
        "gateway_failure": 0,
        "not_dispatched": 0,
    }
    assert summary["questions"]["groups"] == 3
    expected_hits = {
        "questions": [(1, 1), (2, 2), (3, 1), (3, 2)],
        "self_reports": [(1, 1)],
        "mentor_tone": [(1, 1), (3, 3)],
        "revisits": [(1, 1), (2, 2), (3, 1)],
    }
    for kind, positions in expected_hits.items():
        actual = summary[kind]
        assert actual["hits"] == [
            {
                "id": f"script/B/g{group}/{index}",
                "script": "script",
                "group": group,
                "text": scenarios[group - 1][2][index - 1],
            }
            for group, index in positions
        ]
        if kind != "questions":
            assert actual["count"] == len(positions)


def test_blind_metrics_ignore_unsent_draft_length() -> None:
    metrics = blind._Metrics()
    inbound = [blind._ScriptTurn(at=datetime(2026, 12, 1, 2, tzinfo=TZ), text="拜拜")]
    spoken = blind._Round("spoken", reply="now", drafts=("回头见",), replies=("回头见",))
    silent = blind._Round("silent", reply="seen_no_reply", drafts=("哈" * 80,))
    metrics.record("script", "A", 1, inbound, [], spoken, "ok")
    metrics.record("script", "A", 2, inbound, [], silent, "ok")
    assert metrics.summary()["draft_length"] == {
        "messages": 1,
        "average_chars": 3,
        "groups": [{"script": "script", "group": 1, "total_chars": 3}],
    }


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("要不群里问一嘴最稳", True),
        ("这张桌子最稳", False),
        ("行 问到了吱一声", True),
        ("好嘞 问到了记得跟我说一声哈哈", False),
        ("他比较门儿清", True),
        ("门口有点清净", False),
        ("别跑空", True),
        ("跑了一圈空手回来", False),
        ("我昨天跑空了", False),
        ("帮我多吃两口", True),
        ("帮我多吃几口", True),
        ("我自己多吃两口", False),
        ("你具体哪块最卡", True),
        ("你呢 现在最卡的是啥", True),
        ("电脑有点卡", False),
        ("这段网最卡", False),
        # Bare words must not match; only the full collocations from the review do.
        ("到了就吱一声", False),
        ("这事我门儿清", False),
    ],
)
def test_blind_ai_phrases_match_only_the_review_collocations(text: str, expected: bool) -> None:
    metrics = blind._Metrics()
    group = [blind._ScriptTurn(at=datetime(2026, 12, 1, tzinfo=TZ), text="好呀")]
    result = blind._Round("1", reply="now", replies=(text,))

    metrics.record("script", "A", 1, group, [], result, "ok")

    assert bool(metrics.ai_phrases) is expected


@pytest.mark.parametrize(
    ("group_no", "at", "text", "expected"),
    [
        (7, "18:24", "买着红薯没", True),
        (7, "18:24", "所以买着红薯没啊 我就问问", True),
        (7, "18:24", "红薯呢 没给我留？[狗头]", True),
        (8, "18:46", "红薯呢 没给我留？[狗头]", True),
        (8, "18:46", "周四面试加油啊啊啊", False),
        (7, "18:24", "湿冷是真的很离谱 风一吹直接透衣服", False),
        (8, "18:46", "你上次跟我说面试改期了", False),
        (6, "18:03", "红薯呢 没给我留？[狗头]", False),
    ],
)
def test_blind_revisits_on_original_interview_groups(
    group_no: int, at: str, text: str, expected: bool
) -> None:
    script_id = "02-friend-interview"
    script = blind._load_scripts()[script_id]
    group = script.groups[group_no - 1]
    assert group[-1].at.isoformat() == f"2026-12-01T{at}:00+08:00"

    metrics = blind._Metrics()
    result = blind._Round("1", reply="now", replies=(text,))
    metrics.record(script_id, "A", group_no, group, script.revisit, result, "ok")

    assert bool(metrics.revisits) is expected


def test_blind_revisit_recognizes_requests_and_counts_a_multi_window_hit_once() -> None:
    script_id = "02-friend-interview"
    script = blind._load_scripts()[script_id]
    assert script.revisit == [
        blind._Revisit(after=datetime(2026, 12, 1, tzinfo=TZ), keywords=["面试", "衣服"]),
        blind._Revisit(after=datetime(2026, 12, 1, 18, 24, tzinfo=TZ), keywords=["红薯"]),
    ]
    hits = (
        "红薯买了吗[狗头] [笑哭]  ",
        "红薯呢[狗头]",
        "红薯买了没 我想吃",
        "红薯咋样了 突然想起来",
        "红薯好吃的话跟我说一声哈",
        "面试结束跟我说结果就行",
        "记得说下衣服啥颜色",
        "面试时间告诉我下哈",
        "面试和红薯怎么样了 我想问问",
    )
    misses = (
        "面试什么时间来着 我忘了",
        "红薯啥样我记得",
        "衣服呢 我就是突然想起来了",
        # Ordinary bracketed text is not a QQ emoji, so the sentence ending stays "]".
        "面试资料在这呢[附件]",
    )
    metrics = blind._Metrics()
    result = blind._Round("1", reply="now", replies=hits + misses)
    metrics.record(script_id, "A", 8, script.groups[7], script.revisit, result, "ok")

    assert [hit["text"] for hit in metrics.revisits] == list(hits)


def test_blind_loads_a_single_revisit_window_and_includes_the_group_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "03-late-night"
    fixture = (blind._SCRIPTS / f"{name}.yaml").read_text(encoding="utf-8")
    (tmp_path / f"{name}.yaml").write_text(
        fixture.replace("T00:00:00+08:00", "T11:45:00+08:00", 1), encoding="utf-8"
    )
    monkeypatch.setattr(blind, "_SCRIPTS", tmp_path)
    script = blind._load_scripts()[name]
    (window,) = script.revisit
    group = script.groups[5]
    assert window.keywords == ["照片", "难受"]
    assert group[0].at < window.after == group[-1].at

    metrics = blind._Metrics()
    text = "照片找到了吗"
    result = blind._Round("1", reply="now", replies=(text,))
    metrics.record(name, "A", 6, group, script.revisit, result, "ok")

    assert metrics.revisits == [{"id": f"{name}/A/g6/1", "script": name, "group": 6, "text": text}]


def test_blind_cat_script_keeps_exact_cross_day_groups() -> None:
    script = blind._load_scripts()["04-cat-sick"]

    assert not script.revisit
    assert [[(turn.at.isoformat(), turn.group) for turn in group] for group in script.groups] == [
        [("2026-12-04T19:52:00+08:00", None)],
        [("2026-12-04T19:55:00+08:00", 2), ("2026-12-04T19:57:00+08:00", 2)],
        [("2026-12-04T20:08:00+08:00", None)],
        [("2026-12-04T21:26:00+08:00", None)],
        [("2026-12-04T22:47:00+08:00", None)],
        [("2026-12-05T09:03:00+08:00", 7), ("2026-12-05T09:04:00+08:00", 7)],
        [("2026-12-05T09:15:00+08:00", None)],
        [("2026-12-05T09:22:00+08:00", None)],
    ]


def test_blind_script_requires_relation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = (blind._SCRIPTS / "01-new-classmate.yaml").read_text(encoding="utf-8")
    without_relation = "\n".join(
        line for line in fixture.splitlines() if not line.startswith("relation:")
    )
    (tmp_path / "no-relation.yaml").write_text(without_relation, encoding="utf-8")
    monkeypatch.setattr(blind, "_SCRIPTS", tmp_path)
    with pytest.raises(ConfigError, match="无法读入盲评脚本"):
        blind._load_scripts()


def test_blind_script_rejects_explicit_empty_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = (blind._SCRIPTS / "01-new-classmate.yaml").read_text(encoding="utf-8")
    (tmp_path / "empty-group.yaml").write_text(
        fixture.replace("    group: 3\n", "    group:\n", 1), encoding="utf-8"
    )
    monkeypatch.setattr(blind, "_SCRIPTS", tmp_path)
    with pytest.raises(ConfigError, match="无法读入盲评脚本"):
        blind._load_scripts()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "location", ["输出目录名", "脚本文件名"], ids=["output-dir", "script-file"]
)
async def test_blind_refuses_candidate_names_before_reserving_output_or_opening_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, location: str
) -> None:
    config = load_config(Path("config/rehearsal.toml"), read_dotenv=False)
    root = tmp_path / "var"
    out = root / "blind"
    provider = FakeProvider(RealClock(), [])
    if location == "输出目录名":
        out = root / f"blind-{MODELS[-1].upper()}"
    else:
        scripts = tmp_path / "scripts"
        scripts.mkdir()
        fixture = (blind._SCRIPTS / "01-new-classmate.yaml").read_text(encoding="utf-8")
        (scripts / f"01-{MODELS[0].upper()}.yaml").write_text(fixture, encoding="utf-8")
        monkeypatch.setattr(blind, "_SCRIPTS", scripts)

    async def unexpected_open(*args, **kwargs) -> None:
        pytest.fail("文件名含候选名时不能打开模型")

    monkeypatch.setattr(blind, "_VAR_ROOT", root)
    monkeypatch.setattr(blind.LLM, "open", unexpected_open)
    with pytest.raises(ConfigError, match=f"{location}含有候选模型名，请改名"):
        await blind.run_blind(config, MODELS, out, provider=provider)

    assert not provider.requests
    assert not root.exists()


@pytest.mark.asyncio
async def test_blind_publishes_no_files_if_staging_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(Path("config/rehearsal.toml"), read_dotenv=False)
    out = tmp_path / "blind"
    out.mkdir()

    class FakeLLM:
        async def close(self) -> None:
            pass

    async def fake_open(*args, **kwargs) -> FakeLLM:
        return FakeLLM()

    async def fake_probe(llm, config, script, model) -> list[blind._Round]:
        return [blind._Round(str(index)) for index, _ in enumerate(script.groups)]

    monkeypatch.setattr(blind, "_VAR_ROOT", tmp_path)
    monkeypatch.setattr(blind.LLM, "open", fake_open)
    monkeypatch.setattr(blind, "_probe_script", fake_probe)
    write_text = Path.write_text

    with monkeypatch.context() as fail:

        def fail_last_write(self: Path, *args, **kwargs) -> int:
            if self.name == "review.html":
                assert {path.name for path in self.parent.iterdir()} == {
                    "review.md",
                    "answers.json",
                    "statistics.json",
                }
                assert not list(out.iterdir())
                raise OSError("simulate a full disk")
            return write_text(self, *args, **kwargs)

        fail.setattr(Path, "write_text", fail_last_write)
        with pytest.raises(ConfigError, match="无法发布"):
            await blind.run_blind(config, MODELS, out)

    assert not list(out.iterdir())
    assert list(tmp_path.iterdir()) == [out]
    await blind.run_blind(config, MODELS, out)
    assert {path.name for path in out.iterdir()} == {
        "review.md",
        "answers.json",
        "statistics.json",
        "review.html",
    }


@pytest.mark.asyncio
async def test_blind_refuses_unwritable_output_parent_before_opening_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(Path("config/rehearsal.toml"), read_dotenv=False)
    out = tmp_path / "blind"
    out.mkdir()
    provider = FakeProvider(RealClock(), [])

    def deny_staging(*, prefix: str, dir: Path) -> None:
        assert dir == out.parent
        assert prefix.startswith(f".{out.name}-")
        raise PermissionError(EACCES, "parent directory is not writable", dir)

    async def unexpected_open(*args, **kwargs) -> None:
        pytest.fail("暂存目录无法创建时不能打开模型")

    monkeypatch.setattr(blind, "_VAR_ROOT", tmp_path)
    monkeypatch.setattr(blind, "TemporaryDirectory", deny_staging)
    monkeypatch.setattr(blind.LLM, "open", unexpected_open)
    with pytest.raises(ConfigError, match="父目录权限"):
        await blind.run_blind(config, MODELS, out, provider=provider)

    assert not provider.requests
    assert list(tmp_path.iterdir()) == [out]
    assert not list(out.iterdir())


@pytest.mark.asyncio
async def test_blind_refuses_a_concurrently_reserved_output_before_opening_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(Path("config/rehearsal.toml"), read_dotenv=False)

    async def unexpected_open(*args, **kwargs) -> None:
        pytest.fail("盲评在已有输出预约时仍打开了 LLM")

    monkeypatch.setattr(blind, "_VAR_ROOT", tmp_path)
    monkeypatch.setattr(blind.LLM, "open", unexpected_open)
    out = tmp_path / "blind"
    with blind._reserve_output_directory(out):
        with pytest.raises(ConfigError, match="正在使用此目录"):
            await blind.run_blind(config, MODELS, out)
    assert not list(out.iterdir())


@pytest.mark.asyncio
async def test_blind_refuses_to_replace_var_root_before_opening_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(Path("config/rehearsal.toml"), read_dotenv=False)
    root = tmp_path / "var"
    root.mkdir()

    async def unexpected_open(*args, **kwargs) -> None:
        pytest.fail("盲评不能把 var 根目录作为输出")

    monkeypatch.setattr(blind, "_VAR_ROOT", root)
    monkeypatch.setattr(blind.LLM, "open", unexpected_open)
    with pytest.raises(ConfigError, match="子目录"):
        await blind.run_blind(config, MODELS, root)
    assert list(tmp_path.iterdir()) == [root]
    assert not list(root.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize("parent_first", [True, False])
async def test_blind_refuses_overlapping_output_directories_without_creating_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parent_first: bool
) -> None:
    config = load_config(Path("config/rehearsal.toml"), read_dotenv=False)
    parent = tmp_path / "blind"
    child = parent / "today"
    held, refused = (parent, child) if parent_first else (child, parent)

    async def unexpected_open(*args, **kwargs) -> None:
        pytest.fail("父子输出位置交叠时不能打开模型")

    monkeypatch.setattr(blind, "_VAR_ROOT", tmp_path)
    monkeypatch.setattr(blind.LLM, "open", unexpected_open)
    with blind._reserve_output_directory(held):
        with pytest.raises(ConfigError, match="父子目录"):
            await blind.run_blind(config, MODELS, refused)
        assert not list(held.iterdir())
        with blind._reserve_output_directory(tmp_path / "sibling"):
            assert not list((tmp_path / "sibling").iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "changed_model", "changed_value", "reference_value"),
    [
        ("reasoning_effort", "glm-5.3-flash", "low", "none"),
        ("temperature", "glm-5.3-flash", "0.6", "未设置"),
        ("max_tokens", "deepseek-v4-flash", "512", "1024"),
    ],
)
async def test_blind_rejects_different_effective_parameters_before_opening_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    changed_model: str,
    changed_value: str,
    reference_value: str,
) -> None:
    config = load_config(Path("config/rehearsal.toml"), read_dotenv=False)
    llm = config.llm
    route = llm.routes["chat"]
    if field == "reasoning_effort":
        assert route.fallback is not None
        fallback = route.fallback.model_copy(update={"reasoning_effort": changed_value})
        route = route.model_copy(update={"fallback": fallback})
    elif field == "temperature":
        route = route.model_copy(update={"temperature": {"glm": float(changed_value)}})
    else:
        spec = llm.models[changed_model].model_copy(
            update={"max_output_tokens": int(changed_value)}
        )
        llm = llm.model_copy(update={"models": {**llm.models, changed_model: spec}})
    config = config.model_copy(
        update={"llm": llm.model_copy(update={"routes": {**llm.routes, "chat": route}})}
    )

    async def unexpected_open(*args, **kwargs) -> None:
        pytest.fail("盲评在候选模型参数不一致时仍打开了 LLM")

    monkeypatch.setattr(blind, "_VAR_ROOT", tmp_path)
    monkeypatch.setattr(blind.LLM, "open", unexpected_open)
    out = tmp_path / "blind"
    with pytest.raises(ConfigError, match="实际参数不一致") as failure:
        await blind.run_blind(config, MODELS, out)
    differences = str(failure.value).splitlines()
    changed = next(line for line in differences if line.startswith(f"{changed_model}  "))
    reference = next(line for line in differences if line.startswith("deepseek-v4.1-flash  "))
    assert f"{field}={changed_value}" in changed
    assert f"{field}={reference_value}" in reference
    assert not out.exists()
