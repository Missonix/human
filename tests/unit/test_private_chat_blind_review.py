from collections.abc import Callable, Sequence
from html import escape
from html.parser import HTMLParser
from json import dumps, loads
from pathlib import Path
from re import DOTALL, findall, search
from shutil import which
from subprocess import run

import pytest
from markdown_it import MarkdownIt
from pydantic import BaseModel

from human.config import Config, load_config
from human.core.clock import RealClock
from human.core.errors import LLMUnavailable
from human.llm.provider import Message
from human.llm.service import LLMResult
from human.mind.group_chat import GroupMemberOutput
from human.runtime import blind_group

_PAGE = Path("src/human/runtime/blind_review.html")
_JSC = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")


class _VisibleText(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "br":
            self.parts.append("\n")


# The page needs only these DOM operations for keyboard and click handlers.
_DOM = """
class Node {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.attrs = {};
    this.dataset = {};
    this.handlers = {};
    this.disabled = false;
  }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  set textContent(text) { this.replaceChildren(text); }
  get textContent() { return this.children.map((child) =>
    child instanceof Node ? child.textContent : String(child)).join(''); }
  setAttribute(key, value) {
    this.attrs[key] = String(value);
    if (key.startsWith('data-')) this.dataset[key.slice(5)] = value;
  }
  addEventListener(event, handler) { this.handlers[event] = handler; }
  focus() {}
  click() { if (!this.disabled) this.handlers.click(); }
  querySelectorAll(selector) {
    const match = /^(?:(\\w+)|\\.([\\w-]+))?(?:\\[([\\w-]+)="([^"]+)"\\])?(:not\\(:disabled\\))?$/.exec(selector);
    if (!match) throw new Error('Unsupported selector: ' + selector);
    const [, tag, cls, attr, value, enabled] = match;
    const result = [];
    for (const child of this.children) {
      if (!(child instanceof Node)) continue;
      if ((!tag || child.tag === tag) && (!cls || child.attrs.class?.split(' ').includes(cls))
        && (!attr || child.attrs[attr] === value) && (!enabled || !child.disabled)) result.push(child);
      result.push(...child.querySelectorAll(selector));
    }
    return result;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0]; }
}
const roots = new Map(ids.map((id) => [id, new Node('root')]));
const document = {
  getElementById: (id) => roots.get(id),
  createElement: (tag) => new Node(tag),
};
const get = document.getElementById;
get('blind-data').textContent = JSON.stringify(inputData);
const localStorage = { getItem: () => null, setItem: () => {} };
const transcript = get('transcript');
const versionTabs = get('version-tabs');
const result = get('result');
const named = (node, name) => node.querySelector(`button[aria-label="${name}"]`);
const textButton = (node, text) => node.querySelectorAll('button').find((b) => b.textContent === text);
const mode = (text) => textButton(get('modes'), text).click();
const check = (condition, message) => { if (!condition) throw new Error(message); };
const writeResult = typeof print === 'function' ? print : console.log;
"""


def _run_page(
    tmp_path: Path, data: dict[str, object], assertions: str, *, page_path: Path = _PAGE
) -> str:
    binary = which("jsc") or which(str(_JSC)) or which("node")
    if binary is None:
        pytest.skip("The blind review page requires JavaScriptCore (jsc) or Node.js (node).")
    page = page_path.read_text(encoding="utf-8")
    script = search(r"<script>\s*(.*?)\s*</script>", page, DOTALL)
    assert script is not None
    ids = findall(r'\bid="([^"]+)"', page)
    harness = tmp_path / "page.js"
    harness.write_text(
        f"const inputData = {dumps(data, ensure_ascii=False)};\nconst ids = {dumps(ids)};\n"
        f"{_DOM}\n{script[1]}\n{assertions}\n",
        encoding="utf-8",
    )
    execution = run([binary, str(harness)], capture_output=True, text=True, timeout=10, check=False)
    assert execution.returncode == 0, execution.stdout + execution.stderr
    return execution.stdout.strip()


def test_interactive_review_compares_beats_and_exports_marked_decisions(tmp_path: Path) -> None:
    start = "2026-12-14T23:00:00+08:00"
    reconsider = "2026-12-14T23:15:00+08:00"
    next_day_reconsider = "2026-12-15T00:40:00+08:00"
    late = "2026-12-15T01:00:00+08:00"
    script_id = "i01-case"
    letters = list("ABCDE")

    def item(kind: str, beat: str, at: str, text: str, **fields: object) -> dict[str, object]:
        return {"kind": kind, "beat_id": beat, "at": at, "text": text, **fields}

    data = {
        "mode": "interactive",
        "run_id": "test-review",
        "letters": letters,
        "scripts": [
            {
                "id": script_id,
                "title": "选修课勘误",
                "peer": "林宇",
                "relation": "同学",
                "shared_context": "在同一个选修课群",
                "beats": [
                    {"id": "b1", "label": "群里发了资料勘误", "at": start},
                    {"id": "b2", "label": "忙完后晚回", "at": late},
                ],
                "versions": {
                    "A": {
                        "peer_aborted": False,
                        "items": [
                            item("cue", "b1", start, "资料发错了"),
                            item(
                                "character_decision",
                                "b1",
                                start,
                                "选择晚15分钟再想",
                                id=f"{script_id}/A/b1/decision",
                            ),
                            item(
                                "character_message",
                                "b1",
                                reconsider,
                                "第3题勘误了诶",
                                id=f"{script_id}/A/b1:re/m1",
                                index=1,
                                attempt_kind="reconsider",
                            ),
                            item("gap", "b2", late, "次日"),
                            item("peer_message", "b2", late, "刚看到 多谢"),
                        ],
                    },
                    "B": {
                        "peer_aborted": False,
                        "items": [
                            item(
                                "character_decision",
                                "b1",
                                start,
                                "选择不发",
                                id=f"{script_id}/B/b1/decision",
                            )
                        ],
                    },
                    "C": {
                        "peer_aborted": False,
                        "items": [
                            item(
                                "character_decision",
                                "b1",
                                start,
                                "选择晚100分钟再想",
                                id=f"{script_id}/C/b1/decision",
                            ),
                            item(
                                "gap", "b1", next_day_reconsider, "次日", attempt_kind="reconsider"
                            ),
                            item(
                                "cue",
                                "b1",
                                next_day_reconsider,
                                "现在到了你上次决定晚点再想的时间。",
                                attempt_kind="reconsider",
                            ),
                            item(
                                "character_message",
                                "b1",
                                next_day_reconsider,
                                "我看到群里的勘误了",
                                id=f"{script_id}/C/b1:re/m1",
                                index=1,
                                attempt_kind="reconsider",
                            ),
                        ],
                    },
                    "D": {
                        "peer_aborted": True,
                        "items": [item("peer_failed", "b2", late, "对方生成失败，本段中止")],
                    },
                    "E": {"peer_aborted": False, "items": []},
                },
            }
        ],
    }
    output = _run_page(
        tmp_path,
        data,
        """
check(!get('script-context').hidden && get('script-context').textContent.includes('选修课群'), 'shared context missing');
check(transcript.textContent.indexOf('资料发错了') < transcript.textContent.indexOf('选择晚15分钟再想'), 'cue order');
check(transcript.textContent.indexOf('23:15 · 复议') < transcript.textContent.indexOf('林宇 · 01:00'), 'time order');
const peer = transcript.querySelector('[data-kind="peer_message"]');
check(peer.querySelectorAll('button').length === 0, 'peer message can be marked');
const overnightMessage = 'i01-case/C/b1:re/m1';
function replyTime(container, messageId) {
  return container.querySelectorAll('[data-kind="character_message"]')
    .find((line) => line.querySelector(`[data-message-id="${messageId}"]`)).querySelector('time');
}
named(versionTabs, '版本 C').click();
check(transcript.querySelectorAll('.day').some((day) => day.textContent === '2026-12-15'), 'read mode lost the day heading');
check(replyTime(transcript, overnightMessage).textContent === '姜海怡 · 00:40 · 复议', 'read mode changed reply timestamp');
named(versionTabs, '版本 A').click();
mode('并排对比');
const compare = (n) => transcript.querySelector(`table[aria-label="${n} 个版本并排对比"]`);
check(compare(3), 'three versions selected by default');
check(compare(3).querySelectorAll('[data-beat="b1"]').length === 1, 'beat was not aligned');
const firstBeat = compare(3).querySelector('[data-beat="b1"]');
check(replyTime(firstBeat, 'i01-case/A/b1:re/m1').textContent === '姜海怡 · 23:15 · 复议', 'same-day reconsideration lost its short timestamp');
const overnight = replyTime(firstBeat, overnightMessage);
check(overnight.textContent === '姜海怡 · 12-15 00:40 · 复议', 'comparison lost the cross-day reconsideration date');
check(overnight.attrs.datetime === '2026-12-15T00:40:00+08:00', 'comparison changed the actual reconsideration time');
named(versionTabs, '版本 C').click();
check(compare(2), 'two versions can be compared');
named(versionTabs, '版本 D').click();
named(versionTabs, '版本 E').click();
check(compare(4), 'four versions can be compared');
check(compare(4).textContent.includes('对方生成失败，本段中止'), 'missing peer failure');
check(!compare(4).querySelector('[aria-label="给版本 D 打分"]'), 'peer failure is scorable');
textButton(versionTabs, '全选').click();
check(compare(5), 'all versions can be compared');
textButton(versionTabs, '恢复自选').click();
check(compare(4), 'custom selection was lost');
named(compare(4).querySelector('[aria-label="给版本 A 打分"]'), '4 分').click();
named(compare(4).querySelector('[aria-label="给版本 B 打分"]'), '3 分').click();
const note = compare(4).querySelector('tfoot').querySelector('textarea');
note.value = '晚回的节奏自然';
note.handlers.input();
const decision = transcript.querySelector('[data-message-id="i01-case/A/b1/decision"]');
decision.querySelector('button[data-kind="up"]').click();
const wait = decision.querySelectorAll('label').find((label) => label.textContent === '等待有分寸');
wait.querySelector('input').checked = true;
wait.querySelector('input').handlers.change();
const reason = decision.querySelector('textarea');
reason.value = '先等一下合适';
reason.handlers.input();
decision.querySelector('button[data-kind="down"]').click();
check(!decision.textContent.includes('等待有分寸'), 'thumb-down kept an up tag');
const cold = decision.querySelectorAll('label').find((label) => label.textContent === '该主动却冷漠');
cold.querySelector('input').checked = true;
cold.querySelector('input').handlers.change();
const message = transcript.querySelector('[data-message-id="i01-case/A/b1:re/m1"]');
message.querySelector('button[data-kind="up"]').click();
const share = message.querySelectorAll('label').find((label) => label.textContent === '主动分享合乎关系');
share.querySelector('input').checked = true;
share.querySelector('input').handlers.change();
mode('整段读');
named(versionTabs, '版本 B').click();
check(transcript.textContent.includes('选择不发') && !transcript.textContent.includes('刚看到 多谢'), 'versions mixed');
writeResult(result.value);
""",
    )
    assert output.splitlines() == [
        "姜姜私聊盲评 test-review",
        "评分（1 = 一眼 AI，5 = 就是真人）",
        f"{script_id}：A=4 B=3 C=— D=中止 E=—",
        "逐条标记",
        f"👎 {script_id} b1 A 选择晚15分钟再想［该主动却冷漠］原因：先等一下合适",
        f"👍 {script_id} b1（复议） A 第1条「第3题勘误了诶」［主动分享合乎关系］",
        "版本备注",
        f"{script_id} A：晚回的节奏自然",
    ]
    # answers.json keys are precisely the exported script ID and version letter.
    answers = {script_id: dict(zip(letters, ["m3", "m4", "m2", "m1", "m5"], strict=True))}
    for line in output.splitlines()[4:6]:
        _, script, _, letter, *_ = line.split()
        assert answers[script][letter] == "m3"


def test_static_review_keeps_original_modes_and_mark_export(tmp_path: Path) -> None:
    at = "2026-12-14T10:00:00+08:00"
    data = {
        "run_id": "legacy",
        "letters": ["A", "B"],
        "scripts": [
            {
                "id": "01-static",
                "title": "静态测试",
                "peer": "林宇",
                "relation": "同学",
                "groups": [
                    {
                        "number": 1,
                        "inbound": [{"at": at, "text": "原来是这样"}],
                        "versions": {
                            "A": {"status": "reply", "messages": [{"id": "reply", "text": "对呀"}]},
                            "B": {
                                "status": "silent",
                                "messages": [{"id": "silence", "text": "（本组暂未回复）"}],
                            },
                        },
                    },
                ],
            },
        ],
    }
    output = _run_page(
        tmp_path,
        data,
        """
check(!textButton(get('modes'), '并排对比'), 'legacy navigation changed');
check(transcript.textContent.includes('林宇 · 10:00'), 'original inbound missing');
mode('逐轮对比');
check(versionTabs.hidden, 'static comparison version bar visible');
const reply = transcript.querySelector('[data-message-id="reply"]');
reply.querySelector('button[data-kind="up"]').click();
check(!reply.textContent.includes('等待有分寸'), 'interactive tag in static review');
const positive = reply.querySelectorAll('label').find((label) => label.textContent === '语气自然');
positive.querySelector('input').checked = true;
positive.querySelector('input').handlers.change();
const silence = transcript.querySelector('[data-message-id="silence"]');
silence.querySelector('button[data-kind="down"]').click();
writeResult(result.value);
""",
    )
    assert output.splitlines() == [
        "姜姜私聊盲评 legacy",
        "逐条标记",
        "👍 01-static 第1组 A 第1条「对呀」［语气自然］",
        "👎 01-static 第1组 B 未回复",
    ]


@pytest.mark.asyncio
async def test_group_review_renders_and_copies_actual_published_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "published-group.yaml").write_text(
        """\
title: 表单校对群
shared_context: 大家正在检查表单页码
members:
  - member_id: chen
    display_name: 陈宇
    public_relation: 同班同学
    persona: 简要描述自己查看文件时遇到的问题。
    member_relations: {}
  - member_id: lin
    display_name: 林宁
    public_relation: 同班同学
    persona: 确认页码后用一句话通知群里。
    member_relations: {}
  - member_id: chenhang
    display_name: 陈宇航
    public_relation: 同班同学
    persona: 有新消息时先看清楚文件名。
    member_relations: {}
beats:
  - id: b1
    label: 检查页码
    at: "2026-12-14T23:55:00+08:00"
    speaker_id: chenhang
    motivation: 提醒群友查看旧版表单。
    opportunity: public_topic
  - id: b2
    label: 新版表单
    at: "2026-12-15T00:25:00+08:00"
    speaker_id: lin
    motivation: 收到更正后向群里更新页码。
    opportunity: public_topic
""",
        encoding="utf-8",
    )
    models = ("deepseek-v4-pro", "mimo-v2.6-flash", "kimi-k2.7-code")
    initial_message = "群里原文\n\n      &#64;陈宇"
    abort_branch_message = "我晚些再去确认"
    updated_message = "@陈宇航 修正版用第三页 &#64;陈宇 在吗"
    reconsideration_message = "📋 @陈宇@林宁 我这边能看到"
    candidate_calls: dict[str, int] = {}

    class FakeLLM:
        async def probe(
            self,
            *,
            model: str,
            output: type[BaseModel],
            messages: Sequence[Message],
            on_dispatched: Callable[[], None],
            **_: object,
        ) -> LLMResult[BaseModel]:
            on_dispatched()
            prompt = messages[-1]["content"]
            assert isinstance(prompt, str)
            fields: dict[str, object]
            if issubclass(output, GroupMemberOutput):
                if abort_branch_message in prompt:
                    raise LLMUnavailable()
                if dumps(initial_message, ensure_ascii=False) in prompt:
                    fields = {
                        "reply": "now",
                        "messages": [
                            {"key": "update", "text": updated_message, "mentions": ["陈宇"]}
                        ],
                    }
                else:
                    fields = {
                        "reply": "now",
                        "messages": [
                            {"key": "opening", "text": initial_message, "mentions": ["陈宇"]}
                        ],
                    }
            else:
                call = candidate_calls[model] = candidate_calls.get(model, 0) + 1
                fields = {"inner_thought": "看一下群里发的内容"}
                if model == models[2]:
                    fields.update(reply="now", messages=[abort_branch_message])
                elif call == 1:
                    fields.update(reply="later", later_minutes=10, messages=[])
                elif call == 2:
                    fields.update(
                        reply="now",
                        messages=[
                            {
                                "key": "first",
                                "text": reconsideration_message,
                                "reply_to": "#1",
                                "mentions": ["陈宇", "林宁", "陈宇航"]
                                if model == models[0]
                                else [],
                            }
                        ],
                    )
                else:
                    fields.update(reply="seen_no_reply", messages=[])
            return LLMResult(output.model_validate(fields), model, (), False)

        async def close(self) -> None:
            pass

    async def fake_open(*_: object, **__: object) -> FakeLLM:
        return FakeLLM()

    async def empty_billing(
        config: Config, clock: RealClock, trace_ids: list[str]
    ) -> dict[str, object]:
        return {}

    output_root = tmp_path / "blind"
    out = output_root / "test-group-review"
    monkeypatch.setattr(blind_group, "_SCRIPTS", scripts)
    monkeypatch.setattr(blind_group, "_VAR_ROOT", output_root)
    monkeypatch.setattr(blind_group.LLM, "open", fake_open)
    monkeypatch.setattr(blind_group, "_read_billing", empty_billing)
    config = load_config(Path("config/rehearsal.toml"), read_dotenv=False)
    await blind_group.run_blind_group(config, models, out)

    page = out / "review.html"
    payload = search(
        r'<script id="blind-data" type="application/json">(.*?)</script>',
        page.read_text(encoding="utf-8"),
    )
    assert payload is not None
    data = loads(payload[1])
    assert (data["mode"], data["conversation_kind"]) == ("interactive", "group")
    answers = loads((out / "answers.json").read_text(encoding="utf-8"))
    letters = {model: letter for letter, model in answers["published-group"].items()}
    successful = sorted(letters[model] for model in models[:2])
    formal = letters[models[0]]
    aborted = letters[models[2]]

    output = _run_page(
        tmp_path,
        data,
        """
const source = inputData.scripts[0];
const good = inputData.letters.filter((letter) => !source.versions[letter].peer_aborted);
const failed = inputData.letters.find((letter) => source.versions[letter].peer_aborted);
check(good.length === 2 && failed, 'fake group run did not publish both outcome types');
const formal = good.find((letter) => source.versions[letter].items.some((item) =>
  item.kind === 'character_message' && item.mentions.includes('陈宇')));
check(formal, 'the formal candidate mention was not published');
check(document.title === '姜姜群聊盲评' && get('review-title').textContent === document.title, 'group title missing');
check(get('failure-note').textContent.includes('群友生成失败'), 'group failure guidance missing');
const choose = (letter) => named(versionTabs, `版本 ${letter}`).click();
const reply = (scope, letter) => scope.querySelector(`[data-message-id="published-group/${letter}/b1:re/m1"]`);
const groupLine = (scope, letter) => scope.querySelectorAll('[data-kind="character_message"]')
  .find((line) => reply(line, letter));
function checkReply(scope, letter) {
  const line = groupLine(scope, letter);
  check(line, 'missing uniquely identifiable reconsideration reply');
  const time = line.querySelector('time');
  check(time.textContent === '姜海怡 · #2 · 12-15 00:05 · 复议', 'reconsideration displayed at the wrong date or time');
  check(time.attrs.datetime === '2026-12-15T00:05:00+08:00', 'reconsideration datetime changed');
  const bubble = line.querySelector('.bubble');
  check(bubble.querySelector('.reply-preview').textContent === '↪ #1 陈宇航：群里原文\\n\\n      &#64;陈宇', 'reply preview lost its actual target text');
  const body = bubble.querySelector('.bubble-body');
  check(body.textContent === '📋 @陈宇@林宁 我这边能看到', 'matching speech differs between versions');
  const inline = body.querySelectorAll('.structured-mention');
  const prefix = bubble.querySelector('.structured-mentions');
  if (letter === formal) {
    check(inline.map((badge) => badge.textContent).join(' ') === '@陈宇 @林宁', 'formal inline mentions were not highlighted');
    check(inline.every((badge) => badge.attrs.title === '正式提醒'), 'inline mentions lost the formal reminder label');
    check(prefix?.textContent === '@陈宇航', 'formal standalone reminder is missing or duplicated');
  } else {
    check(inline.length === 0 && !prefix, 'hand-typed mention was styled as a formal reminder');
  }
  check((bubble.textContent.match(/@陈宇(?!航)/g) ?? []).length === 1, 'mention repeated despite existing in the body');
}
for (const letter of good) {
  choose(letter);
  checkReply(transcript, letter);
}
const inbound = transcript.querySelectorAll('[data-kind="peer_message"]');
check(inbound[0].querySelector('time').textContent === '陈宇航 · #1 · 23:55', 'first member name and number missing');
check(inbound[0].querySelector('.bubble-body').textContent === '群里原文\\n\\n      &#64;陈宇', 'multiline body was changed');
check(inbound[0].querySelectorAll('.structured-mention').map((badge) => badge.textContent).join(' ') === '@陈宇', 'multiline body has an incorrect formal reminder');
check(inbound[1].querySelector('time').textContent === '林宁 · #3 · 00:25', 'second member name and number missing');
check(inbound[1].querySelector('.structured-mentions').textContent === '@陈宇', 'a different name with the same prefix hid the reminder');
check(!inbound[1].querySelector('.bubble-body').querySelector('.structured-mention'), 'a longer hand-typed name was highlighted as the shorter formal name');
check(inbound[1].querySelector('.bubble-body').textContent === '@陈宇航 修正版用第三页 &#64;陈宇 在吗', 'literal entity text became another mention');
check(inbound.every((line) => line.querySelectorAll('button').length === 0), 'group member bubble is markable');
choose(good[0]);
reply(transcript, good[0]).querySelector('button[data-kind="up"]').click();
choose(failed);
check(transcript.textContent.includes('我晚些再去确认') && transcript.textContent.includes('群友生成失败'), 'aborted transcript lost its sent history or failure');
check(transcript.querySelectorAll('button').length === 0, 'aborted group version has scoring controls');
mode('并排对比');
const comparison = transcript.querySelector('table[aria-label="3 个版本并排对比"]');
check(comparison, 'the real group versions were not rendered side by side');
checkReply(comparison, good[0]);
checkReply(comparison, good[1]);
check(!comparison.querySelector(`[aria-label="给版本 ${failed} 打分"]`), 'aborted version can be scored in comparison');
check(!comparison.querySelector(`[data-message-id="published-group/${failed}/b1/m1"]`), 'aborted bubble can be marked in comparison');
check(reply(comparison, good[0]).querySelector('button[data-kind="up"]').attrs['aria-pressed'] === 'true', 'first version mark was lost');
const secondMark = reply(comparison, good[1]).querySelector('button[data-kind="down"]');
check(secondMark.attrs['aria-pressed'] === 'false', 'first version mark affected the second version');
secondMark.click();
check(reply(comparison, good[0]).querySelector('button[data-kind="down"]').attrs['aria-pressed'] === 'false', 'second version mark affected the first version');
named(comparison.querySelector(`[aria-label="给版本 ${good[0]} 打分"]`), '4 分').click();
let copied;
const navigator = { clipboard: { writeText(value) { copied = value; } } };
get('copy-result').click();
check(copied === result.value, 'copy did not use the visible scoring result');
writeResult(copied);
""",
        page_path=page,
    )
    scores = {successful[0]: "4", successful[1]: "—", aborted: "中止"}
    marked_text = f"#2 第1条「{reconsideration_message}」 · 回复 #1（陈宇航）"
    directions = {
        letter: " · 提醒：陈宇、林宁、陈宇航" if letter == formal else "" for letter in successful
    }
    assert output.splitlines() == [
        "姜姜群聊盲评 test-group-review",
        "评分（1 = 一眼 AI，5 = 就是真人）",
        "published-group：" + " ".join(f"{letter}={scores[letter]}" for letter in "ABC"),
        "逐条标记",
        f"👍 published-group b1（复议） {successful[0]} {marked_text}{directions[successful[0]]}",
        f"👎 published-group b1（复议） {successful[1]} {marked_text}{directions[successful[1]]}",
    ]

    markdown = (out / "review.md").read_text(encoding="utf-8")
    assert markdown.startswith("# 姜姜群聊盲评\n")
    sections = {section[0]: section for section in markdown.split("\n### 版本 ")[1:]}
    for letter in successful:
        section = sections[letter]
        assert f"- 2026-12-15 00:25 #3 林宁　`@陈宇` {escape(updated_message)}" in section
        assert "检查页码（复议）" in section
        display = (
            f"`@陈宇航` {reconsideration_message.replace('@陈宇@林宁', '`@陈宇@林宁`')}"
            if letter == formal
            else reconsideration_message
        )
        assert f"- 2026-12-15 00:05 #2 姜海怡　{display}" in section
        assert len(findall(r"@陈宇(?!航)", section)) == 3
        assert section.count("`@陈宇`") == 2
        assert section.count("`@陈宇航`") == (1 if letter == formal else 0)
        assert section.count("@林宁") == 1
        rendered = MarkdownIt("commonmark").render(section)
        assert f"<code>@陈宇</code> {escape(updated_message)}" in rendered
        visible = _VisibleText()
        visible.feed(rendered)
        text = "".join(visible.parts).replace("\u00a0", " ")
        assert f"#1 陈宇航　@陈宇 {initial_message}" in text
        assert f"↪ #1 陈宇航：{initial_message}" in text
        assert rendered.count("<code>@陈宇</code>") == 2
        assert "<pre>" not in rendered
    assert abort_branch_message in sections[aborted] and "群友生成失败" in sections[aborted]
    assert "评分 ______" not in sections[aborted]

    stats = loads((out / "statistics.json").read_text(encoding="utf-8"))
    by_letter = {chain["letter"]: chain for chain in stats["chains"]}
    for letter in successful:
        candidate = by_letter[letter]["direction_usage"]["candidate"]
        assert candidate == {
            "reply_to": 1,
            "mentions": int(letter == formal),
            "mention_targets": 3 if letter == formal else 0,
        }
        assert by_letter[letter]["normalizations"]["candidate"]["plain_text_at_only"] == (
            0 if letter == formal else 2
        )
