from json import dumps
from pathlib import Path
from re import DOTALL, findall, search
from shutil import which
from subprocess import run

import pytest

_PAGE = Path("src/human/runtime/blind_review.html")
_JSC = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")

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


def _run_page(tmp_path: Path, data: dict[str, object], assertions: str) -> str:
    binary = which("jsc") or which(str(_JSC)) or which("node")
    if binary is None:
        pytest.skip("The blind review page requires JavaScriptCore (jsc) or Node.js (node).")
    page = _PAGE.read_text(encoding="utf-8")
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
