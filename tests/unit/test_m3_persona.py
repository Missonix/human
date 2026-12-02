from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, date, datetime
from importlib.resources import files
from pathlib import Path
from shutil import copytree
from typing import NamedTuple

import pytest
from yaml import safe_load

from human.core.errors import ConfigError
from human.persona import (
    CharacterPackError,
    FactEntry,
    all_facts_at,
    check_key_facts,
    facts_at,
    load_character,
    render_world_context,
)
from human.persona import pack as pack_module
from human.persona.provisional import CORE_PERSONA

pytestmark = pytest.mark.unit

CHARACTER_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/characters"
_PROMPT_FIELDS = {
    "title",
    "shared_context",
    "context",
    "setting",
    "relation",
    "peer_relation",
    "peer_persona",
    "public_relation",
    "persona",
    "text",
    "cue",
    "situation",
    "initiate_situation",
    "motivation",
}


def _at(value: str) -> datetime:
    return datetime.fromisoformat(f"{value}+08:00")


class _Snapshot(NamedTuple):
    character_slug: str
    world_progress_at: datetime
    facts: tuple[FactEntry, ...]


def test_jiang_fixed_prefix_is_the_approved_legacy_revision() -> None:
    paragraphs = CORE_PERSONA.split("\n\n")
    paragraphs[0] = (
        paragraphs[0]
        .replace("，22 岁", "")
        .replace("，现在是大四上学期", "")
        .replace("你住宿舍，四人间，上床下桌", "你在学校住四人间宿舍，上床下桌")
    )
    del paragraphs[3]
    voice = load_character().voice
    assert voice.fixed_system_prefix.encode("utf-8") == "\n\n".join(paragraphs).encode("utf-8")


def test_origin_context_preserves_the_removed_current_life_paragraph() -> None:
    pack = load_character()
    context = render_world_context(
        pack, _Snapshot(pack.voice.slug, pack.origin_at, pack.facts.initial)
    )

    assert "22 岁" in context
    assert "现在是大四上学期" in context
    assert "你现在住学校宿舍" in context
    assert context.endswith(CORE_PERSONA.split("\n\n")[3])


def test_character_resources_match_portrait_anchors() -> None:
    portrait = Path("docs/character/jiang-haiyi.md").read_text(encoding="utf-8")
    pack = load_character()
    assert (pack.voice.display_name, pack.nickname, pack.location.city) == (
        "姜海怡",
        "姜姜",
        "杭州",
    )
    assert all(
        anchor in portrait
        for anchor in (pack.voice.display_name, pack.nickname, pack.location.city)
    )
    assert pack.birthday == date(2004, 10, 17) and "2004 年 10 月 17 日" in portrait
    assert pack.origin_at == _at("2026-11-26T00:00")
    assert pack.voice.self_member_id == "jiang-haiyi"
    assert pack.voice.group_member_aliases == ("jiang",)
    assert (pack.location.latitude, pack.location.longitude) == (30.2936, 119.9912)
    assert pack.calendar.weekend_home is not None
    assert pack.calendar.weekend_home.every_weeks == 2 and "两周回一次" in portrait
    assert pack.body.period_cycle_days == 30 and "周期约 30 天" in portrait
    assert pack.slang.regional_words == {"嫑": "不要"} and '"嫑"（不要）' in portrait
    assert pack.slang.emoji["微笑"] == "阴阳怪气" and "只用来表示阴阳怪气" in portrait
    assert all(person.display_name in portrait for person in pack.npcs)
    exam = next(event for event in pack.calendar.events if event.key == "cet6_exam")
    assert (exam.start_at, exam.end_at) == (_at("2026-12-12T15:00"), _at("2026-12-12T17:25"))
    assert exam.hard and "15:00–17:25" in portrait


def _scan_text(value: str) -> str:
    return re.sub(r"[^\w]+", "", value.casefold())


def _prompt_fields(data: object) -> Iterator[tuple[str, str]]:
    if isinstance(data, list):
        for item in data:
            yield from _prompt_fields(item)
    if isinstance(data, dict):
        for field, value in data.items():
            if field in _PROMPT_FIELDS and isinstance(value, str):
                yield field, value
            elif field == "member_relations" and isinstance(value, dict):
                yield from (
                    (field, relation) for relation in value.values() if isinstance(relation, str)
                )
            else:
                yield from _prompt_fields(value)


def _assert_no_persona_collision(persona: str, script_name: str, script: object) -> Counter[str]:
    seen: Counter[str] = Counter()
    for field, value in _prompt_fields(script):
        seen[field] += 1
        candidates = [value, *re.split(r"[。！？、，,\n；“”「」\"]", value)]
        for candidate in candidates:
            compact = _scan_text(candidate)
            # Everyday fragments carry no identifiable scenario, unless they are a whole turn.
            if len(compact) >= 8 or (candidate == value and field == "text"):
                assert compact not in persona, (script_name, field, candidate)
    return seen


def test_fixed_persona_has_no_textual_collision_with_any_blind_script() -> None:
    fixtures = Path("tests/fixtures")
    persona = _scan_text(load_character().voice.fixed_system_prefix)
    seen: Counter[str] = Counter()
    for directory, expected in (("blind", 12), ("blind_interactive", 12), ("blind_group", 2)):
        scripts = sorted((fixtures / directory).glob("*.yaml"))
        assert len(scripts) == expected
        for script in scripts:
            data = safe_load(script.read_text(encoding="utf-8"))
            seen.update(_assert_no_persona_collision(persona, script.name, data))
    assert seen["title"] == 26
    assert (_PROMPT_FIELDS - {"context", "setting"}) | {"member_relations"} <= seen.keys()


@pytest.mark.parametrize("field", ["shared_context", "context", "setting"])
def test_blind_scan_rejects_dialogue_copied_into_script_context(field: str) -> None:
    persona = _scan_text(load_character().voice.fixed_system_prefix)
    with pytest.raises(AssertionError, match=field):
        _assert_no_persona_collision(
            persona,
            "context.yaml",
            {field: "刚才外卖又给我送错楼了？外卖又给我送错楼了。"},
        )


def test_lin_su_inherits_shared_chat_manner_without_jiang_habits() -> None:
    pack = load_character("lin-su", character_root=CHARACTER_FIXTURES)
    jiang_voice = load_character().voice
    voice = pack.voice
    assert (voice.slug, voice.display_name, voice.self_member_id) == ("lin-su", "林素", "lin-su")
    assert voice.character_root == CHARACTER_FIXTURES
    assert "character_root" not in voice.model_dump()
    assert voice.persona_version != jiang_voice.persona_version
    assert pack.location.city == "南京"
    assert pack.location.monthly_fallback_weather[12].temperature_c == 7
    prefix = voice.fixed_system_prefix
    assert "接眼下最在意的事，说完自然停" in prefix
    assert "愿意和解" in prefix and "发消息会用标点" in prefix
    assert not any(word in prefix for word in ("姜海怡", "嘴硬", "嫑", "杭州", "牛逼", "我靠"))
    with pytest.raises(ValueError, match="世界快照角色"):
        render_world_context(pack, _Snapshot("jiang-haiyi", pack.origin_at, ()))


@pytest.mark.parametrize(
    ("resource", "replacement", "error"),
    [
        ("character", ("slug: lin-su", "slug: other"), "slug 与目录名不一致"),
        ("character", ("slug: lin-su", "slug: lin-su\nslug: lin-su"), "重复的 YAML 键"),
        ("character", ("  city: 南京", "  city: 南京\n  foreign_field: 1"), "foreign_field"),
        (
            "character",
            ("    12:\n      temperature_c: 7\n      precipitation_mm: 1.2\n", ""),
            "1–12 月",
        ),
        ("persona", ("{{tact}}", "{{undefined}}"), "不存在的通用聊天规则"),
        ("npcs", ("- key: wen", "wen:\n  key: wen"), "valid tuple"),
    ],
)
def test_invalid_character_resources_fail_at_load(
    resource: str,
    replacement: tuple[str, str],
    error: str,
    tmp_path: Path,
) -> None:
    copied = tmp_path / "characters"
    copytree(CHARACTER_FIXTURES / "lin-su", copied / "lin-su")
    path = copied / "lin-su" / f"{resource}.yaml"
    contents = path.read_text(encoding="utf-8")
    assert replacement[0] in contents
    path.write_text(contents.replace(*replacement, 1), encoding="utf-8")
    with pytest.raises(CharacterPackError, match=error):
        load_character("lin-su", character_root=copied)


def test_invalid_or_unknown_slug_cannot_resolve_a_resource() -> None:
    with pytest.raises(CharacterPackError, match="无效角色标识"):
        load_character("../ji ang")
    with pytest.raises(CharacterPackError, match="未知角色"):
        load_character("unknown-role")


def test_core_loader_requires_explicit_fixture_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HUMAN_CHARACTER_ROOT", str(CHARACTER_FIXTURES))
    with pytest.raises(ConfigError, match="未知角色：lin-su") as error:
        load_character("lin-su")
    assert isinstance(error.value, CharacterPackError)
    assert isinstance(error.value, ValueError)
    assert load_character("lin-su", character_root=CHARACTER_FIXTURES).voice.display_name == "林素"


def test_roles_inherit_new_common_rules_and_hash_their_content(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = files("human.characters")
    assert isinstance(source, Path)
    bundled = tmp_path / "bundled"
    copied = tmp_path / "characters"
    copytree(CHARACTER_FIXTURES / "lin-su", copied / "lin-su")
    copytree(source / "_base", bundled / "_base")
    base = bundled / "_base" / "chat_manner.yaml"
    previous = load_character("lin-su", character_root=CHARACTER_FIXTURES)
    base.write_text(
        f"{base.read_text(encoding='utf-8')}  clear_reply: 把答应的事记清楚。\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(pack_module, "files", lambda _: bundled)

    changed = load_character("lin-su", character_root=copied)

    assert "把答应的事记清楚。" in changed.voice.fixed_system_prefix
    assert changed.voice.persona_version != previous.voice.persona_version
    assert changed.data_version != previous.data_version


def _fact(subject: str, value: str, since: str, until: str | None = None) -> FactEntry:
    return FactEntry(
        subject=subject,
        fact_key="residence",
        value_type="str",
        value=value,
        statement=value,
        effective_from=_at(since),
        effective_until=_at(until) if until else None,
        source_event_key="fixture",
    )


def test_subject_fact_intervals_are_half_open_and_time_zone_aware() -> None:
    start = "2027-01-18T00:00"
    border = "2027-02-21T00:00"
    old = _fact("self", "home", start, border)
    new = _fact("self", "dorm", border)
    other = _fact("xiaoyu", "dorm", start)
    history = [old, new, other]

    assert facts_at(history, _at("2027-02-20T23:59:59"), subject="self") == {"residence": old}
    assert facts_at(history, _at(border).astimezone(UTC), subject="self") == {"residence": new}
    assert all_facts_at(history, _at(border)) == {
        ("self", "residence"): new,
        ("xiaoyu", "residence"): other,
    }
    with pytest.raises(ValueError, match="区间重叠"):
        all_facts_at([*history, _fact("self", "home", start)], _at(border))


def test_narrow_fact_checks_only_explicit_current_self_claims() -> None:
    pack = load_character()
    prior = facts_at(pack.facts.initial, _at("2026-12-10T12:00"), subject="self")
    exam_completed = next(
        fact for fact in pack.facts.transitions if fact.fact_key == "cet6_attempts"
    )
    after = {**prior, exam_completed.fact_key: exam_completed}
    for claim in (
        "我已经考过三次六级了",
        "我考过3次六级",
        "我考过了三次六级",
        "我六级考了3次",
        "我已考了三次六级",
        "我六级已经考过了三次了",
        "我考过了三次六级，你考过几次？",
        "我考过了三次六级，还是你考了两次来着？",
        "我考过了三次六级。你考过几次？",
        "以后再说。我考过了三次六级。",
        "明年二月，我读大四下学期了。我六级考了3次。",
        "再过两周，我已经考过三次六级了。我六级考了3次。",
        "过了两天，我考过了三次六级。",
        "等等，我考过了三次六级。",
        "别做假设，我六级考了3次。",
        "不要假设，我六级考了3次。",
    ):
        (violation,) = check_key_facts(claim, prior)
        assert (violation.fact_key, violation.expected, violation.actual) == ("cet6_attempts", 2, 3)
        assert check_key_facts(claim, after) == []
    (violation,) = check_key_facts("我现在读大四下学期，事情有点多", prior)
    assert violation.fact_key == "semester"
    for statement in (
        "我打算考第三次六级。她已经考过三次六级了。",
        "我同学说，已经考过三次六级了。",
        "我考过了三次六级吗",
        "我考过了三次六级？",
        "我是不是考过了三次六级",
        "我考过了三次六级，对吗",
        "我已经考过三次六级了，是不是？",
        "我六级还没考过三次",
        "我没考过三次六级",
        "等到时候考完，我就考过了三次六级",
        "等考完，我考过了三次六级",
        "以后，我考过了三次六级",
        "到时候，我考过了三次六级",
        "可能，我已经考过了三次六级",
        "假如等到考完，顺利的话，我考过了三次六级",
        "我以后应该会考三次六级",
        "我可能考过三次六级",
        "大四下学期，事情应该会多吧",
        "大四下学期，我打算去实习",
        "等大四下学期再实习",
        "下学期打算去实习",
    ):
        assert check_key_facts(statement, prior) == [], statement


@pytest.mark.parametrize(
    "statement",
    [
        "我考过三次六级，还是两次来着？",
        "我考过三次六级，还是两次来着。",
        "我考过三次六级，还是两次？",
        "我六级考了三次，还是考了两次？",
        "我六级考过三次，还是考过两次？",
        "我考过了三次六级，对吧？",
        "我考过了三次六级，是吧？",
        "我好像考过三次六级",
        "我记不清是不是考过三次六级了",
        "再过两周，我已经考过三次六级了。",
        "过两天，我已经考过三次六级了。",
        "过几周，我已经考过三次六级了。",
        "考完这次，我已经考过三次六级了。",
        "明年二月，我读大四下学期了。",
        "明年，我读大四下学期了。",
        "下个月，我读大四下学期了。",
        "下学期，我读大四下学期了。",
        "到时候，我读大四下学期了。",
        "假如没休学，我现在读大四下学期。",
        "我现在要是没休学，我读大四下学期了。",
        "我要是没休学，我读大四下学期了。",
        "假设我没休学，我读大四下学期了。",
        "假设，我现在读大四下学期，那我还有多久毕业？",
        "我目前可能要复学，我读大四下学期了。",
    ],
)
def test_narrow_fact_checks_skip_self_questions_and_future_claims(statement: str) -> None:
    pack = load_character()
    prior = facts_at(pack.facts.initial, _at("2026-12-10T12:00"), subject="self")
    assert check_key_facts(statement, prior) == []


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        ("我现在读大四下学期，我考过三次六级，还是两次？", "semester"),
        ("我考过三次六级，我现在读大四下学期，对吧？", "cet6_attempts"),
    ],
)
def test_followup_question_only_applies_to_the_adjacent_fact(statement: str, expected: str) -> None:
    pack = load_character()
    prior = facts_at(pack.facts.initial, _at("2026-12-10T12:00"), subject="self")
    assert [violation.fact_key for violation in check_key_facts(statement, prior)] == [expected]


@pytest.mark.parametrize(
    "statement",
    [
        "再过两天就要考试了；我现在读大四下学期。",
        "再过两天就要考试了；我读大四下学期。",
        "再过两天就要考试了;我读大四下学期。",
        "再过两天就要考试了，我现在读大四下学期。",
        "再过两天就要考试了，我目前读大四下学期。",
        "再过两天就要考试了，眼下我读大四下学期。",
        "再过两天就要考试了，我如今有空，我读大四下学期。",
        "再过两天就要考试了，这学期我读大四下学期。",
        "我现在要是没休学，我读大四下学期了；我现在读大四下学期。",
    ],
)
def test_future_scope_ends_at_semicolon_or_explicit_present(statement: str) -> None:
    pack = load_character()
    prior = facts_at(pack.facts.initial, _at("2026-12-10T12:00"), subject="self")
    (violation,) = check_key_facts(statement, prior)
    assert (violation.fact_key, violation.expected, violation.actual) == (
        "semester",
        "大四上学期",
        "大四下学期",
    )


@pytest.mark.parametrize("subject", ["我表姐", "他", "她", "小雨", "同学", "我考研的同学"])
def test_present_time_keeps_another_subject(subject: str) -> None:
    pack = load_character()
    prior = facts_at(pack.facts.initial, _at("2026-12-10T12:00"), subject="self")
    assert check_key_facts(f"{subject}刚复学，现在读大四下学期。", prior) == []


@pytest.mark.parametrize("context", ["小雨刚复学", "明年小雨刚复学", "明年二月，小雨刚复学"])
def test_unrecognized_subject_does_not_inherit_self(context: str) -> None:
    pack = load_character()
    prior = facts_at(pack.facts.initial, _at("2026-12-10T12:00"), subject="self")
    assert check_key_facts(f"我是英语专业的，{context}，现在读大四下学期。", prior) == []


@pytest.mark.parametrize(
    "statement",
    [
        "我表姐刚复学，我现在读大四下学期。",
        "我表姐刚复学，现在我读大四下学期。",
        "我刚复学，现在读大四下学期。",
        "我是英语专业的，现在读大四下学期。",
        "我是英语专业的，现在，读大四下学期。",
        "我是英语专业的，明年二月，现在读大四下学期。",
        "我是英语专业的，读大四下学期。",
        "我是她的同学，现在读大四下学期。",
        "自己现在读大四下学期。",
    ],
)
def test_present_time_checks_explicit_or_inherited_self_subject(statement: str) -> None:
    pack = load_character()
    prior = facts_at(pack.facts.initial, _at("2026-12-10T12:00"), subject="self")
    (violation,) = check_key_facts(statement, prior)
    assert (violation.fact_key, violation.expected, violation.actual) == (
        "semester",
        "大四上学期",
        "大四下学期",
    )
