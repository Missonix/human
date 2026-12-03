import json
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from importlib.resources import files
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID

import pytest
from pydantic import ValidationError
from yaml import safe_dump, safe_load

import human
from human.channels.cli_sim import Activity
from human.cli.main import _show_chat_activity
from human.config import load_config
from human.core.clock import SimClock
from human.core.errors import ConfigError
from human.core.rng import Rng
from human.llm import service
from human.llm.provider import FakeProvider, Response
from human.memory.privacy import SELF_AUDIENCE
from human.memory.retrieval import MemoryContext
from human.mind.chat import (
    ChatLine,
    ChatOutput,
    PromiseSnapshot,
    build_chat_prompt,
    origin_world_context,
)
from human.mind.group_chat import (
    GroupLine,
    GroupMember,
    build_group_prompt,
    build_group_snapshot,
    group_chat_output_for,
    group_member_output_for,
)
from human.persona import load_character
from human.runtime import blind, blind_group, blind_interactive, life
from human.social import CHAT_ALLOWED_SIGNAL_KINDS, SignalKind
from human.store import chat, chat_outbox, provision
from human.world.weather import fallback_weather

_CUE = "朋友失约，隔了几个小时才回来道歉。"
_MODELS = ("deepseek-v4-pro", "deepseek-v4-flash")
_CHARACTER_ROOT = Path("tests/fixtures/characters")


def _config(tmp_path, environment, character="lin-su", *, character_root=_CHARACTER_ROOT):
    path = tmp_path / f"{environment}-{character}.toml"
    raw = Path(f"config/{environment}.toml").read_text(encoding="utf-8")
    path.write_text(raw.replace('"jiang-haiyi"', f'"{character}"'), encoding="utf-8")
    for name in ("llm.toml", "runtime.toml"):
        (tmp_path / name).write_bytes(Path("config", name).read_bytes())
    return load_config(path, read_dotenv=False, character_root=character_root)


def _assert_lin_prompt(text):
    assert "林素" in text and "南京" in text
    for unwanted in ("姜海怡", "姜姜", "嘴硬", "不秒软", "受冷", "傻逼", "他妈", "操了"):
        assert unwanted not in text


def test_character_resources_and_unknown_config(tmp_path, monkeypatch):
    monkeypatch.delenv("HUMAN_CHARACTER_ROOT", raising=False)
    if os.environ.get("HUMAN_M3_CHECK_WHEEL"):
        installed = Path(human.__file__).resolve()
        assert installed.is_relative_to(Path(sys.prefix))
        assert "site-packages" in installed.parts
        assert all("ai_project/human/src" not in entry for entry in sys.path)

    resources = files("human").joinpath("characters")
    assert resources.joinpath("_base", "chat_manner.yaml").is_file()
    names = ("character", "persona", "facts", "calendar", "npcs", "storylines", "slang")
    assert all(resources.joinpath("jiang-haiyi", f"{name}.yaml").is_file() for name in names)
    assert not resources.joinpath("lin-su").is_dir()
    assert load_character().voice.slug == "jiang-haiyi"
    with pytest.raises(ConfigError, match=r"config\.character.*lin-su"):
        _config(tmp_path, "sandbox", character_root=None)
    assert _config(tmp_path, "sandbox").character_pack.voice.slug == "lin-su"
    with pytest.raises(ConfigError, match=r"config\.character.*unknown-person"):
        _config(tmp_path, "sandbox", "unknown-person")


def test_default_prompts_include_origin_context_and_allow_empty_or_explicit_context():
    pack = load_character()
    now = pack.origin_at + timedelta(days=35)
    starting_context = origin_world_context(pack.voice.slug)
    private = build_chat_prompt(now, "空闲", "周宁", [], read_watermark_seq=0)
    assert private == build_chat_prompt(
        now,
        "空闲",
        "周宁",
        [],
        read_watermark_seq=0,
        voice=pack.voice,
        world_context=starting_context,
    )
    snapshot = build_group_snapshot([], [], watermark_seq=0)
    group = build_group_prompt(now, "空闲", "小群", snapshot)
    assert group == build_group_prompt(
        now,
        "空闲",
        "小群",
        snapshot,
        voice=pack.voice,
        world_context=starting_context,
    )
    for messages in (private, group):
        assert "你现在 22 岁" in messages[1]["content"]
        assert "现在是大四上学期" in messages[1]["content"]
        assert "考过两次六级" in messages[1]["content"]
    for messages in (
        build_chat_prompt(now, "空闲", "周宁", [], read_watermark_seq=0, world_context=""),
        build_group_prompt(now, "空闲", "小群", snapshot, world_context=""),
    ):
        assert "你最近的近况" not in messages[1]["content"]
    for messages in (
        build_chat_prompt(
            now, "空闲", "周宁", [], read_watermark_seq=0, world_context="今天在收拾书。"
        ),
        build_group_prompt(now, "空闲", "小群", snapshot, world_context="今天在收拾书。"),
    ):
        assert "今天在收拾书。" in messages[1]["content"]


def test_lin_group_targets_and_nanjing_weather():
    pack = load_character("lin-su", character_root=_CHARACTER_ROOT)
    voice, now = pack.voice, pack.origin_at
    peer = GroupMember("zhou", "周宁")
    snapshot = build_group_snapshot(
        [peer],
        [GroupLine("#1", now, _CUE, "zhou", 1, mentions=("lin-su",))],
        watermark_seq=1,
        voice=voice,
    )
    system, context = build_group_prompt(now, "空闲", "周末安排", snapshot, voice=voice, cue=_CUE)
    _assert_lin_prompt(system["content"])
    assert "你（林素）" in context["content"] and "（@林素）" in context["content"]
    assert _CUE in context["content"]

    def draft(target):
        return {"key": "m1", "text": "我听到了。", "mentions": [target]}

    candidate = group_chat_output_for(snapshot)
    for target in ("林素", "@林素", "@我"):
        with pytest.raises(ValidationError, match="其他群成员"):
            candidate.model_validate(
                {"reply": "now", "inner_thought": "接一句。", "messages": [draft(target)]}
            )
    result = candidate.model_validate(
        {"reply": "now", "inner_thought": "接一句。", "messages": [draft("@周宁")]}
    )
    assert result.messages[0].mention_member_ids == ("zhou",)
    actor = group_member_output_for(snapshot, "zhou", required_mention="林素")
    assert actor.model_validate({"messages": [draft("@林素")]}).messages[0].mention_member_ids == (
        "lin-su",
    )
    weather = fallback_weather(pack.location, now.date())
    jiang = fallback_weather(load_character().location, now.date())
    assert pack.location.city == "南京" and weather.temperature_c != jiang.temperature_c


@pytest.mark.asyncio
async def test_lin_provision_ingress_decision_and_cli_signature(tmp_path, monkeypatch, capsys):
    config = _config(tmp_path, "sandbox")
    voice = config.character_pack.voice

    @asynccontextmanager
    async def transaction():
        yield

    conn = SimpleNamespace(execute=AsyncMock(), transaction=transaction)
    monkeypatch.setattr(provision, "initialize_schema", AsyncMock())
    monkeypatch.setattr(provision, "append_event", AsyncMock())
    seed_world = AsyncMock()
    monkeypatch.setattr(provision, "seed_world", seed_world)
    world = provision._world_at_creation(config, None)
    await provision._initialize(conn, config, world)
    (_, slug, display_name) = next(
        args[1]
        for args, _ in conn.execute.await_args_list
        if "INSERT INTO public.characters" in args[0]
    )
    assert (slug, display_name) == ("lin-su", "林素")
    assert seed_world.await_args.args[-2].state.character_slug == "lin-su"
    assert seed_world.await_args.args[-1].voice.slug == "lin-su"

    room_id = UUID(int=2)
    conn.execute.return_value = SimpleNamespace(fetchone=AsyncMock(return_value=(room_id,)))
    room = SimpleNamespace(id=room_id, kind="private")
    tx = SimpleNamespace(
        conn=conn,
        character_id=UUID(int=1),
        config=config,
        now=config.character_pack.origin_at,
        room=AsyncMock(return_value=room),
        event=AsyncMock(),
    )
    for override, expected in ((None, "lin-su"), ("explicit-account", "explicit-account")):
        inbound = chat.Inbound("周宁", _CUE, self_account=override)
        assert await chat._inbound_room(tx, inbound) is room
        assert conn.execute.await_args.args[1] == (tx.character_id, "cli_sim", expected, "周宁")

    thought = SimpleNamespace(
        id=UUID(int=3),
        trace_id="trace",
        conversation_id=room_id,
        trigger="read",
        trigger_ref="start",
        result={"call_ids": [], "model": "fake", "persona_version": "version-used-by-model"},
        input_snapshot={},
    )
    output = chat_outbox.ChatOutput(reply="seen_no_reply", inner_thought="等对方说完。")
    await chat_outbox._record_decision(tx, thought, output)
    thought.result.pop("persona_version")
    await chat_outbox._record_decision(tx, thought, output)
    versions = [
        args[1][9]
        for args, _ in conn.execute.await_args_list
        if "INSERT INTO public.decision_records" in args[0]
    ]
    assert versions == ["version-used-by-model", "m2a-provisional"]
    assert voice.persona_version not in versions

    _show_chat_activity(
        Activity("周宁", 1, "message", tx.now, "我知道了。", display_name=display_name)
    )
    assert "林素：我知道了。" in capsys.readouterr().out


class _ExampleProvider(FakeProvider):
    async def complete(self, request):
        self.requests.append(request)
        system = request.messages[0]["content"]
        example = json.loads(system.split("请只输出一个 json 对象。样例：", 1)[1])
        return Response(json.dumps(example, ensure_ascii=False), "stop")


class _Ledger:
    def attach(self):
        pass

    async def close(self):
        pass

    async def reserve(self, primary, *, soft, admit):
        reservation = service.Reservation(primary, False)
        admit(reservation)
        return reservation

    async def finish(self, call_id, outcome, *, event=None):
        pass


@pytest.mark.asyncio
async def test_lin_life_turn_reaches_provider_with_committed_world_context(tmp_path, monkeypatch):
    config = _config(tmp_path, "sandbox")
    at = datetime.fromisoformat("2028-11-23T10:45:00+08:00")
    clock = SimClock(at)
    rng = Rng(3)
    provider = _ExampleProvider(clock, ())
    llm = service.LLM(config.llm, clock, rng, provider, _Ledger())

    @asynccontextmanager
    async def transaction(clock, reason):
        yield SimpleNamespace(
            now=clock.now(),
            conn=SimpleNamespace(execute=AsyncMock()),
            character_id=UUID(int=1),
            config=config,
            advance_progress=AsyncMock(),
        )

    promises = PromiseSnapshot(
        due_promises=[],
        validation_basis=at,
        date_rules=config.runtime.promise_dates,
        prompt_version="m5-chat",
    )
    await clock.advance(timedelta())
    runtime = life.Life(clock, None, SimpleNamespace(config=config, transaction=transaction), rng)
    complete = AsyncMock()
    world_context = AsyncMock(return_value="你最近的近况\n你现在 25 岁。今天轮白班。")
    active = SimpleNamespace(
        provisional=False,
        detail_status="ready",
        block=SimpleNamespace(title="整理书架", location="图书馆", can_elaborate=True),
        audience=SELF_AUDIENCE,
    )
    monkeypatch.setattr(life.world, "chat_world_context", world_context)
    monkeypatch.setattr(
        life,
        "prepare_thought",
        AsyncMock(
            return_value=(
                promises,
                {"social_context": "这会儿还算平静。", "restricted_sources": []},
            )
        ),
    )
    monkeypatch.setattr(life, "complete_thought", complete)
    monkeypatch.setattr(life, "visible_stickers", AsyncMock(return_value=()))
    monkeypatch.setattr(
        life.memory, "retrieve_context", AsyncMock(return_value=MemoryContext("", None, (), ()))
    )
    monkeypatch.setattr(life.memory, "recall_episodes", AsyncMock())
    thought = chat.Thought(
        id=UUID(int=2),
        conversation_id=UUID(int=3),
        trigger="read",
        trigger_ref="1",
        version=1,
        watermark=1,
        read_at=at,
        finished_at=None,
        retries=0,
        trace_id="m3-lin",
        status="queued",
        result=None,
        input_snapshot=None,
        skip_reason=None,
    )
    peer = UUID(int=4)
    room = SimpleNamespace(id=UUID(int=3), kind="private", version=1, peer_person_id=peer)
    members = frozenset({peer})
    turn = chat.ThoughtInput(
        thought,
        "周宁",
        (ChatLine(at, _CUE, 1),),
        (),
        room,
        members,
        chat.room_audience("private", members),
        (),
    )

    async def run_turn():
        async with transaction(clock, "拍摄私聊思考快照") as tx:
            request = await runtime._prepare_thought(tx, turn, active, _CUE)
        assert request is not None
        await runtime._think(llm, request)

    try:
        task = clock.spawn(run_turn(), name="lin-life-turn")
        await clock.advance(timedelta())
        task.result()
        (request,) = provider.requests
        system, context = (entry["content"] for entry in request.messages)
        _assert_lin_prompt(system)
        assert "你（林素）" in context and _CUE in context
        assert "2028年11月23日" in context
        assert "你现在 25 岁" in context and "轮白班" in context
        assert "你此刻在上课" not in context
        assert all(f"{kind.value}（" in context for kind in CHAT_ALLOWED_SIGNAL_KINDS)
        assert all(
            kind.value not in context for kind in set(SignalKind) - CHAT_ALLOWED_SIGNAL_KINDS
        )
        assert all(kind.value not in system for kind in CHAT_ALLOWED_SIGNAL_KINDS)
        assert all(
            term in context for term in ("accept_ambiguous", "accept_dating", "decline", "none")
        )
        example = context.split("source_id 换成本轮实际消息 ID）：", 1)[1].splitlines()[0]
        assert (
            ChatOutput.model_validate_json(example).relationship_signals[0].kind
            == SignalKind.BUSY_NOTICE
        )
        assert world_context.await_args.args[1:] == (UUID(int=1), config.character_pack, at)
        result = complete.await_args.args[2]
        assert ChatOutput.model_validate(result["output"]).reply == "now"
        assert result["persona_version"] == runtime.voice.persona_version
    finally:
        await llm.close()
        await clock.close()


def _blind_cases(origin_at):
    at = origin_at + timedelta(hours=10, minutes=45)
    turns = [
        {"at": at + timedelta(days=day, minutes=index), "text": _CUE}
        for day in range(2)
        for index in range(4)
    ]
    common = {"title": "周末安排", "character": "lin-su"}
    return {
        "blind": {**common, "peer": "周宁", "relation": "朋友", "turns": turns},
        "blind-interactive": {
            **common,
            "peer": "周宁",
            "relation": "朋友",
            "peer_relation": "朋友",
            "peer_persona": "讲话直接。",
            "beats": [
                {"id": "b1", "kind": "peer", "at": at, "label": "开场", "situation": _CUE},
                {"id": "b2", "kind": "character", "advance_minutes": 2, "label": "看见"},
                {
                    "id": "b3",
                    "kind": "peer",
                    "advance_minutes": 1440,
                    "label": "隔天",
                    "situation": "朋友道歉。",
                },
                {"id": "b4", "kind": "character", "advance_minutes": 2, "label": "回应"},
            ],
        },
        "blind-group": {
            **common,
            "members": [
                {
                    "member_id": key,
                    "display_name": name,
                    "public_relation": "朋友",
                    "persona": "讲话直接。",
                    "member_relations": {"lin-su": "同学"},
                }
                for key, name in (("zhou", "周宁"), ("lee", "李青"))
            ],
            "beats": [
                {
                    "id": "b1",
                    "speaker_id": "zhou",
                    "at": at,
                    "label": "点名",
                    "motivation": _CUE,
                    "cue": _CUE,
                    "opportunity": "mention",
                    "required_mention": "lin-su",
                },
                {
                    "id": "b2",
                    "speaker_id": "lee",
                    "advance_minutes": 1440,
                    "label": "隔天",
                    "motivation": "问周末的活动。",
                    "opportunity": "public_topic",
                },
            ],
        },
    }


def _install_cli_fakes():
    """Test bootstrap imported by each console process before its CLI module."""
    request_path = Path(os.environ["HUMAN_M3_REQUESTS"])
    actual_open = service.LLM.open

    class LoggedProvider(_ExampleProvider):
        async def complete(self, request):
            with request_path.open("a", encoding="utf-8") as record:
                record.write(json.dumps(request.messages, ensure_ascii=False) + "\n")
            return await super().complete(request)

    async def open_with_fake(config, clock, *, rng=None, provider=None):
        return await actual_open(config, clock, rng=rng, provider=LoggedProvider(clock, ()))

    def refuse_live_gateway(*args, **kwargs):
        raise AssertionError("test command attempted to create a real provider")

    service.OpenDesignProvider = refuse_live_gateway
    service.open_ledger = AsyncMock(side_effect=lambda *args: _Ledger())
    service.LLM.open = staticmethod(open_with_fake)
    for runner in (blind, blind_group, blind_interactive):
        runner._read_billing = AsyncMock(return_value={})


def test_blind_console_commands_use_explicit_scripts_and_outputs(tmp_path):
    character_root = tmp_path / "characters"
    copytree(_CHARACTER_ROOT, character_root)
    character_file = character_root / "lin-su" / "character.yaml"
    metadata = safe_load(character_file.read_text(encoding="utf-8"))
    display_name = f"林素（{_MODELS[0].upper()}）"
    metadata["display_name"] = display_name
    character_file.write_text(safe_dump(metadata, allow_unicode=True), encoding="utf-8")
    config = _config(tmp_path, "rehearsal", character_root=character_root)
    config_file = tmp_path / "rehearsal-lin-su.toml"
    pack = config.character_pack
    cases = _blind_cases(pack.origin_at)
    reports = tmp_path / "reports"
    bootstrap = tmp_path / "bootstrap"
    bootstrap.mkdir()
    (bootstrap / "sitecustomize.py").write_text(
        "try:\n"
        "    from test_m3_character_routes import _install_cli_fakes\n"
        "    _install_cli_fakes()\n"
        "except Exception as exc:\n"
        '    raise SystemExit("Blind CLI fake bootstrap failed") from exc\n',
        encoding="utf-8",
    )
    console = Path(sys.executable).with_name("humanctl")

    def run(command, scripts, out, requests, *, enable_character=True):
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in {"HUMAN_CHARACTER_ROOT", "OPENDESIGN_API_KEY", "POSTGRES_PASSWORD"}
            and not key.startswith("HUMAN_DB_PASSWORD_")
        }
        env["PYTHONPATH"] = os.pathsep.join((str(bootstrap), str(Path(__file__).resolve().parent)))
        env["HUMAN_M3_REQUESTS"] = str(requests)
        env["HUMAN_DB_PASSWORD_REHEARSAL"] = "unused-by-fake-ledger"
        if enable_character:
            env["HUMAN_CHARACTER_ROOT"] = str(character_root)
        return subprocess.run(
            [
                str(console),
                command,
                "--config",
                str(config_file),
                "--models",
                ",".join(_MODELS),
                "--scripts",
                "case",
                "--scripts-dir",
                str(scripts),
                "--out",
                str(out),
                "--allow-spend",
            ],
            cwd=tmp_path,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=20,
        )

    for command, script in cases.items():
        directory = tmp_path / f"{command}-scripts"
        directory.mkdir()
        (directory / "case.yaml").write_text(
            safe_dump(script, allow_unicode=True), encoding="utf-8"
        )
        out = reports / command
        requests = tmp_path / f"{command}-requests.jsonl"
        if command == "blind":
            refused = run(command, directory, out, requests, enable_character=False)
            assert refused.returncode == 1 and "config.character" in refused.stderr
            assert "lin-su" in refused.stderr and not out.exists() and not requests.exists()
        result = run(command, directory, out, requests)
        assert result.returncode == 0, result.stdout + result.stderr
        assert str(out) in result.stdout
        content = (out / "review.html").read_text(encoding="utf-8")
        public_name = "林素（…）"
        mode = "群聊" if command == "blind-group" else "私聊"
        assert f"<title>{public_name}{mode}盲评</title>" in content
        markdown = (out / "review.md").read_text(encoding="utf-8")
        assert f"{public_name}　" in markdown and "姜海怡" not in markdown
        assert all(model not in (content + markdown).casefold() for model in _MODELS)
        answers = json.loads((out / "answers.json").read_text(encoding="utf-8"))
        assert set(answers["case"].values()) == set(_MODELS)
        messages = [json.loads(line) for line in requests.read_text(encoding="utf-8").splitlines()]
        candidates = [
            exchange
            for exchange in messages
            if exchange[0]["content"].startswith(pack.voice.fixed_system_prefix)
        ]
        assert candidates
        for system, context in candidates:
            _assert_lin_prompt(system["content"])
            assert display_name in context["content"]
            assert "轮白班" in context["content"] and "你此刻在上课" not in context["content"]

    historical = tmp_path / "historical"
    historical.mkdir()
    old_case = {key: value for key, value in cases["blind"].items() if key != "character"}
    (historical / "case.yaml").write_text(safe_dump(old_case, allow_unicode=True), encoding="utf-8")
    refused_out = reports / "refused"
    refused_requests = tmp_path / "refused-requests.jsonl"
    refused = run("blind", historical, refused_out, refused_requests)
    assert refused.returncode == 1 and "绑定角色 jiang-haiyi" in refused.stderr
    assert not refused_out.exists() and not refused_requests.exists()


@pytest.mark.parametrize("runner", [blind, blind_interactive, blind_group])
def test_empty_custom_blind_script_directory_reports_the_inspected_path(tmp_path, runner):
    directory = tmp_path / "empty-scripts"
    directory.mkdir()
    with pytest.raises(ConfigError) as error:
        runner._load_scripts(directory=directory)
    assert f"找不到 {directory} 下的盲评脚本" in str(error.value)


def test_explicit_blind_outputs_keep_parent_child_locking(tmp_path):
    out = tmp_path / "batch"
    child = out / "child"
    with pytest.raises(ConfigError, match="var/"):
        with blind._reserve_output_directory(out):
            pytest.fail(
                "blind output outside the default directory was accepted without explicit scripts"
            )
    with blind._reserve_output_directory(out, allow_external=True):
        with pytest.raises(ConfigError, match="父子目录"):
            with blind._reserve_output_directory(child, allow_external=True):
                pytest.fail("nested output was accepted while the parent is reserved")
        assert not child.exists()
        with blind._reserve_output_directory(tmp_path / "sibling", allow_external=True) as staging:
            assert staging.is_dir()
