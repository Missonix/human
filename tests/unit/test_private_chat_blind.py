from decimal import Decimal
from errno import EACCES
from json import dumps, loads
from pathlib import Path
from uuid import UUID

import pytest

from human.config import Config, RandomConfig, load_config
from human.core.clock import RealClock
from human.core.errors import ConfigError
from human.llm import service
from human.llm.provider import FakeProvider, Response, Usage
from human.runtime import blind
from human.store.llm_ledger import CallOutcome, CallRequest, LedgerEvent, Reservation

MODELS = ("deepseek-v4-flash", "deepseek-v4.1-flash", "glm-5.3-flash", "glm-5.2")


@pytest.mark.asyncio
async def test_blind_script_keeps_histories_and_fees_per_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(Path("config/rehearsal.toml"), read_dotenv=False).model_copy(
        update={"random": RandomConfig(seed=182)}
    )
    scripts = blind._load_scripts()
    assert len(scripts) == 3

    outcomes = []
    failure = ("02-friend-interview", MODELS[1], 4)
    price = Decimal("0.005123")
    usage = Usage(input_tokens=10, output_tokens=4, platform_cost=price)
    for script_id, script in scripts.items():
        for index, model in enumerate(MODELS):
            for turn in range(1, len(script.turns) + 1):
                if (script_id, model, turn) == failure:
                    outcomes.append(Response("网关返回了不可解析的结果", "stop", usage))
                    continue
                text = f"候选{index + 1}第{turn}轮"
                if turn == 6:
                    text += f" {model}"
                output = {
                    "reply": "now",
                    "inner_thought": "不想把心里话发出去",
                    "messages": [{"key": "m1", "text": text}],
                }
                outcomes.append(Response(dumps(output, ensure_ascii=False), "stop", usage))
    provider = FakeProvider(RealClock(), outcomes)

    requests: dict[UUID, CallRequest] = {}
    billed: dict[str, blind._Billing] = {}
    ledger_opens = 0

    class Ledger:
        def attach(self) -> None:
            pass

        async def reserve(self, request, *, soft, admit) -> Reservation:
            assert soft is None
            reservation = Reservation(request, soft_limited=False)
            admit(reservation)
            requests[request.call_id] = reservation.request
            return reservation

        async def finish(
            self, call_id: UUID, outcome: CallOutcome, *, event: LedgerEvent | None
        ) -> None:
            request = requests[call_id]
            billed[request.trace_id] = blind._Billing(outcome.cost, outcome.error_kind)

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

    monkeypatch.setattr(service, "open_ledger", open_ledger)
    monkeypatch.setattr(blind, "_read_billing", read_billing)
    monkeypatch.setattr(blind, "_VAR_ROOT", tmp_path)
    out = tmp_path / "blind"
    await blind.run_blind(config, MODELS, out, provider=provider)

    assert {
        (request.reasoning_effort, request.temperature, request.max_tokens)
        for request in provider.requests
    } == {("none", None, 1024)}
    requests_seen = iter(provider.requests)
    for script_id, script in scripts.items():
        for index, model in enumerate(MODELS, 1):
            for turn in range(1, len(script.turns) + 1):
                request = next(requests_seen)
                assert request.model == model
                prompt = request.messages[-1]["content"]
                assert isinstance(prompt, str)
                assert f"你们的关系：{script.relation}" in prompt
                assert script.turns[turn - 1].text in prompt
                for previous in range(1, turn):
                    present = f'"候选{index}第{previous}轮' in prompt
                    assert present is ((script_id, model, previous) != failure)
                assert all(
                    f'"候选{other}第' not in prompt for other in range(1, 5) if other != index
                )
    assert next(requests_seen, None) is None

    review = (out / "review.md").read_text(encoding="utf-8")
    answers = loads((out / "answers.json").read_text(encoding="utf-8"))
    stats = loads((out / "statistics.json").read_text(encoding="utf-8"))
    assert set(answers) == set(scripts)
    assert len({tuple(mapping.values()) for mapping in answers.values()}) == len(scripts)
    for script_id, script in scripts.items():
        heading = f"## {script.title}\n"
        excerpt = review.split(heading, 1)[1].split("\n## ", 1)[0]
        for letter, model in answers[script_id].items():
            version = excerpt.split(f"### 版本 {letter}\n", 1)[1].split("\n### ", 1)[0]
            assert f"候选{MODELS.index(model) + 1}第1轮" in version
            assert "评分 ______" in version

    for invisible in (*MODELS, "网关返回了不可解析的结果", "invalid_output", "不想把心里话发出去"):
        assert invisible not in review
    assert review.count("（已读，没回）") == 1
    assert "2026-12-03 11:38 阿宁" in review

    script_id, model, turn = failure
    failed = [row for row in stats["rounds"] if row["result"] != "ok"]
    assert len(failed) == 1
    assert failed[0]["result"] == "invalid_output"
    assert (
        failed[0]["script"],
        answers[script_id][failed[0]["version"]],
        failed[0]["round"],
    ) == failure
    for model in MODELS:
        assert stats["models"][model] == {
            "known_cost_yuan": str(price * 30),
            "unknown_cost_rounds": 0,
        }

    (out / "review.md").write_text(review.replace("评分 ______", "评分 9/10", 1), encoding="utf-8")
    scored = {path.name: path.read_bytes() for path in out.iterdir()}
    with pytest.raises(ConfigError, match="换一个目录"):
        await blind.run_blind(config, MODELS, out, provider=provider)
    assert {path.name: path.read_bytes() for path in out.iterdir()} == scored
    assert ledger_opens == 1


def test_blind_script_requires_relation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = (blind._SCRIPTS / "01-new-classmate.yaml").read_text(encoding="utf-8")
    without_relation = "\n".join(
        line for line in fixture.splitlines() if not line.startswith("relation:")
    )
    (tmp_path / "no-relation.yaml").write_text(without_relation, encoding="utf-8")
    monkeypatch.setattr(blind, "_SCRIPTS", tmp_path)
    with pytest.raises(ConfigError, match="无法读入盲评脚本"):
        blind._load_scripts()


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
        return [blind._Round(str(index)) for index, _ in enumerate(script.turns)]

    monkeypatch.setattr(blind, "_VAR_ROOT", tmp_path)
    monkeypatch.setattr(blind.LLM, "open", fake_open)
    monkeypatch.setattr(blind, "_probe_script", fake_probe)
    write_text = Path.write_text

    with monkeypatch.context() as fail:

        def fail_second_write(self: Path, *args, **kwargs) -> int:
            if self.name == "answers.json":
                assert (self.parent / "review.md").is_file()
                assert not list(out.iterdir())
                raise OSError("simulate a full disk")
            return write_text(self, *args, **kwargs)

        fail.setattr(Path, "write_text", fail_second_write)
        with pytest.raises(ConfigError, match="无法发布"):
            await blind.run_blind(config, MODELS, out)

    assert not list(out.iterdir())
    assert list(tmp_path.iterdir()) == [out]
    await blind.run_blind(config, MODELS, out)
    assert {path.name for path in out.iterdir()} == {"review.md", "answers.json", "statistics.json"}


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
