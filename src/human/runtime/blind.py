"""Run the cross-day private-chat scripts and write blind review materials."""

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from decimal import Decimal
from fcntl import LOCK_EX, LOCK_NB, LOCK_SH, flock
from json import dumps
from os import O_DIRECTORY, O_RDONLY, close
from os import open as open_fd
from pathlib import Path
from re import IGNORECASE, escape
from re import compile as compile_pattern
from tempfile import TemporaryDirectory
from typing import Annotated, Literal, Self, cast

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, model_validator
from yaml import YAMLError, safe_load

from human import startup
from human.config import Config
from human.core.clock import TZ, RealClock
from human.core.environment import ClockMode, Environment
from human.core.errors import ConfigError, LLMFailure
from human.core.ids import new_trace_id
from human.core.rng import Rng
from human.expression.chat import split_messages
from human.llm.provider import Provider
from human.llm.service import LLM
from human.mind.chat import ChatLine, ChatOutput, NonEmptyText, build_chat_prompt
from human.runtime.schedule import activity_at

_ROOT = Path(__file__).resolve().parents[3]
_SCRIPTS = _ROOT / "tests" / "fixtures" / "blind"
_VAR_ROOT = _ROOT / "var"
_LETTERS = "ABCD"

type TechnicalResult = Literal["ok", "invalid_output", "gateway_failure", "not_dispatched"]


class _ScriptTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    at: AwareDatetime
    text: NonEmptyText


class _Script(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: NonEmptyText
    peer: NonEmptyText
    relation: NonEmptyText
    turns: Annotated[list[_ScriptTurn], Field(min_length=8, max_length=12)]

    @model_validator(mode="after")
    def _validate_days(self) -> Self:
        counts: dict[str, int] = {}
        for turn in self.turns:
            day = turn.at.astimezone(TZ).date().isoformat()
            counts[day] = counts.get(day, 0) + 1
        if len(counts) != 2 or not all(4 <= count <= 6 for count in counts.values()):
            raise ValueError("盲评脚本必须跨两天，每天 4–6 轮。")
        if any(first.at >= second.at for first, second in zip(self.turns, self.turns[1:])):
            raise ValueError("盲评脚本的时间必须递增。")
        return self


@dataclass(slots=True)
class _Round:
    trace_id: str
    dispatched: bool = False
    replies: tuple[str, ...] = ()
    error: str | None = None

    def mark_dispatched(self) -> None:
        self.dispatched = True


@dataclass(frozen=True, slots=True)
class _Billing:
    cost: Decimal | None
    error_kind: str | None


def _load_scripts() -> dict[str, _Script]:
    try:
        paths = sorted(_SCRIPTS.glob("*.yaml"))
        if not paths:
            raise ConfigError("找不到 tests/fixtures/blind 下的盲评脚本。")
        return {
            path.stem: _Script.model_validate(safe_load(path.read_text(encoding="utf-8")))
            for path in paths
        }
    except (OSError, UnicodeError, ValidationError, YAMLError):
        raise ConfigError("无法读入盲评脚本，请检查内容和时间格式。") from None


def _validate_probe_parameters(config: Config, models: Sequence[str]) -> None:
    route = config.llm.routes.get("chat")
    if route is None:
        raise ConfigError("盲评需要 llm.toml 里的 chat 路由。")

    # Explicit model overrides in LLM.probe use the fallback effort when its name matches.
    fallback = route.fallback
    parameters = {}
    for model in models:
        spec = config.llm.models[model]
        effort = (
            fallback.reasoning_effort
            if fallback is not None and model == fallback.model
            else route.reasoning_effort
        )
        parameters[model] = (
            effort,
            route.temperature.get(spec.vendor),
            min(route.max_tokens, spec.max_output_tokens),
        )

    if len(set(parameters.values())) > 1:
        details = "\n".join(
            f"{model}  reasoning_effort={effort}  "
            f"temperature={temperature if temperature is not None else '未设置'}  "
            f"max_tokens={max_tokens}"
            for model, (effort, temperature, max_tokens) in parameters.items()
        )
        raise ConfigError(f"盲评候选模型实际参数不一致，请检查 llm.toml。\n{details}")


async def _probe_script(llm: LLM, config: Config, script: _Script, model: str) -> list[_Round]:
    history: list[ChatLine] = []
    rounds: list[_Round] = []
    for seq, turn in enumerate(script.turns, 1):
        history.append(ChatLine(turn.at, turn.text, inbound_seq=seq))
        round_result = _Round(new_trace_id())
        rounds.append(round_result)
        messages = build_chat_prompt(
            turn.at,
            activity_at(turn.at, config.runtime),
            script.peer,
            history,
            read_watermark_seq=seq,
            relationship=script.relation,
        )
        try:
            result = await llm.probe(
                route="chat",
                model=model,
                output=ChatOutput,
                messages=messages,
                trace_id=round_result.trace_id,
                on_dispatched=round_result.mark_dispatched,
            )
        except LLMFailure as error:
            round_result.error = type(error).__name__
            continue
        if result.output.reply == "now":
            round_result.replies = tuple(part.text for part in split_messages(result.output))
            history.extend(ChatLine(turn.at, reply) for reply in round_result.replies)
    return rounds


async def _read_billing(
    config: Config, clock: RealClock, traces: Sequence[str]
) -> dict[str, _Billing]:
    with clock.no_park("blind billing"):
        async with startup.check(config) as conn:
            character_id, _, _, _ = await startup.character_state(conn, config.character)
            rows = await (
                await conn.execute(
                    """
                    SELECT trace_id, cost, error_kind
                    FROM public.llm_calls
                    WHERE character_id = %s AND trace_id = ANY(%s) AND finished_at IS NOT NULL
                    """,
                    (character_id, list(traces)),
                )
            ).fetchall()
    typed_rows = cast(list[tuple[str, Decimal | None, str | None]], rows)
    return {trace: _Billing(cost, error) for trace, cost, error in typed_rows}


def _technical_result(round_result: _Round, billing: _Billing | None) -> TechnicalResult:
    if not round_result.dispatched:
        return "not_dispatched"
    if billing is not None and billing.error_kind in {"invalid_output", "truncated"}:
        return "invalid_output"
    return "gateway_failure" if round_result.error is not None else "ok"


@contextmanager
def _lock_output_directory(path: Path, mode: int) -> Iterator[None]:
    try:
        path.mkdir(parents=True, exist_ok=True)
        descriptor = open_fd(path, O_RDONLY | O_DIRECTORY)
    except OSError:
        raise ConfigError("无法创建盲评输出目录，请换一个目录。") from None
    try:
        try:
            flock(descriptor, mode | LOCK_NB)
        except BlockingIOError:
            raise ConfigError("已有盲评正在使用此目录或其父子目录，请换一个目录。") from None
        except OSError:
            raise ConfigError("无法独占盲评输出目录，请换一个目录。") from None
        yield
    finally:
        close(descriptor)


@contextmanager
def _reserve_output_directory(out: Path) -> Iterator[Path]:
    root = _VAR_ROOT.resolve()
    out = out.resolve()
    if not out.is_relative_to(root) or out == root:
        raise ConfigError("请将盲评输出指定为仓库 var/ 下的一个子目录。")

    # A reservation must prevent another run from creating a child in its empty target.
    with ExitStack() as locks:
        path = root
        for part in out.relative_to(root).parts:
            locks.enter_context(_lock_output_directory(path, LOCK_SH))
            path = path / part
        locks.enter_context(_lock_output_directory(out, LOCK_EX))
        try:
            occupied = any(out.iterdir())
        except OSError:
            raise ConfigError("无法检查盲评输出目录，请换一个目录。") from None
        if occupied:
            raise ConfigError("盲评输出目录已经有文件，请换一个目录。")
        try:
            temporary = TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent)
        except OSError:
            raise ConfigError("无法创建盲评暂存目录，请检查输出父目录权限或换一个目录。") from None
        with temporary as staging:
            yield Path(staging)


def _write_results(
    out: Path,
    staging: Path,
    scripts: dict[str, _Script],
    answers: dict[str, dict[str, str]],
    rounds: dict[tuple[str, str], list[_Round]],
    billing: dict[str, _Billing],
    models: Sequence[str],
) -> None:
    model_names = compile_pattern("|".join(escape(model) for model in models), IGNORECASE)
    scores = ["# 私聊盲评"]
    stats: list[dict[str, object]] = []
    totals = dict.fromkeys(models, Decimal(0))
    unknown_costs = dict.fromkeys(models, 0)
    for script_id, script in scripts.items():
        scores.append(f"\n## {script.title}")
        for letter, model in answers[script_id].items():
            scores.append(f"\n### 版本 {letter}\n")
            for seq, (turn, result) in enumerate(
                zip(script.turns, rounds[script_id, model], strict=True), 1
            ):
                label = turn.at.astimezone(TZ).strftime("%Y-%m-%d %H:%M")
                inbound = model_names.sub("…", turn.text).replace("\n", "\n  ")
                scores.append(f"- {label} {script.peer}　{inbound}")
                for reply in result.replies or ("（已读，没回）",):
                    visible = model_names.sub("…", reply).replace("\n", "\n  ")
                    scores.append(f"- {label} 姜海怡　{visible}")
                entry = billing.get(result.trace_id)
                cost = entry.cost if entry is not None else None
                if cost is not None:
                    totals[model] += cost
                elif result.dispatched:
                    unknown_costs[model] += 1
                stats.append(
                    {
                        "script": script_id,
                        "version": letter,
                        "round": seq,
                        "result": _technical_result(result, entry),
                        "error": (entry.error_kind if entry is not None else None) or result.error,
                        "cost_yuan": None if cost is None else str(cost),
                    }
                )
            scores.append("\n评分 ______\n")
    summary = {
        "rounds": stats,
        "models": {
            model: {
                "known_cost_yuan": str(totals[model]),
                "unknown_cost_rounds": unknown_costs[model],
            }
            for model in models
        },
    }
    try:
        (staging / "review.md").write_text("\n".join(scores) + "\n", encoding="utf-8")
        (staging / "answers.json").write_text(
            dumps(answers, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (staging / "statistics.json").write_text(
            dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        # Atomically replace the empty destination on the same filesystem.
        staging.rename(out)
    except OSError:
        raise ConfigError("无法发布盲评材料，请检查输出目录权限或换一个目录。") from None


async def run_blind(
    config: Config, models: Sequence[str], out: Path, *, provider: Provider | None = None
) -> None:
    if config.environment != Environment.REHEARSAL or config.clock.mode != ClockMode.REAL:
        raise ConfigError("盲评需要排练环境和真实时钟。")
    if len(models) != len(_LETTERS) or len(set(models)) != len(_LETTERS):
        raise ConfigError("请为盲评指定四个不同的候选模型。")
    if any(model not in config.llm.models for model in models):
        raise ConfigError("盲评指定了未知的模型，请检查 llm.toml。")
    _validate_probe_parameters(config, models)
    out = out.resolve()
    with _reserve_output_directory(out) as staging:
        scripts = _load_scripts()
        rng = Rng(config.random.seed)
        answers = {}
        for script_id in scripts:
            shuffled = list(models)
            rng.stream(f"blind.versions.{script_id}").shuffle(shuffled)
            answers[script_id] = dict(zip(_LETTERS, shuffled, strict=True))

        clock = RealClock()
        try:
            llm = await LLM.open(config, clock, rng=rng, provider=provider)
            try:
                rounds = {
                    (script_id, model): await _probe_script(llm, config, script, model)
                    for script_id, script in scripts.items()
                    for model in models
                }
                dispatched = [
                    result.trace_id
                    for run in rounds.values()
                    for result in run
                    if result.dispatched
                ]
                billing = await _read_billing(config, clock, dispatched) if dispatched else {}
            finally:
                await llm.close()
        finally:
            await clock.close()
        _write_results(out, staging, scripts, answers, rounds, billing, models)
