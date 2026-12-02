"""Run the cross-day private-chat scripts and write blind review materials."""

from asyncio import CancelledError
from collections import Counter
from collections.abc import Callable, Coroutine, Iterable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from decimal import Decimal
from fcntl import LOCK_EX, LOCK_NB, LOCK_SH, flock
from hashlib import sha256
from html import escape as escape_html
from importlib.resources import files
from json import dumps
from os import O_DIRECTORY, O_RDONLY, close
from os import open as open_fd
from pathlib import Path
from re import IGNORECASE, Pattern, escape
from re import compile as compile_pattern
from string import ascii_uppercase
from tempfile import TemporaryDirectory
from typing import Annotated, Literal, Self, TypedDict, cast

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)
from yaml import YAMLError, safe_load

from human import startup
from human.config import Config
from human.core.clock import TZ, RealClock, TaskCancelled, TaskHandle
from human.core.environment import ClockMode, Environment
from human.core.errors import ConfigError, LLMFailure
from human.core.ids import new_trace_id
from human.core.rng import Rng
from human.expression.chat import split_messages
from human.llm.provider import Provider
from human.llm.service import LLM
from human.mind.chat import (
    ChatLine,
    NonEmptyText,
    PromiseSnapshot,
    ReplyChoice,
    build_chat_prompt,
    chat_output_for,
)
from human.persona import CharacterPackError, CharacterVoice, load_character
from human.runtime.schedule import character_activity_at

_ROOT = Path(__file__).resolve().parents[3]
_SCRIPTS = _ROOT / "tests" / "fixtures" / "blind"
_VAR_ROOT = _ROOT / "var"
_SILENT = "（本组暂未回复）"
_FAILED = "（这一组生成失败）"
_HISTORICAL_CHARACTER = "jiang-haiyi"

type TechnicalResult = Literal["ok", "invalid_output", "gateway_failure", "not_dispatched"]


class _ScriptTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    at: AwareDatetime
    text: NonEmptyText
    group: Annotated[int, Field(strict=True)] | None = None

    @field_validator("group")
    @classmethod
    def _require_group_number(cls, value: int | None) -> int:
        if value is None:
            raise ValueError("写了 group 就要填写整数。")
        return value


class _Revisit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    after: AwareDatetime
    keywords: Annotated[list[NonEmptyText], Field(min_length=1)]


class _BlindScript(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Existing scripts predate role metadata and are explicitly bound to this character.
    character: NonEmptyText = _HISTORICAL_CHARACTER
    _voice: CharacterVoice = PrivateAttr()

    @model_validator(mode="after")
    def _bind_voice(self, info: ValidationInfo) -> Self:
        root = info.context
        assert root is None or isinstance(root, Path)
        self._voice = load_character(self.character, character_root=root).voice
        return self

    @property
    def voice(self) -> CharacterVoice:
        return self._voice


class _Script(_BlindScript):
    title: NonEmptyText
    peer: NonEmptyText
    relation: NonEmptyText
    turns: Annotated[list[_ScriptTurn], Field(min_length=8, max_length=12)]
    revisit: list[_Revisit] = Field(default_factory=list)

    @field_validator("revisit", mode="before")
    @classmethod
    def _normalize_revisit(cls, value: object) -> object:
        if value is None:
            return []
        if isinstance(value, dict):
            return [value]
        return value

    @property
    def groups(self) -> list[list[_ScriptTurn]]:
        groups: list[list[_ScriptTurn]] = []
        previous = None
        for turn in self.turns:
            if turn.group is None or turn.group != previous:
                groups.append([])
            groups[-1].append(turn)
            previous = turn.group
        return groups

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
    reply: ReplyChoice | None = None
    drafts: tuple[str, ...] = ()
    replies: tuple[str, ...] = ()
    error: str | None = None

    def mark_dispatched(self) -> None:
        self.dispatched = True


@dataclass(frozen=True, slots=True)
class _Billing:
    cost: Decimal | None
    error_kind: str | None


class _TimedText(TypedDict):
    at: str
    text: str


class _ReviewMessage(TypedDict):
    id: str
    text: str


class _ReviewVersion(TypedDict):
    status: Literal["reply", "silent", "failed"]
    messages: list[_ReviewMessage]


class _ReviewGroup(TypedDict):
    number: int
    inbound: list[_TimedText]
    versions: dict[str, _ReviewVersion]


class _ReviewScript(TypedDict):
    id: str
    title: str
    peer: str
    relation: str
    groups: list[_ReviewGroup]


class _Hit(_ReviewMessage):
    script: str
    group: int


class _DraftLength(TypedDict):
    script: str
    group: int
    total_chars: int


def _message_id(script_id: str, letter: str, group: int, part: int | str) -> str:
    return f"{script_id}/{letter}/g{group}/{part}"


_QUESTION_ENDS = ("?", "？", "吗", "呢", "啥", "么")
_ASKED_ACTIVITY = ("在干嘛", "在干啥", "忙啥", "在哪")
_SELF_REPORT = ("我在", "我刚", "我正在", "我现在", "我还在", "刚下课", "在宿舍", "在图书馆")
_MENTOR_TONE = compile_pattern(
    r"随时(?:找我|来|戳|发|聊|说|奉陪|叫我)|别一个人|有我在|我陪你|说出来(?:会|就)|我听着"
)
# Collocations from the second blind review.
_AI_PHRASES = [
    "群里问一嘴最稳",
    "问到了吱一声",
    "比较门儿清",
    "别跑空",
    "帮我多吃两口",
    "帮我多吃几口",
    "你具体哪块最卡",
    "现在最卡的是啥",
]
# QQ yellow-face names seen in the persona and in blind replies. Other bracketed text stays.
_QQ_EMOJI_NAMES = ("捂脸", "笑哭", "裂开", "微笑", "狗头", "哭", "流泪", "doge", "haha")
_TRAILING_QQ_EMOJI = compile_pattern(
    r"(?:\[(?:" + "|".join(escape(name) for name in _QQ_EMOJI_NAMES) + r")\]\s*)+\Z"
)
_REVISIT_ENDS = ("?", "？", "吗", "呢", "没")
_REVISIT_MARKERS = (
    "没啊",
    "了没",
    "咋样了",
    "怎么样了",
    "跟我说一声",
    "跟我说结果",
    "告诉我",
    "记得说",
)


def _is_revisit_request(text: str) -> bool:
    ending = _TRAILING_QQ_EMOJI.sub("", text).rstrip()
    return ending.endswith(_REVISIT_ENDS) or any(marker in text for marker in _REVISIT_MARKERS)


class _Metrics:
    def __init__(self) -> None:
        self.bubbles: Counter[int] = Counter()
        self.draft_count = 0
        self.draft_lengths: list[_DraftLength] = []
        self.choices: dict[ReplyChoice, int] = dict.fromkeys(("now", "later", "seen_no_reply"), 0)
        self.results: dict[TechnicalResult, int] = dict.fromkeys(
            ("ok", "invalid_output", "gateway_failure", "not_dispatched"), 0
        )
        self.questions: list[_Hit] = []
        self.self_reports: list[_Hit] = []
        self.mentor_tone: list[_Hit] = []
        self.ai_phrases: list[_Hit] = []
        self.revisits: list[_Hit] = []

    def record(
        self,
        script_id: str,
        letter: str,
        group_no: int,
        inbound: Sequence[_ScriptTurn],
        revisit: Sequence[_Revisit],
        result: _Round,
        technical: TechnicalResult,
        *,
        message_prefix: str | None = None,
    ) -> None:
        self.results[technical] += 1
        if technical != "ok":
            return
        assert result.reply is not None
        self.choices[result.reply] += 1
        if result.reply != "now":
            return
        self.draft_lengths.append(
            {"script": script_id, "group": group_no, "total_chars": sum(map(len, result.drafts))}
        )
        self.draft_count += len(result.drafts)
        if not result.replies:
            return
        self.bubbles[len(result.replies)] += 1

        # These coarse rule matches flag anomalies for review. They cannot replace human judgment.
        inbound_texts = [turn.text for turn in inbound]
        asked_activity = any(word in text for word in _ASKED_ACTIVITY for text in inbound_texts)
        revisit_words = {
            word
            for window in revisit
            if inbound and inbound[-1].at >= window.after
            for word in window.keywords
            if not any(word in text for text in inbound_texts)
        }
        for index, text in enumerate(result.replies, 1):
            hit: _Hit = {
                "id": (
                    f"{message_prefix}/m{index}"
                    if message_prefix is not None
                    else _message_id(script_id, letter, group_no, index)
                ),
                "script": script_id,
                "group": group_no,
                "text": text,
            }
            if text.rstrip().endswith(_QUESTION_ENDS):
                self.questions.append(hit)
            if not asked_activity and text.lstrip().startswith(_SELF_REPORT):
                self.self_reports.append(hit)
            if _MENTOR_TONE.search(text):
                self.mentor_tone.append(hit)
            if any(phrase in text for phrase in _AI_PHRASES):
                self.ai_phrases.append(hit)
            if any(word in text for word in revisit_words) and _is_revisit_request(text):
                self.revisits.append(hit)

    @property
    def spoken_groups(self) -> int:
        return self.bubbles.total()

    @property
    def average_bubbles(self) -> float | None:
        if not self.spoken_groups:
            return None
        return sum(bubbles * count for bubbles, count in self.bubbles.items()) / self.spoken_groups

    @property
    def bubble_distribution(self) -> dict[str, int]:
        return {
            "1": self.bubbles[1],
            "2": self.bubbles[2],
            "3": self.bubbles[3],
            "4+": sum(count for bubbles, count in self.bubbles.items() if bubbles >= 4),
        }

    @property
    def average_draft_chars(self) -> float | None:
        if not self.draft_count:
            return None
        return sum(length["total_chars"] for length in self.draft_lengths) / self.draft_count

    @property
    def question_groups(self) -> int:
        return len({(hit["script"], hit["group"]) for hit in self.questions})

    def summary(self) -> dict[str, object]:
        return {
            "bubbles": {
                "spoken_groups": self.spoken_groups,
                "counts": self.bubble_distribution,
                "average": self.average_bubbles,
            },
            "draft_length": {
                "messages": self.draft_count,
                "average_chars": self.average_draft_chars,
                "groups": self.draft_lengths,
            },
            "reply_choices": {"ok_groups": self.results["ok"], "counts": self.choices},
            "questions": {
                "groups": self.question_groups,
                "spoken_groups": self.spoken_groups,
                "hits": self.questions,
            },
            "self_reports": {"count": len(self.self_reports), "hits": self.self_reports},
            "mentor_tone": {"count": len(self.mentor_tone), "hits": self.mentor_tone},
            "ai_phrases": {"count": len(self.ai_phrases), "hits": self.ai_phrases},
            "revisits": {"count": len(self.revisits), "hits": self.revisits},
            "technical_results": self.results,
        }


def _load_scripts(
    *,
    script_ids: Sequence[str] | None = None,
    model_names: Pattern[str] | None = None,
    directory: Path | None = None,
    character_root: Path | None = None,
) -> dict[str, _Script]:
    return _load_script_models(
        directory or _SCRIPTS,
        _Script,
        script_ids=script_ids,
        model_names=model_names,
        character_root=character_root,
    )


def _load_script_models[Script: BaseModel](
    directory: Path,
    schema: type[Script],
    *,
    script_ids: Sequence[str] | None,
    model_names: Pattern[str] | None,
    character_root: Path | None = None,
) -> dict[str, Script]:
    if script_ids is not None and (
        not script_ids
        or any(not name for name in script_ids)
        or len(set(script_ids)) != len(script_ids)
    ):
        raise ConfigError("盲评脚本 ID 不能为空或重复。")
    try:
        paths = sorted(directory.glob("*.yaml"))
        if not paths:
            raise ConfigError(f"找不到 {directory.resolve()} 下的盲评脚本。")
        if script_ids is not None:
            selected = set(script_ids)
            unknown = selected.difference(path.stem for path in paths)
            if unknown:
                raise ConfigError(f"未知的盲评脚本 ID：{', '.join(sorted(unknown))}。")
            paths = [path for path in paths if path.stem in selected]
        if model_names is not None and any(model_names.search(path.name) for path in paths):
            raise ConfigError("盲评脚本文件名含有候选模型名，请改名。")
        return {
            path.stem: schema.model_validate(
                safe_load(path.read_text(encoding="utf-8")), context=character_root
            )
            for path in paths
        }
    except (OSError, UnicodeError, CharacterPackError, ValidationError, YAMLError):
        raise ConfigError("无法读入盲评脚本，请检查内容和时间格式。") from None


def _script_voice(config: Config, scripts: Iterable[_BlindScript]) -> CharacterVoice:
    for script in scripts:
        if script.character != config.character:
            raise ConfigError(
                f"盲评脚本绑定角色 {script.character}，与 config.character {config.character} 不一致。"
            )
    return config.character_pack.voice


def _validate_probe_parameters(config: Config, models: Sequence[str]) -> dict[str, str]:
    route = config.llm.routes.get("chat")
    if route is None:
        raise ConfigError("盲评需要 llm.toml 里的 chat 路由。")

    # Compare route settings before applying the models' minimum reasoning efforts.
    parameters = {}
    for model in models:
        spec = config.llm.models[model]
        parameters[model] = (
            route.requested_reasoning_effort(model),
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
        raise ConfigError(f"盲评候选模型路由参数不一致，请检查 llm.toml。\n{details}")

    return {
        model: config.llm.models[model].effective_reasoning_effort(requested_effort)
        for model, (requested_effort, _, _) in parameters.items()
    }


async def _probe_script(llm: LLM, config: Config, script: _Script, model: str) -> list[_Round]:
    history: list[ChatLine] = []
    rounds: list[_Round] = []
    seq = 0
    for group in script.groups:
        for turn in group:
            seq += 1
            history.append(ChatLine(turn.at, turn.text, inbound_seq=seq))
        now = group[-1].at
        round_result = _Round(new_trace_id())
        rounds.append(round_result)
        messages = build_chat_prompt(
            now,
            character_activity_at(now, config.character_pack),
            script.peer,
            history,
            read_watermark_seq=seq,
            relationship=script.relation,
            voice=script.voice,
        )
        output = chat_output_for(
            PromiseSnapshot(
                due_promises=[], validation_basis=now, date_rules=config.runtime.promise_dates
            )
        )
        try:
            result = await llm.probe(
                route="chat",
                model=model,
                output=output,
                messages=messages,
                trace_id=round_result.trace_id,
                on_dispatched=round_result.mark_dispatched,
            )
        except LLMFailure as error:
            round_result.error = type(error).__name__
            continue
        round_result.reply = result.output.reply
        if round_result.reply == "now":
            round_result.drafts = tuple(draft.text for draft in result.output.messages)
            round_result.replies = tuple(part.text for part in split_messages(result.output))
            history.extend(ChatLine(now, reply) for reply in round_result.replies)
    return rounds


async def _probe_scripts(
    llm: LLM,
    config: Config,
    clock: RealClock,
    scripts: dict[str, _Script],
    models: Sequence[str],
) -> dict[tuple[str, str], list[_Round]]:
    async def probe(script_id: str, model: str) -> list[_Round]:
        return await _probe_script(llm, config, scripts[script_id], model)

    return await _run_chain_workers(
        clock, config.llm.provider.max_concurrency, scripts, models, probe
    )


async def _run_chain_workers[Result](
    clock: RealClock,
    max_concurrency: int,
    scripts: Iterable[str],
    models: Sequence[str],
    probe: Callable[[str, str], Coroutine[object, object, Result]],
    *,
    name: str = "blind-worker",
) -> dict[tuple[str, str], Result]:
    tasks = [(script_id, model) for script_id in scripts for model in models]
    pending = iter(tasks)
    rounds: dict[tuple[str, str], Result] = {}
    workers: list[TaskHandle[None]] = []
    stopping = False
    failed_worker: int | None = None

    def stop_workers(*, except_index: int | None = None) -> None:
        nonlocal stopping
        stopping = True
        for index, handle in enumerate(workers):
            if index != except_index and not handle.done():
                handle.cancel()

    async def worker(index: int) -> None:
        nonlocal failed_worker
        try:
            while not stopping and (task := next(pending, None)) is not None:
                script_id, model = task
                rounds[task] = await probe(script_id, model)
        except BaseException:
            if not stopping:
                failed_worker = index
                stop_workers(except_index=index)
            raise

    try:
        for index in range(min(max_concurrency, len(tasks))):
            workers.append(clock.spawn(worker(index), name=f"{name}-{index + 1}"))
        for handle in workers:
            await handle.join()
    except BaseException as error:
        if not stopping:
            stop_workers()
        cancellation: CancelledError | None = None
        for handle in workers:
            while True:
                try:
                    await handle.join()
                except CancelledError as interrupted:
                    # Worker cancellation raises TaskCancelled. This interrupted the join itself.
                    cancellation = interrupted
                    continue
                except Exception:
                    pass
                break
        if cancellation is not None:
            raise cancellation
        # An earlier join may observe a sibling's cancellation before the original failure.
        if isinstance(error, TaskCancelled) and failed_worker is not None:
            workers[failed_worker].result()
        raise
    return {task: rounds[task] for task in tasks}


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
def _reserve_output_directory(
    out: Path, *, root: Path | None = None, allow_external: bool = False
) -> Iterator[Path]:
    root = (_VAR_ROOT if root is None else root).resolve()
    out = out.resolve()
    if allow_external and not out.is_relative_to(root) and not root.is_relative_to(out):
        # Explicit destinations share a lock tree even when launched from different directories.
        root = Path(out.anchor)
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
    reasoning_efforts: dict[str, str],
    model_names: Pattern[str],
    letters: tuple[str, ...],
    voice: CharacterVoice,
) -> None:
    review: list[_ReviewScript] = []
    stats: list[dict[str, object]] = []
    metrics = {model: _Metrics() for model in reasoning_efforts}
    totals = dict.fromkeys(reasoning_efforts, Decimal(0))
    unknown_costs = dict.fromkeys(reasoning_efforts, 0)
    for script_id, script in scripts.items():
        groups = script.groups
        review_groups: list[_ReviewGroup] = [
            {
                "number": number,
                "inbound": [
                    {
                        "at": turn.at.astimezone(TZ).isoformat(),
                        "text": model_names.sub("…", turn.text),
                    }
                    for turn in group
                ],
                "versions": {},
            }
            for number, group in enumerate(groups, 1)
        ]
        review.append(
            {
                "id": script_id,
                "title": model_names.sub("…", script.title),
                "peer": model_names.sub("…", script.peer),
                "relation": model_names.sub("…", script.relation),
                "groups": review_groups,
            }
        )
        for letter, model in answers[script_id].items():
            for group, review_group, result in zip(
                groups, review_groups, rounds[script_id, model], strict=True
            ):
                group_no = review_group["number"]
                entry = billing.get(result.trace_id)
                technical = _technical_result(result, entry)
                if not result.dispatched:
                    cost: Decimal | None = Decimal(0)
                else:
                    cost = entry.cost if entry is not None else None
                if cost is not None:
                    totals[model] += cost
                else:
                    unknown_costs[model] += 1
                stats.append(
                    {
                        "script": script_id,
                        "version": letter,
                        "round": group_no,
                        "result": technical,
                        "reply": result.reply if technical == "ok" else None,
                        "error": (entry.error_kind if entry is not None else None) or result.error,
                        "cost_yuan": None if cost is None else str(cost),
                    }
                )
                metrics[model].record(
                    script_id, letter, group_no, group, script.revisit, result, technical
                )
                if technical != "ok":
                    version: _ReviewVersion = {"status": "failed", "messages": []}
                elif result.reply != "now":
                    version = {
                        "status": "silent",
                        "messages": [
                            {
                                "id": _message_id(script_id, letter, group_no, "silent"),
                                "text": _SILENT,
                            }
                        ],
                    }
                else:
                    version = {
                        "status": "reply",
                        "messages": [
                            {
                                "id": _message_id(script_id, letter, group_no, index),
                                "text": model_names.sub("…", text),
                            }
                            for index, text in enumerate(result.replies, 1)
                        ],
                    }
                review_group["versions"][letter] = version
    summary = {
        "letters": list(letters),
        "rounds": stats,
        "models": {
            model: {
                "known_cost_yuan": str(totals[model]),
                "unknown_cost_rounds": unknown_costs[model],
                "reasoning_effort": effort,
            }
            for model, effort in reasoning_efforts.items()
        },
        "metrics": {model: record.summary() for model, record in metrics.items()},
    }
    _publish_results(
        out,
        staging,
        answers,
        summary,
        {"run_id": out.name, "letters": list(letters), "scripts": review},
        _review_markdown(review, letters, voice, model_names),
        voice,
        model_names,
    )
    _print_metrics(metrics, letters)


def _publish_results(
    out: Path,
    staging: Path,
    answers: dict[str, dict[str, str]],
    summary: dict[str, object],
    review: dict[str, object],
    markdown: str,
    voice: CharacterVoice,
    model_names: Pattern[str],
) -> None:
    try:
        (staging / "review.md").write_text(markdown, encoding="utf-8")
        (staging / "answers.json").write_text(
            dumps(answers, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (staging / "statistics.json").write_text(
            dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        template = files("human.runtime").joinpath("blind_review.html").read_text(encoding="utf-8")
        title: str | None = None
        if voice.slug != _HISTORICAL_CHARACTER:
            mode = "群聊" if review.get("conversation_kind") == "group" else "私聊"
            display_name = model_names.sub("…", voice.display_name)
            title = f"{display_name}{mode}盲评"
            review = {
                **review,
                "character_name": display_name,
                "character_slug": model_names.sub("…", voice.slug),
                "title": title,
            }
        data = dumps(review, ensure_ascii=False)
        digest = sha256(data.encode("utf-8")).hexdigest()[:12]
        # Escaping every '<' also prevents HTML script-data escape sequences in a reply.
        page = template.replace("__DATA_HASH__", digest).replace(
            "__DATA__", data.replace("<", r"\u003c"), 1
        )
        if title is not None:
            escaped = escape_html(title)
            page = page.replace("<title>姜姜私聊盲评</title>", f"<title>{escaped}</title>")
            page = page.replace(
                '<h1 id="review-title">姜姜私聊盲评</h1>',
                f'<h1 id="review-title">{escaped}</h1>',
            )
        (staging / "review.html").write_text(page, encoding="utf-8")
        # Atomically replace the empty destination on the same filesystem.
        staging.rename(out)
    except OSError:
        raise ConfigError("无法发布盲评材料，请检查输出目录权限或换一个目录。") from None


def _review_markdown(
    scripts: Sequence[_ReviewScript],
    letters: Sequence[str],
    voice: CharacterVoice,
    model_names: Pattern[str],
) -> str:
    display_name = model_names.sub("…", voice.display_name)
    prefix = "" if voice.slug == _HISTORICAL_CHARACTER else display_name
    lines = [f"# {prefix}私聊盲评"]

    def bubble(at: str, speaker: str, text: str) -> str:
        label = at[:16].replace("T", " ")
        visible = text.replace("\n", "\n  ")
        return f"- {label} {speaker}　{visible}"

    for script in scripts:
        lines.append(f"\n## {script['title']}")
        lines.append(f"\n{script['relation']}\n")
        for letter in letters:
            lines.append(f"\n### 版本 {letter}")
            for group in script["groups"]:
                lines.append(f"\n#### 第 {group['number']} 组\n")
                for inbound in group["inbound"]:
                    lines.append(bubble(inbound["at"], script["peer"], inbound["text"]))
                version = group["versions"][letter]
                replies = [message["text"] for message in version["messages"]] or [_FAILED]
                at = group["inbound"][-1]["at"]
                lines.extend(bubble(at, display_name, text) for text in replies)
            lines.append("\n评分 ______\n")
    return "\n".join(lines) + "\n"


def _print_metrics(metrics: dict[str, _Metrics], letters: Sequence[str]) -> None:
    def average(value: float | None) -> str:
        return "—" if value is None else f"{value:.2f}"

    headings = (
        "模型",
        "气泡 1/2/3/4+（发话组）",
        "条/组",
        "字/原稿",
        "now/later/未回（成功组）",
        "问句组/发话组",
        "自报",
        "导师腔",
        "AI 措辞",
        "回提",
        "成功/格式失败/网关失败/未派发",
    )
    print(f"候选版本 {' '.join(letters)}")
    print(" | ".join(headings))
    print(" | ".join("---" for _ in headings))
    for model, record in metrics.items():
        bubbles = "/".join(map(str, record.bubble_distribution.values()))
        choices = "/".join(map(str, record.choices.values()))
        results = "/".join(map(str, record.results.values()))
        print(
            " | ".join(
                (
                    model,
                    f"{bubbles}（{record.spoken_groups}）",
                    average(record.average_bubbles),
                    average(record.average_draft_chars),
                    f"{choices}（{record.results['ok']}）",
                    f"{record.question_groups}/{record.spoken_groups}",
                    str(len(record.self_reports)),
                    str(len(record.mentor_tone)),
                    str(len(record.ai_phrases)),
                    str(len(record.revisits)),
                    results,
                )
            )
        )


def _validate_models(config: Config, models: Sequence[str]) -> dict[str, str]:
    if config.environment != Environment.REHEARSAL or config.clock.mode != ClockMode.REAL:
        raise ConfigError("盲评需要排练环境和真实时钟。")
    if not 2 <= len(models) <= len(ascii_uppercase) or len(set(models)) != len(models):
        raise ConfigError("请为盲评指定 2–26 个不同的候选模型。")
    if any(model not in config.llm.models for model in models):
        raise ConfigError("盲评指定了未知的模型，请检查 llm.toml。")
    return _validate_probe_parameters(config, models)


async def run_blind(
    config: Config,
    models: Sequence[str],
    out: Path,
    *,
    script_ids: Sequence[str] | None = None,
    provider: Provider | None = None,
    scripts_directory: Path | None = None,
) -> None:
    reasoning_efforts = _validate_models(config, models)
    model_names = compile_pattern(
        "|".join(escape(model) for model in sorted(models, key=len, reverse=True)), IGNORECASE
    )
    output_name = out.name
    out = out.resolve()
    if model_names.search(output_name) or model_names.search(out.name):
        raise ConfigError("盲评输出目录名含有候选模型名，请改名。")
    letters = tuple(ascii_uppercase[: len(models)])
    scripts = _load_scripts(
        script_ids=script_ids,
        model_names=model_names,
        directory=scripts_directory,
        character_root=config.character_root,
    )
    voice = _script_voice(config, scripts.values())
    with _reserve_output_directory(out, allow_external=scripts_directory is not None) as staging:
        rng = Rng(config.random.seed)
        answers = {}
        for script_id in scripts:
            shuffled = list(models)
            rng.stream(f"blind.versions.{script_id}").shuffle(shuffled)
            answers[script_id] = dict(zip(letters, shuffled, strict=True))

        clock = RealClock()
        try:
            llm = await LLM.open(config, clock, rng=rng, provider=provider)
            try:
                rounds = await _probe_scripts(llm, config, clock, scripts, models)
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
        _write_results(
            out,
            staging,
            scripts,
            answers,
            rounds,
            billing,
            reasoning_efforts,
            model_names,
            letters,
            voice,
        )
