import asyncio
import json
from base64 import encodebytes
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import cast
from uuid import UUID

import pytest
from psycopg.errors import QueryCanceled
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, ConfigDict, HttpUrl

from human.config import LLMConfig, ModelChoice, load_config
from human.core.clock import RealClock, SimClock
from human.core.errors import (
    BudgetExceeded,
    CassetteMiss,
    CassetteUnfaithful,
    CircuitOpen,
    ConfigError,
    DeadlineExceeded,
    LLMAuthError,
    LLMUnavailable,
)
from human.core.events import EventType
from human.core.ids import new_id
from human.core.rng import Rng
from human.llm import service as llm_service
from human.llm.embedder import FakeEmbedder
from human.llm.provider import (
    FakeProvider,
    FakeStep,
    GatewayError,
    ImagePart,
    Message,
    RecordingProvider,
    ReplayProvider,
    Request,
    RequestRejected,
    Response,
    Usage,
)
from human.llm.service import LLM
from human.memory.models import MemoryJob
from human.memory.privacy import SELF_AUDIENCE
from human.mind.chat import (
    ChatLine,
    ChatOutput,
    DuePromise,
    PromiseSnapshot,
    build_chat_prompt,
    chat_output_for,
)
from human.persona import load_character
from human.promises.dates import PromiseDateRules
from human.runtime.memory_jobs import _DigestReply, run_memory_job
from human.runtime.world_jobs import Perception, run_world_job
from human.store.llm_ledger import CallOutcome, CallRequest, LedgerEvent, LLMLedger, Reservation
from human.store.memory_jobs import MemoryWork, audience_payload
from human.store.world import WorldJob
from human.world.fast_forward import advance_world, initial_world_state


class Output(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"reply": "收到"}})
    reply: str


class NoExample(BaseModel):
    reply: str


class ImageReply(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"image": "https://images.invalid/a"}})
    image: HttpUrl


class MemoryLedger:
    def __init__(self, *, soft_limit: bool = False, soft_from_attempt: int = 2**31) -> None:
        self.soft_limit = soft_limit
        self.soft_from_attempt = soft_from_attempt
        self.hard_limit = False
        self.requests: list[CallRequest] = []
        self.outcomes: dict[UUID, CallOutcome] = {}
        self.events: list[LedgerEvent] = []

    def attach(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def reserve(
        self,
        primary: CallRequest,
        *,
        soft: CallRequest | None,
        admit: Callable[[Reservation], None],
    ) -> Reservation:
        if self.hard_limit:
            raise BudgetExceeded()
        limited = self.soft_limit or primary.attempt >= self.soft_from_attempt
        chosen = soft if limited and soft is not None else primary
        reservation = Reservation(chosen, limited)
        admit(reservation)
        self.requests.append(chosen)
        return reservation

    async def finish(
        self, call_id: UUID, outcome: CallOutcome, *, event: LedgerEvent | None = None
    ) -> None:
        self.outcomes[call_id] = outcome
        if event is not None:
            self.events.append(event)


@pytest.fixture
def settings() -> LLMConfig:
    return load_config(Path("config/sandbox.toml"), read_dotenv=False).llm


MODEL_WITH_MINIMUM_EFFORT = "hy4-flash"


@pytest.fixture
def settings_with_minimum_effort(settings: LLMConfig) -> LLMConfig:
    model = settings.models[MODEL_WITH_MINIMUM_EFFORT].model_copy(
        update={"min_reasoning_effort": "minimal"}
    )
    return settings.model_copy(
        update={"models": {**settings.models, MODEL_WITH_MINIMUM_EFFORT: model}}
    )


START = datetime.fromisoformat("2026-11-26T08:00:00+08:00")
MESSAGES: list[Message] = [
    {"role": "system", "content": "人设"},
    {"role": "user", "content": "你好"},
]
OK = Response('{"reply":"你好呀"}', "stop")


def tuned(settings: LLMConfig, *, route: str = "chat", **changes: object) -> LLMConfig:
    return settings.model_copy(
        update={
            "routes": {**settings.routes, route: settings.routes[route].model_copy(update=changes)}
        }
    )


def rig(settings: LLMConfig, *steps: Response | BaseException | FakeStep, soft_limit: bool = False):
    clock = SimClock(START)
    ledger = MemoryLedger(soft_limit=soft_limit)
    provider = FakeProvider(clock, steps)
    service = LLM(settings, clock, Rng(5), provider, cast(LLMLedger, ledger))
    return clock, provider, ledger, service


def image_messages(*urls: str) -> list[Message]:
    parts: list[ImagePart] = [{"type": "image_url", "image_url": {"url": url}} for url in urls]
    return [{"role": "user", "content": [*parts]}]


@pytest.mark.asyncio
async def test_world_workers_use_shared_llm_with_structured_purpose_specific_requests() -> None:
    config = load_config(Path("config/sandbox.toml"), read_dotenv=False)
    clock = SimClock(START)
    ledger = MemoryLedger()
    provider = FakeProvider(
        clock,
        [OK],
        by_request={
            ("life_detail", "elaborate_block"): [
                Response('{"detail_text":"正在给笔记补目录"}', "stop")
            ],
            ("life_detail", "block_summary"): [Response('{"summary":"目录写完了"}', "stop")],
        },
    )
    service = LLM(config.llm, clock, Rng(5), provider, cast(LLMLedger, ledger))
    await clock.advance(timedelta())
    try:
        summary = clock.spawn(
            run_world_job(service, config, WorldJob(new_id(), "block_summary", {}), Perception()),
            name="summary",
        )
        detail = clock.spawn(
            run_world_job(service, config, WorldJob(new_id(), "elaborate_block", {}), Perception()),
            name="detail",
        )
        chat = clock.spawn(
            service.call(route="chat", messages=MESSAGES, output=Output), name="chat"
        )
        await clock.advance(timedelta())
        assert summary.result()["summary"] == "目录写完了"
        assert detail.result() == {"detail_text": "正在给笔记补目录"}
        assert chat.result().output.reply == "你好呀"
        assert {request.purpose for request in provider.requests} == {
            "elaborate_block",
            "block_summary",
            None,
        }
        assert len(ledger.requests) == 3
    finally:
        await service.close()
        await clock.close()


@pytest.mark.asyncio
async def test_memory_workers_send_schema_guidance_and_keep_route_scripts_separate(
    settings: LLMConfig,
) -> None:
    clock = SimClock(START)
    digest = json.dumps(
        {"episodes": [{"text": "回想起宁波咖啡店", "occurred_at": START.isoformat()}]},
        ensure_ascii=False,
    )
    provider = FakeProvider(
        clock,
        [OK],
        by_request={
            ("digest", "digest"): [Response(digest, "stop")],
            ("consolidate", "consolidate"): [Response('{"tomorrow_notes":"去逛咖啡店"}', "stop")],
        },
    )
    service = LLM(settings, clock, Rng(5), provider, cast(LLMLedger, MemoryLedger()))
    await clock.advance(timedelta())
    try:
        embedded = FakeEmbedder()
        stored_time = START.astimezone(UTC).isoformat()
        source = {
            "audience": audience_payload(SELF_AUDIENCE),
            "episodes": [{"text": "白天去了咖啡店", "occurred_at": stored_time}],
        }
        messages = [{"text": "昨天去了宁波咖啡店", "sent_world_time": stored_time}]
        handles = {"A1": {"promise_id": str(new_id()), "due": stored_time}}
        digest_task = clock.spawn(
            run_memory_job(
                service,
                embedded,
                MemoryWork(
                    MemoryJob(new_id(), "digest", "digest", START, new_id()),
                    {
                        "audience": source["audience"],
                        "messages": messages,
                        "commitment_handles": handles,
                    },
                    "固定角色前缀",
                ),
            ),
            name="digest-example",
        )
        bedtime = clock.spawn(
            run_memory_job(
                service,
                embedded,
                MemoryWork(
                    MemoryJob(new_id(), "consolidate", "bedtime", START),
                    {"buckets": [source], "wake_day": START.date().isoformat()},
                    "固定角色前缀",
                ),
            ),
            name="consolidate-example",
        )
        chat = clock.spawn(
            service.call(route="chat", messages=MESSAGES, output=Output), name="chat-unaffected"
        )
        await clock.advance(timedelta())
        assert chat.result().output.reply == "你好呀"
        result = digest_task.result()
        assert result["fingerprint"] == embedded.fingerprint
        assert result["vectors"] == await embedded.embed_documents(["回想起宁波咖啡店"])
        assert bedtime.result()["products"] == [
            {
                "output": {
                    "episodes": [],
                    "self_notes": [],
                    "tomorrow_notes": "去逛咖啡店",
                    "impressions": [],
                },
                "vectors": None,
            },
        ]
        assert {(request.route, request.purpose) for request in provider.requests} == {
            ("chat", None),
            ("digest", "digest"),
            ("consolidate", "consolidate"),
        }
        for request in provider.requests:
            if request.purpose in ("digest", "consolidate"):
                guidance = request.messages[0]["content"]
                assert isinstance(guidance, str) and guidance.startswith("固定角色前缀")
                assert "样例" in guidance
                content = request.messages[1]["content"]
                assert isinstance(content, str)
                prompt = json.loads(content)
                if request.purpose == "digest":
                    assert prompt["messages"][0]["sent_world_time"] == START.isoformat()
                    assert prompt["active_commitments"]["A1"] == {"due": START.isoformat()}
                    example = json.loads(guidance.rsplit("样例：", 1)[1])
                    draft = _DigestReply.model_validate(example)
                    assert draft.episodes and draft.facts and draft.terms and draft.person_mentions
                    assert {item.kind for item in draft.commitments} == {"care", "promise"}
                    assert draft.commitment_updates
                    assert "纯提问、待回忆的内容和一次性寒暄不写入 facts" in guidance
                    assert '角色本人的事实写 subject="self"' in guidance
                    assert '当前对话人的事实写 subject="对方"' in guidance
                    assert "第三方的事实保留原称谓" in guidance and "subject_person_id" in guidance
                else:
                    assert prompt["episodes"][0]["occurred_at"] == START.isoformat()
                    assert "禁止原样复述或照抄单条输入经历" in guidance
        assert messages[0]["sent_world_time"] == stored_time
        assert handles["A1"]["due"] == stored_time
        assert source["episodes"][0]["occurred_at"] == stored_time
    finally:
        await service.close()
        await clock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["remote", "data_url", "whole_field"])
async def test_replay_rejects_redacted_image_reply_without_validation_or_repair(
    settings, tmp_path, kind
) -> None:
    output_model: type[BaseModel]
    if kind == "remote":
        reference = "https://images.invalid/download/猫(1)?fileid=A<b>&rkey=PRIVATE"
        messages, output_model = image_messages(reference), ImageReply
        content = {"image": reference}
    else:
        data = "YWJjZA==" if kind == "data_url" else encodebytes(b"a" * 40_000).decode()
        reference = f"data:image/png;base64,{data}"
        messages, output_model = MESSAGES, Output
        content = {"reply": "收到", "notes": reference}
    raw = Response(json.dumps(content, ensure_ascii=False), "stop")
    path = tmp_path / "image-reply.json"
    clock = RealClock()
    fake = FakeProvider(clock, [raw])
    recording = LLM(
        settings, clock, Rng(5), RecordingProvider(fake, path), cast(LLMLedger, MemoryLedger())
    )
    try:
        initial = await recording.call(route="vision", messages=messages, output=output_model)
        assert initial.output == output_model.model_validate(content)
        assert len(initial.call_ids) == len(fake.requests) == 1
    finally:
        await recording.close()

    replay_ledger = MemoryLedger()
    replay = LLM(settings, clock, Rng(5), ReplayProvider(path), cast(LLMLedger, replay_ledger))
    try:
        with pytest.raises(CassetteUnfaithful, match="已脱敏的图片引用，无法保真回放") as error:
            await replay.call(route="vision", messages=messages, output=output_model)
        assert isinstance(error.value, CassetteMiss)
        assert len(replay_ledger.requests) == 1
        assert [outcome.status for outcome in replay_ledger.outcomes.values()] == ["error"]
        persisted = path.read_text()
        assert "[image " in persisted
        assert ("rkey=PRIVATE" if kind == "remote" else "data:image/png;") not in persisted
    finally:
        await replay.close()
        await clock.close()


@pytest.mark.asyncio
async def test_clean_replies_keep_distinct_keys_for_different_image_media_types(tmp_path) -> None:
    png = "data:image/png;base64,YQ=="
    jpeg = "data:image/jpeg;base64,YQ=="
    path = tmp_path / "image-types.json"
    clock = RealClock()
    recorder = RecordingProvider(FakeProvider(clock, []), path)
    requests = [Request("m", image_messages(url), "none", 50) for url in (png, jpeg)]
    descriptions = [Response('{"reply":"PNG"}', "stop"), Response('{"reply":"JPEG"}', "stop")]
    try:
        for request, reply in zip(requests, descriptions, strict=True):
            recorder.record(request, reply)
        stored = path.read_text()
        assert len(json.loads(stored)) == 2
        assert png not in stored and jpeg not in stored
        replay = ReplayProvider(path)
        for request, reply in zip(requests, descriptions, strict=True):
            assert await replay.complete(request) == reply
    finally:
        await recorder.close()
        await clock.close()


def test_ledger_cannot_be_shared_by_two_llms(settings) -> None:
    clock = SimClock(START)
    provider = FakeProvider(clock, [])
    ledger = LLMLedger(settings, clock, new_id(), AsyncConnectionPool(open=False))
    assert LLM(settings, clock, Rng(5), provider, ledger) is not None
    with pytest.raises(RuntimeError, match="LLM"):
        LLM(settings, clock, Rng(5), provider, ledger)


@pytest.mark.asyncio
async def test_simclock_requires_injected_provider_before_opening_ledger(monkeypatch) -> None:
    config = load_config(Path("config/sandbox.toml"), read_dotenv=False)
    clock = SimClock(START)

    async def fail_to_open(*args, **kwargs):
        pytest.fail("模拟时钟缺 Provider 时，应在打开账本前拒绝")

    monkeypatch.setattr(llm_service, "open_ledger", fail_to_open)
    try:
        with pytest.raises(ConfigError, match="显式传入"):
            await LLM.open(config, clock)
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_chat_output_options_and_detail_limit_reach_provider(settings: LLMConfig) -> None:
    response = Response('{"reply":"seen_no_reply","inner_thought":"先不回啦"}', "stop")
    clock, provider, _, service = rig(settings, response)
    messages = build_chat_prompt(
        START, "上课", "小陈", [ChatLine(START, "我到教室了", 1)], read_watermark_seq=1
    )
    await clock.advance(timedelta(0))
    task = clock.spawn(
        service.call(route="chat", messages=messages, output=ChatOutput), name="chat"
    )
    try:
        await clock.advance(timedelta(0))
        assert task.result().output.reply == "seen_no_reply"
        (request,) = provider.requests
        instructions, conversation = request.messages
        assert instructions["role"] == "system"
        assert isinstance(instructions["content"], str)
        rules, sample = instructions["content"].split("请只输出一个 json 对象。样例：", 1)
        assert all(choice in rules for choice in ("now", "later", "seen_no_reply"))
        assert "later_minutes" in rules
        assert "选 now 要写 messages" in rules and "话少时一条说完" in rules
        assert (
            '格式是 {"message_key": "m1", "text": "…"}，'
            "指向你说出这件事的那一条，那一条不超过 40 字" in rules
        )
        assert "普通话题，你问过一次对方没接，就放下" in rules
        example = ChatOutput.model_validate_json(sample)
        assert example.reply == "now"
        assert len(example.messages) == 1 and not example.new_details
        assert conversation["role"] == "user"
        assert "你此刻在上课。" in conversation["content"]
        assert "我到教室了" in conversation["content"]
    finally:
        await service.close()
        await clock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("probe", [False, True], ids=["call", "probe"])
@pytest.mark.parametrize(
    ("model", "expected_effort"),
    [(MODEL_WITH_MINIMUM_EFFORT, "minimal"), ("hy4", "none")],
)
async def test_call_and_probe_send_effective_reasoning_effort(
    settings_with_minimum_effort: LLMConfig, probe: bool, model: str, expected_effort: str
) -> None:
    settings = settings_with_minimum_effort
    changed = settings if probe else tuned(settings, model=model)
    clock, provider, ledger, service = rig(changed, OK)
    await clock.advance(timedelta(0))
    call = (
        service.probe(route="chat", messages=MESSAGES, output=Output, model=model)
        if probe
        else service.call(route="chat", messages=MESSAGES, output=Output)
    )
    task = clock.spawn(call, name="chat")
    try:
        await clock.advance(timedelta(0))
        assert task.result().model == model
        (request,) = provider.requests
        (row,) = ledger.requests
        assert request.reasoning_effort == row.reasoning_effort == expected_effort
    finally:
        await service.close()
        await clock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("primary_model", "fallback_effort", "expected_efforts"),
    [
        ("deepseek-v4.1-flash", "none", ["none", "minimal"]),
        (MODEL_WITH_MINIMUM_EFFORT, "minimal", ["minimal"]),
        (MODEL_WITH_MINIMUM_EFFORT, "low", ["minimal", "low"]),
    ],
)
async def test_fallback_deduplicates_by_effective_reasoning_effort(
    settings_with_minimum_effort: LLMConfig,
    primary_model: str,
    fallback_effort: str,
    expected_efforts: list[str],
) -> None:
    fallback = ModelChoice(model=MODEL_WITH_MINIMUM_EFFORT, reasoning_effort=fallback_effort)
    changed = tuned(settings_with_minimum_effort, model=primary_model, fallback=fallback)
    clock, provider, ledger, service = rig(changed, RequestRejected(), OK)
    await clock.advance(timedelta(0))
    task = clock.spawn(service.call(route="chat", messages=MESSAGES, output=Output), name="chat")
    try:
        await clock.advance(timedelta(0))
        expected_models = [primary_model]
        if len(expected_efforts) == 1:
            with pytest.raises(LLMUnavailable):
                task.result()
        else:
            assert task.result().model == fallback.model
            expected_models.append(fallback.model)
        expected = list(zip(expected_models, expected_efforts, strict=True))
        assert [
            (request.model, request.reasoning_effort) for request in provider.requests
        ] == expected
        assert [(row.model, row.reasoning_effort) for row in ledger.requests] == expected
    finally:
        await service.close()
        await clock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("steps", "statuses", "uses_fallback"),
    [
        ([Response("bad json", "stop"), OK], ["invalid_output", "ok"], False),
        (
            [Response("  ", "stop"), Response('{"reply": 3}', "stop"), OK],
            ["invalid_output", "invalid_output", "ok"],
            True,
        ),
        ([RequestRejected(), OK], ["error", "ok"], True),
    ],
)
async def test_repair_and_fallback(settings, steps, statuses, uses_fallback) -> None:
    clock, provider, ledger, service = rig(settings, *steps)
    await clock.advance(timedelta(0))
    task = clock.spawn(service.call(route="chat", messages=MESSAGES, output=Output), name="chat")
    try:
        await clock.advance(timedelta(0))
        result = task.result()
        assert result.output.reply == "你好呀"
        assert [ledger.outcomes[call_id].status for call_id in result.call_ids] == statuses
        assert [row.attempt for row in ledger.requests] == list(range(1, len(statuses) + 1))
        assert all(row.fallback_of == result.call_ids[0] for row in ledger.requests[1:])
        assert len({row.trace_id for row in ledger.requests}) == 1
        assert len({row.span_id for row in ledger.requests}) == len(statuses)
        route = settings.routes["chat"]
        assert route.fallback is not None
        expected = route.fallback.model if uses_fallback else route.model
        effort = route.fallback.reasoning_effort if uses_fallback else route.reasoning_effort
        assert result.model == expected
        assert provider.requests[-1].reasoning_effort == effort
        assert "人设\n\n" in provider.requests[0].messages[0]["content"]
        assert "json" in provider.requests[0].messages[0]["content"]
        if not isinstance(steps[0], RequestRejected):
            assert provider.requests[1].messages[-2]["content"] == steps[0].content
            assert "校验失败" in provider.requests[1].messages[-1]["content"]
        if uses_fallback:
            assert len(provider.requests[-1].messages) == len(MESSAGES)
    finally:
        await clock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("usage", "cost_source", "expected_cost", "missing"),
    [
        (None, "estimate", None, True),
        ({"prompt_tokens": 0, "completion_tokens": 0}, "estimate", Decimal("0"), False),
        ({"cost_cny": "0.2"}, "platform", Decimal("0.2"), True),
    ],
)
async def test_missing_usage_is_charged_without_overwriting_platform_cost(
    settings, usage, cost_source, expected_cost, missing
) -> None:
    body = {"choices": [{"message": {"content": OK.content}, "finish_reason": "stop"}]}
    if usage is not None:
        body["usage"] = usage
    clock, _, ledger, service = rig(settings, Response.from_body(body))
    await clock.advance(timedelta(0))
    task = clock.spawn(service.call(route="chat", messages=MESSAGES, output=Output), name="chat")
    try:
        await clock.advance(timedelta(0))
        (call_id,) = task.result().call_ids
        outcome = ledger.outcomes[call_id]
        assert outcome.status == "ok" and outcome.cost_source == cost_source
        if expected_cost is None:
            assert outcome.cost == ledger.requests[0].reserved_cost > 0
        else:
            assert outcome.cost == expected_cost
        assert outcome.input_tokens == (None if missing else 0)
        assert outcome.payload.get("usage_missing", False) is missing
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_world_context_keeps_provider_prefix_stable_across_dates_and_promises(settings):
    pack = load_character()
    initial = initial_world_state(pack, world_seed=7, rules_version="m3-v1")
    cases = [
        ("2026-11-26T08:00:00+08:00", 0, "考过两次六级"),
        ("2026-12-13T08:00:00+08:00", 0, "考过三次六级"),
        ("2027-02-21T08:00:00+08:00", 0, "大四下学期"),
        ("2026-12-13T08:00:00+08:00", 1, "考过三次六级"),
        ("2026-12-13T08:00:00+08:00", 2, "考过三次六级"),
    ]
    turns = []
    for stamp, count, expected in cases:
        now = datetime.fromisoformat(stamp)
        state = advance_world(initial, now).state
        due = [
            DuePromise(
                handle=f"P{index}",
                promise_id=UUID(int=index),
                run_seq=index,
                topic=f"第 {index} 件事",
                when_text="今天",
            )
            for index in range(1, count + 1)
        ]
        output = chat_output_for(
            PromiseSnapshot(due_promises=due, validation_basis=now, date_rules=PromiseDateRules())
        )
        prompt = build_chat_prompt(
            now,
            "空闲",
            "小陈",
            [],
            read_watermark_seq=0,
            due_promises=due,
            voice=pack.voice,
            world_context=state,
        )
        turns.append((prompt, output, expected, [entry.handle for entry in due]))
    responses = [
        Response(json.dumps(output.model_json_schema()["example"], ensure_ascii=False), "stop")
        for _, output, _, _ in turns
    ]
    clock, provider, _, service = rig(settings, *responses)
    try:
        await clock.advance(timedelta(0))
        for prompt, output, _, _ in turns:
            task = clock.spawn(
                service.call(route="chat", messages=prompt, output=output), name="chat"
            )
            await clock.advance(timedelta(0))
            task.result()
        systems = []
        prefixes = []
        for request, (_, _, expected, handles) in zip(provider.requests, turns, strict=True):
            system, turn = (message["content"] for message in request.messages)
            assert isinstance(system, str) and isinstance(turn, str)
            assert expected in turn
            prefix, example = system.split("请只输出一个 json 对象。样例：", 1)
            assert [row["handle"] for row in json.loads(example)["due_promises"]] == handles
            systems.append(system.encode("utf-8"))
            prefixes.append(prefix.encode("utf-8"))
        assert len(set(systems[:3])) == 1
        assert len(set(prefixes)) == 1
        assert prefixes[0].startswith(pack.voice.fixed_system_prefix.encode("utf-8"))
    finally:
        await service.close()
        await clock.close()


@pytest.mark.asyncio
async def test_recording_failure_happens_after_charging_and_does_not_discard_reply(
    settings, tmp_path, monkeypatch, caplog
) -> None:
    clock = SimClock(START)
    ledger = MemoryLedger()
    reply = Response.from_body(
        {
            "choices": [{"message": {"content": OK.content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10},
        }
    )
    fake = FakeProvider(clock, [reply])
    recorder = RecordingProvider(fake, tmp_path / "cassette.json")
    attempted = []

    chat_model = settings.models[settings.routes["chat"].model]
    expected_cost = (
        Decimal(100) * chat_model.input_per_mtok + Decimal(10) * chat_model.output_per_mtok
    ) / Decimal(1_000_000)

    def fail_to_record(request, response):
        (outcome,) = ledger.outcomes.values()
        assert outcome.cost == expected_cost and outcome.output_tokens == 10
        assert request == fake.requests[0] and response is reply
        attempted.append(True)
        raise OSError("private file path")

    monkeypatch.setattr(recorder, "record", fail_to_record)
    service = LLM(settings, clock, Rng(5), recorder, cast(LLMLedger, ledger))
    await clock.advance(timedelta(0))
    task = clock.spawn(service.call(route="chat", messages=MESSAGES, output=Output), name="chat")
    try:
        await clock.advance(timedelta(0))
        assert task.result().output.reply == "你好呀"
        assert attempted == [True]
        assert "账本已结算" in caplog.text and "private file path" not in caplog.text
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_truncation_doubles_and_caps_tokens(settings) -> None:
    base = settings.routes["chat"]
    ceiling = settings.models[base.model].max_output_tokens
    changed = tuned(settings, max_tokens=ceiling - 5)
    clock, provider, ledger, service = rig(changed, Response('{"reply":"', "length"), OK)
    await clock.advance(timedelta(0))
    task = clock.spawn(service.call(route="chat", messages=MESSAGES, output=Output), name="chat")
    try:
        await clock.advance(timedelta(0))
        result = task.result()
        assert [req.max_tokens for req in provider.requests] == [ceiling - 5, ceiling]
        assert provider.requests[0].messages == provider.requests[1].messages
        assert ledger.outcomes[result.call_ids[0]].finish_reason == "length"
    finally:
        await clock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "finish_reason", "tokens", "expected_limit", "first_error"),
    [
        ('{"reply": "还没', None, 16, 10, "truncated"),
        ('{"reply": 1e', None, 5, 10, "truncated"),
        (OK.content, None, 16, None, None),
        (OK.content, "length", 1, 10, "truncated"),
        ('{"reply":', None, 4, 5, "invalid_output"),
        ('{"reply": }', None, 16, 5, "invalid_output"),
        ('{"reply": 12}', None, 16, 5, "invalid_output"),
    ],
)
async def test_truncation_inference_only_for_incomplete_json_at_token_limit(
    settings, content, finish_reason, tokens, expected_limit, first_error
) -> None:
    first = Response(content, finish_reason, Usage(input_tokens=9, output_tokens=tokens))
    changed = tuned(settings, max_tokens=5)
    clock, provider, ledger, service = rig(changed, first, OK)
    await clock.advance(timedelta(0))
    task = clock.spawn(service.call(route="chat", messages=MESSAGES, output=Output), name="chat")
    try:
        await clock.advance(timedelta(0))
        result = task.result()
        assert result.output.reply == "你好呀"
        assert ledger.outcomes[result.call_ids[0]].error_kind == first_error
        if expected_limit is None:
            assert [request.max_tokens for request in provider.requests] == [5]
        else:
            assert [request.max_tokens for request in provider.requests] == [5, expected_limit]
            first_request, second_request = provider.requests
            assert (first_request.messages == second_request.messages) == (
                first_error == "truncated"
            )
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_all_invalid_raises_and_missing_example_never_requests(settings) -> None:
    invalid = Response(None, "stop")
    clock, provider, _, service = rig(settings, invalid, invalid, invalid, invalid)
    await clock.advance(timedelta(0))
    missing = clock.spawn(
        service.call(route="chat", messages=MESSAGES, output=NoExample), name="missing"
    )
    task = clock.spawn(service.call(route="chat", messages=MESSAGES, output=Output), name="chat")
    try:
        await clock.advance(timedelta(0))
        with pytest.raises(ValueError, match="example"):
            missing.result()
        with pytest.raises(LLMUnavailable):
            task.result()
        assert len(provider.requests) == 4
        assert provider.requests[1].model != provider.requests[2].model
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_soft_limit_only_switches_non_chat(settings_with_minimum_effort: LLMConfig) -> None:
    settings = settings_with_minimum_effort
    cheap = MODEL_WITH_MINIMUM_EFFORT
    changed = tuned(tuned(settings, soft_limit_model=cheap), route="digest", soft_limit_model=cheap)
    clock, provider, _, service = rig(changed, OK, OK, soft_limit=True)
    await clock.advance(timedelta(0))
    chat = clock.spawn(service.call(route="chat", messages=MESSAGES, output=Output), name="chat")
    digest = clock.spawn(
        service.call(route="digest", messages=MESSAGES, output=Output), name="digest"
    )
    try:
        await clock.advance(timedelta(0))
        assert chat.result().model == settings.routes["chat"].model
        assert digest.result().model == cheap
        assert chat.result().soft_limited and digest.result().soft_limited
        assert {req.model: req.reasoning_effort for req in provider.requests} == {
            cheap: "minimal",
            settings.routes["chat"].model: "none",
        }
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_soft_limit_does_not_try_expensive_fallback_after_cheap_model_rejection(
    settings_with_minimum_effort: LLMConfig,
) -> None:
    settings = settings_with_minimum_effort
    cheap = MODEL_WITH_MINIMUM_EFFORT
    fallback = settings.routes["digest"].fallback.model_copy(update={"model": "glm-5.2"})
    changed = tuned(settings, route="digest", soft_limit_model=cheap, fallback=fallback)
    clock, provider, ledger, service = rig(changed, RequestRejected(), OK, soft_limit=True)
    await clock.advance(timedelta(0))
    task = clock.spawn(
        service.call(route="digest", messages=MESSAGES, output=Output), name="digest"
    )
    try:
        await clock.advance(timedelta(0))
        with pytest.raises(LLMUnavailable):
            task.result()
        assert [(request.model, request.reasoning_effort) for request in provider.requests] == [
            (cheap, "minimal")
        ]
        assert [(row.model, row.reasoning_effort) for row in ledger.requests] == [
            (cheap, "minimal")
        ]
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_soft_limit_model_reuses_same_fallback_effort_and_is_attempted_once(
    settings_with_minimum_effort: LLMConfig,
) -> None:
    fallback = ModelChoice(model=MODEL_WITH_MINIMUM_EFFORT, reasoning_effort="low")
    changed = tuned(
        settings_with_minimum_effort,
        route="digest",
        soft_limit_model=fallback.model,
        fallback=fallback,
    )
    clock, provider, ledger, service = rig(changed, RequestRejected(), OK, soft_limit=True)
    await clock.advance(timedelta(0))
    task = clock.spawn(
        service.call(route="digest", messages=MESSAGES, output=Output), name="digest"
    )
    try:
        await clock.advance(timedelta(0))
        with pytest.raises(LLMUnavailable):
            task.result()
        (request,) = provider.requests
        (row,) = ledger.requests
        assert (request.model, request.reasoning_effort) == (fallback.model, "low")
        assert (row.model, row.reasoning_effort) == (fallback.model, "low")
    finally:
        await service.close()
        await clock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("first", [Response('{"reply":', "length"), GatewayError("0")])
async def test_retry_rechecks_soft_limit_with_current_request(settings, first) -> None:
    cheap = "deepseek-v4.1-flash-eco"
    changed = tuned(settings, route="digest", soft_limit_model=cheap)
    clock, provider, ledger, service = rig(changed, first, OK)
    ledger.soft_from_attempt = 2
    await clock.advance(timedelta(0))
    task = clock.spawn(
        service.call(route="digest", messages=MESSAGES, output=Output), name="digest"
    )
    try:
        await clock.advance(timedelta(0))
        assert task.result().model == cheap
        assert task.result().soft_limited
        primary, retry = provider.requests
        assert primary.model == settings.routes["digest"].model
        assert retry.model == cheap
        assert retry.max_tokens == primary.max_tokens * (2 if isinstance(first, Response) else 1)
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_five_calls_use_three_slots(settings) -> None:
    clock, _, ledger, service = rig(settings, *[FakeStep(OK, delay_seconds=10)] * 5)
    await clock.advance(timedelta(0))
    tasks = [
        clock.spawn(service.call(route="chat", messages=MESSAGES, output=Output), name=f"chat-{i}")
        for i in range(5)
    ]
    try:
        await clock.advance(timedelta(0))
        assert len(ledger.requests) == 3 and not ledger.outcomes
        await clock.advance(timedelta(seconds=10))
        assert [task.done() for task in tasks] == [True, True, True, False, False]
        assert len(ledger.requests) == 5 and len(ledger.outcomes) == 3
        await clock.advance(timedelta(seconds=10))
        for task in tasks:
            assert task.result().output.reply == "你好呀"
        assert [row.world_time for row in ledger.requests] == [START] * 3 + [
            START + timedelta(seconds=10)
        ] * 2
    finally:
        await clock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_deadline_or_cancel_releases_slot_after_terminalization(settings, cancel) -> None:
    changed = tuned(settings, deadline_seconds=5)
    changed = changed.model_copy(
        update={"provider": changed.provider.model_copy(update={"max_concurrency": 1})}
    )
    clock, _, ledger, service = rig(changed, FakeStep(OK, delay_seconds=20), OK)
    await clock.advance(timedelta(0))

    async def first() -> str:
        try:
            await service.call(route="chat", messages=MESSAGES, output=Output)
        except asyncio.CancelledError:
            assert cancel
            return "cancelled"
        return "unexpected success"

    one = clock.spawn(first(), name="slow")
    two = clock.spawn(
        service.call(route="digest", messages=MESSAGES, output=Output), name="waiting"
    )
    try:
        await clock.advance(timedelta(0))
        assert len(ledger.requests) == 1
        if cancel:
            await clock.advance(timedelta(seconds=1))
            one.cancel()
            await clock.advance(timedelta(0))
            assert one.result() == "cancelled"
        else:
            await clock.advance(timedelta(seconds=5))
            with pytest.raises(DeadlineExceeded):
                one.result()
        assert ledger.outcomes[ledger.requests[0].call_id].status == (
            "abandoned" if cancel else "timeout"
        )
        assert two.result().output.reply == "你好呀"
    finally:
        await clock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("deadline_first", [False, True])
async def test_cancellation_during_terminal_write_waits_before_releasing_slot(
    settings, monkeypatch, deadline_first
) -> None:
    changed = tuned(settings, deadline_seconds=2)
    changed = changed.model_copy(
        update={"provider": changed.provider.model_copy(update={"max_concurrency": 1})}
    )
    clock, provider, ledger, service = rig(changed, FakeStep(OK, delay_seconds=20), OK)
    await clock.advance(timedelta(0))
    settling = clock.event()
    allow_commit = clock.event()
    finish = ledger.finish

    async def controlled_finish(call_id, outcome, *, event=None):
        if call_id == ledger.requests[0].call_id:
            settling.set()
            await allow_commit.wait()
        await finish(call_id, outcome, event=event)

    async def first_call():
        with pytest.raises(asyncio.CancelledError):
            await service.call(route="chat", messages=MESSAGES, output=Output)

    monkeypatch.setattr(ledger, "finish", controlled_finish)
    first = clock.spawn(first_call(), name="interrupted")
    second = clock.spawn(
        service.call(route="digest", messages=MESSAGES, output=Output), name="queued"
    )
    try:
        await clock.advance(timedelta(0))
        if deadline_first:
            await clock.advance(timedelta(seconds=2))
        else:
            first.cancel()
            await clock.advance(timedelta(0))
        assert settling.is_set()
        first.cancel()
        await clock.advance(timedelta(0))
        assert not first.done() and not second.done()
        assert not ledger.outcomes and len(provider.requests) == 1

        allow_commit.set()
        await clock.advance(timedelta(0))
        first.result()
        assert second.result().output.reply == "你好呀"
        assert ledger.outcomes[ledger.requests[0].call_id].status == (
            "timeout" if deadline_first else "abandoned"
        )
        assert len(provider.requests) == 2
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_settlement_retries_identical_outcome_before_returning_slot(
    settings, monkeypatch
) -> None:
    changed = tuned(settings, deadline_seconds=0.25)
    changed = changed.model_copy(
        update={"provider": changed.provider.model_copy(update={"max_concurrency": 1})}
    )
    clock, provider, ledger, service = rig(changed, OK, OK)
    writes = []
    finish = ledger.finish

    async def finish_with_one_failure(call_id, outcome, *, event=None):
        if call_id == ledger.requests[0].call_id:
            writes.append((clock.now(), call_id, outcome, event))
            if len(writes) == 1:
                raise QueryCanceled()
        await finish(call_id, outcome, event=event)

    monkeypatch.setattr(ledger, "finish", finish_with_one_failure)
    await clock.advance(timedelta(0))
    first = clock.spawn(service.call(route="chat", messages=MESSAGES, output=Output), name="first")
    second = clock.spawn(
        service.call(route="digest", messages=MESSAGES, output=Output), name="next"
    )
    try:
        await clock.advance(timedelta(seconds=0.5))
        assert len(writes) == 1
        assert len(provider.requests) == 1 and not ledger.outcomes
        assert not first.done() and not second.done()

        await clock.advance(timedelta(seconds=0.5))
        (call_id,) = first.result().call_ids
        assert ledger.outcomes[call_id].status == "ok"
        assert second.result().output.reply == "你好呀"
        assert len(provider.requests) == 2
        assert len(writes) == 2 and writes[1][1:] == writes[0][1:]
        assert writes[1][0] - writes[0][0] == timedelta(seconds=1)
    finally:
        await clock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("auth_failed", [False, True])
async def test_permanent_settlement_failure_stops_admission_and_preserves_original_outcome(
    settings, monkeypatch, caplog, auth_failed
) -> None:
    changed = tuned(settings, deadline_seconds=0.25)
    engine_error = LLMAuthError()
    clock, provider, ledger, service = rig(changed, engine_error if auth_failed else OK)
    writes = []
    returned_slots = []
    release = service._slots.release

    def track_release():
        returned_slots.append(True)
        release()

    async def fail_finish(call_id, outcome, *, event=None):
        writes.append((clock.now(), call_id, outcome, event))
        raise QueryCanceled("private database error")

    monkeypatch.setattr(service._slots, "release", track_release)
    monkeypatch.setattr(ledger, "finish", fail_finish)
    await clock.advance(timedelta(0))
    first = clock.spawn(service.call(route="chat", messages=MESSAGES, output=Output), name="first")
    try:
        await clock.advance(timedelta(seconds=1))
        assert len(writes) == 2 and not first.done()
        await clock.advance(timedelta(seconds=1))
        call_id = ledger.requests[0].call_id
        if auth_failed:
            with pytest.raises(LLMAuthError) as error:
                first.result()
            assert error.value is engine_error
        else:
            assert first.result().output.reply == "你好呀"
            assert first.result().call_ids == (call_id,)
        assert [entry[0] - START for entry in writes] == [timedelta(seconds=i) for i in range(3)]
        assert all(entry[1:] == writes[0][1:] for entry in writes)
        assert not returned_slots and not ledger.outcomes
        assert str(call_id) in caplog.text and "private database error" not in caplog.text

        second = clock.spawn(
            service.call(route="digest", messages=MESSAGES, output=Output), name="refused"
        )
        await clock.advance(timedelta(0))
        with pytest.raises(LLMUnavailable, match="检查数据库"):
            second.result()
        assert len(provider.requests) == len(ledger.requests) == 1
        assert not returned_slots
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_permanent_settlement_failure_wakes_queued_calls_without_releasing_slot(
    settings, monkeypatch
) -> None:
    changed = settings.model_copy(
        update={"provider": settings.provider.model_copy(update={"max_concurrency": 1})}
    )
    clock, provider, ledger, service = rig(changed, OK)

    async def fail_finish(call_id, outcome, *, event=None):
        raise QueryCanceled()

    def unexpected_release():
        pytest.fail("结账失败的名额不应归还")

    monkeypatch.setattr(ledger, "finish", fail_finish)
    monkeypatch.setattr(service._slots, "release", unexpected_release)
    await clock.advance(timedelta(0))
    first = clock.spawn(service.call(route="chat", messages=MESSAGES, output=Output), name="first")
    await clock.advance(timedelta(0))
    queued = [
        clock.spawn(
            service.call(route="digest", messages=MESSAGES, output=Output), name=f"queued-{i}"
        )
        for i in range(3)
    ]
    try:
        await clock.advance(timedelta(seconds=1))
        assert not first.done() and all(not call.done() for call in queued)

        await clock.advance(timedelta(seconds=1))
        assert first.result().output.reply == "你好呀"
        assert all(call.done() for call in queued)
        for call in queued:
            with pytest.raises(LLMUnavailable, match="检查数据库"):
                call.result()
        assert len(provider.requests) == len(ledger.requests) == 1
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_retry_after_releases_slot_and_counts_toward_deadline(settings) -> None:
    changed = tuned(settings, deadline_seconds=3)
    changed = changed.model_copy(
        update={"provider": changed.provider.model_copy(update={"max_concurrency": 1})}
    )
    clock, provider, _, service = rig(changed, GatewayError(retry_after="4"), OK)
    await clock.advance(timedelta(0))
    one = clock.spawn(service.call(route="chat", messages=MESSAGES, output=Output), name="backoff")
    two = clock.spawn(service.call(route="digest", messages=MESSAGES, output=Output), name="other")
    try:
        await clock.advance(timedelta(0))
        assert two.result().output.reply == "你好呀"
        assert not one.done()
        await clock.advance(timedelta(seconds=3))
        with pytest.raises(DeadlineExceeded):
            one.result()
        assert len(provider.requests) == 2
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_auth_opens_circuit_without_fallback(settings) -> None:
    clock, provider, ledger, service = rig(settings, LLMAuthError(), OK)
    await clock.advance(timedelta(0))
    one = clock.spawn(service.call(route="chat", messages=MESSAGES, output=Output), name="auth")
    two = clock.spawn(service.call(route="digest", messages=MESSAGES, output=Output), name="denied")
    try:
        await clock.advance(timedelta(0))
        with pytest.raises(LLMAuthError):
            one.result()
        with pytest.raises(CircuitOpen):
            two.result()
        assert len(provider.requests) == 1
        assert [event.event_type for event in ledger.events] == [EventType.LLM_CIRCUIT_OPENED]
        assert ledger.events[0].payload["reason"] == "auth"
    finally:
        await clock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("after_recovery", [False, True])
async def test_late_auth_reopens_recovered_circuit_and_does_not_duplicate_open(
    settings, after_recovery
) -> None:
    changed = settings.model_copy(
        update={
            "circuit": settings.circuit.model_copy(
                update={"failure_threshold": 1, "cooldown_seconds": 3}
            )
        }
    )
    auth_delay = 5 if after_recovery else 1
    clock, provider, ledger, service = rig(
        changed, FakeStep(LLMAuthError(), delay_seconds=auth_delay), GatewayError(), OK
    )
    await clock.advance(timedelta(0))

    def probe(name):
        return clock.spawn(service.probe(route="chat", messages=MESSAGES, output=Output), name=name)

    slow = probe("old credentials")
    trigger = probe("trigger open")
    try:
        await clock.advance(timedelta(0))
        with pytest.raises(LLMUnavailable):
            trigger.result()

        if not after_recovery:
            await clock.advance(timedelta(seconds=1))
            with pytest.raises(LLMAuthError):
                slow.result()
            assert [event.event_type for event in ledger.events] == [EventType.LLM_CIRCUIT_OPENED]

        await clock.advance_to(START + timedelta(seconds=3))
        trial = probe("recover gateway")
        await clock.advance(timedelta(0))
        assert trial.result().output.reply == "你好呀"
        assert [event.event_type for event in ledger.events] == [
            EventType.LLM_CIRCUIT_OPENED,
            EventType.LLM_CIRCUIT_CLOSED,
        ]

        if after_recovery:
            await clock.advance(timedelta(seconds=2))
            with pytest.raises(LLMAuthError):
                slow.result()
            assert ledger.events[-1].event_type == EventType.LLM_CIRCUIT_OPENED
            assert ledger.events[-1].payload["reason"] == "auth"
            refused = probe("must stay open")
            await clock.advance(timedelta(0))
            with pytest.raises(CircuitOpen):
                refused.result()
        assert len(provider.requests) == 3
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_hard_budget_refusal_precedes_open_circuit(settings) -> None:
    clock, provider, ledger, service = rig(settings, LLMAuthError())
    await clock.advance(timedelta(0))

    def probe():
        return clock.spawn(
            service.probe(route="chat", messages=MESSAGES, output=Output), name="chat"
        )

    try:
        initial = probe()
        await clock.advance(timedelta(0))
        with pytest.raises(LLMAuthError):
            initial.result()
        ledger.hard_limit = True
        refused = probe()
        await clock.advance(timedelta(0))
        with pytest.raises(BudgetExceeded):
            refused.result()
        assert len(ledger.requests) == len(provider.requests) == 1
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_circuit_probes_once_then_doubles_cooldown(settings) -> None:
    changed = settings.model_copy(
        update={
            "circuit": settings.circuit.model_copy(
                update={"failure_threshold": 2, "cooldown_seconds": 5, "cooldown_max_seconds": 10}
            )
        }
    )
    clock, provider, ledger, service = rig(
        changed,
        GatewayError(),
        GatewayError(),
        FakeStep(GatewayError(), delay_seconds=1),
        Response("bad JSON", "stop"),
        OK,
    )
    await clock.advance(timedelta(0))

    def probe(name):
        return clock.spawn(service.probe(route="chat", messages=MESSAGES, output=Output), name=name)

    async def check_failure(name, error, wait=0):
        task = probe(name)
        await clock.advance(timedelta(seconds=wait))
        with pytest.raises(error):
            task.result()

    try:
        await check_failure("gateway-1", LLMUnavailable)
        await check_failure("gateway-2", LLMUnavailable)
        await check_failure("open", CircuitOpen)
        await clock.advance(timedelta(seconds=5))
        first_probe = probe("single probe")
        await check_failure("concurrent", CircuitOpen)
        await clock.advance(timedelta(seconds=1))
        with pytest.raises(LLMUnavailable):
            first_probe.result()
        await clock.advance(timedelta(seconds=9))
        await check_failure("still open", CircuitOpen)
        await clock.advance(timedelta(seconds=1))
        await check_failure("bad JSON proves gateway reachable", LLMUnavailable)
        success = probe("recovered")
        await clock.advance(timedelta(0))
        assert success.result().output.reply == "你好呀"
        assert len(provider.requests) == 5
        assert [event.event_type for event in ledger.events] == [
            EventType.LLM_CIRCUIT_OPENED,
            EventType.LLM_CIRCUIT_OPENED,
            EventType.LLM_CIRCUIT_CLOSED,
        ]
        assert [event.payload["consecutive_failures"] for event in ledger.events] == [2, 3, 3]
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_half_open_rejects_while_probe_holds_only_slot(settings) -> None:
    changed = settings.model_copy(
        update={
            "provider": settings.provider.model_copy(update={"max_concurrency": 1}),
            "circuit": settings.circuit.model_copy(
                update={"failure_threshold": 1, "cooldown_seconds": 1}
            ),
        }
    )
    clock, provider, _, service = rig(changed, GatewayError(), FakeStep(OK, delay_seconds=5))
    await clock.advance(timedelta(0))

    def probe(name):
        return clock.spawn(service.probe(route="chat", messages=MESSAGES, output=Output), name=name)

    try:
        trigger = probe("open circuit")
        await clock.advance(timedelta(seconds=1))
        with pytest.raises(LLMUnavailable):
            trigger.result()
        trial = probe("trial")
        await clock.advance(timedelta(0))
        other = probe("must refuse now")
        await clock.advance(timedelta(0))
        with pytest.raises(CircuitOpen):
            other.result()
        assert not trial.done()
        await clock.advance(timedelta(seconds=5))
        assert trial.result().output.reply == "你好呀"
        assert len(provider.requests) == 2
    finally:
        await clock.close()
