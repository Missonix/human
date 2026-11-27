import asyncio
import json
from collections.abc import Sequence
from decimal import Decimal
from functools import partial
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from human.cli import main as cli
from human.config import load_config
from human.core.environment import Environment
from human.core.ids import new_id, new_span_id, new_trace_id
from human.llm import service
from human.llm.provider import OpenDesignProvider
from human.store.db import connect
from human.store.llm_ledger import CallMeasurement, LLMLedger


def test_sandbox_ping_refuses_before_creating_a_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_ping(*args: object) -> None:
        pytest.fail("沙盒不得启动真模型调用。")

    monkeypatch.setattr(cli, "load_config", partial(load_config, read_dotenv=False))
    monkeypatch.setattr(cli.diagnostics, "ping", unexpected_ping)
    config = Path(__file__).resolve().parents[2] / "config/sandbox.toml"
    result = CliRunner().invoke(
        cli.app, ["--config", str(config), "llm", "ping", "--route", "chat"]
    )

    assert result.exit_code == 1, result.output
    assert "需要真实时钟" in result.output
    assert "config/rehearsal.toml" in result.output


@pytest.mark.asyncio
@pytest.mark.parametrize("has_token_counts", [True, False], ids=["tokens", "amount_only"])
async def test_ping_prints_safe_usage_and_purge_preserves_accounting(
    database_factory, monkeypatch: pytest.MonkeyPatch, has_token_counts: bool
) -> None:
    rehearsal = await database_factory(Environment.REHEARSAL)
    dummy_key = "fake-ping-credential-not-for-output"
    monkeypatch.setenv("OPENDESIGN_API_KEY", dummy_key)
    monkeypatch.setattr(cli, "load_config", partial(load_config, read_dotenv=False, for_test=True))
    model = "glm-5.2"
    calls: list[dict[str, object]] = []
    measurement_traces: list[str] = []
    read_measurements = LLMLedger.read_measurements

    async def measure(ledger: LLMLedger, traces: Sequence[str]) -> dict[str, CallMeasurement]:
        before = ledger.pool_stats().get("requests_num", 0)
        samples = await read_measurements(ledger, traces)
        assert ledger.pool_stats()["requests_num"] == before + 1
        measurement_traces.extend(traces)
        return samples

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {dummy_key}"
        calls.append(json.loads(request.content))
        usage: dict[str, object] = {"cost_cny": "0.025"}
        if has_token_counts:
            usage.update(
                prompt_tokens=12,
                prompt_tokens_details={"cached_tokens": 4},
                completion_tokens=8,
                completion_tokens_details={"reasoning_tokens": 2},
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {"reply": f"你好 {dummy_key}"}, ensure_ascii=False
                            )
                        },
                    }
                ],
                "usage": usage,
            },
        )

    def open_with_mock(
        api_key: SecretStr, *, base_url: str, request_timeout_seconds: float
    ) -> OpenDesignProvider:
        return OpenDesignProvider(
            api_key,
            base_url=base_url,
            request_timeout_seconds=request_timeout_seconds,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
        )

    monkeypatch.setattr(service, "OpenDesignProvider", open_with_mock)
    monkeypatch.setattr(LLMLedger, "read_measurements", measure)
    runner = CliRunner()
    args = ["--config", str(rehearsal.path), "llm"]
    result = await asyncio.to_thread(
        runner.invoke, cli.app, [*args, "ping", "--route", "chat", "--model", model]
    )
    password = rehearsal.config.require_database_password().get_secret_value()
    if dummy_key in result.output or password in result.output:
        pytest.fail("ping 输出了测试凭证。", pytrace=False)
    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert len(measurement_traces) == 1
    assert calls[0]["model"] == model
    assert f"模型 {model}，耗时" in result.output
    if has_token_counts:
        assert "token 输入 12，缓存命中 4，输出 8，思考 2" in result.output
        assert "finish_reason stop，估算 ¥0.000296" in result.output
    else:
        assert "token 用量缺失" in result.output
        assert "finish_reason stop，实收 ¥0.025000" in result.output
    assert "回复 你好 [redacted]" in result.output

    stale_call = new_id()
    async with connect(rehearsal.config) as conn:
        rows = await (
            await conn.execute(
                """
                SELECT model, status, cost_source, cost, response #>> '{choices,0,message,content}'
                FROM public.llm_calls JOIN public.llm_call_payloads USING (call_id)
                """
            )
        ).fetchall()
        assert rows == [(model, "ok", "platform", Decimal("0.025"), '{"reply": "你好 [redacted]"}')]
        await conn.execute(
            "UPDATE public.llm_call_payloads SET retain_until = now() - interval '1 second'"
        )
        await conn.execute(
            """
            INSERT INTO public.llm_calls (
                call_id, character_id, trace_id, span_id, route, provider, model, status,
                reserved_cost, started_at, world_time, runner_id
            )
            SELECT %s, character_id, %s, %s, route, provider, model, 'in_flight',
                   reserved_cost, now() - interval '1 day', world_time, %s
            FROM public.llm_calls WHERE status = 'ok'
            """,
            (stale_call, new_trace_id(), new_span_id(), new_id()),
        )
        await conn.execute(
            """
            INSERT INTO public.llm_call_payloads (call_id, character_id, request, retain_until)
            SELECT %s, character_id, request, now() + interval '1 day'
            FROM public.llm_call_payloads
            """,
            (stale_call,),
        )

    purged = await asyncio.to_thread(runner.invoke, cli.app, [*args, "purge"])
    assert purged.exit_code == 0, purged.output
    assert "已删除 1 条" in purged.output
    assert len(calls) == 1
    async with connect(rehearsal.config) as conn:
        assert await (
            await conn.execute(
                """
                SELECT status, p.call_id IS NULL
                FROM public.llm_calls AS c LEFT JOIN public.llm_call_payloads AS p USING (call_id)
                ORDER BY status
                """
            )
        ).fetchall() == [("in_flight", False), ("ok", True)]
