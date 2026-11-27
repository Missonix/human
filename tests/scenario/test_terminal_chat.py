import asyncio
import signal
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timedelta

import pytest

from human.channels.base import Conversation
from human.channels.cli_sim import CliSim
from human.cli import main as cli
from human.config import Config, DurationRange
from human.core.clock import TZ, SimClock
from human.runtime.life import switch_mode
from human.store.db import connect

_MONDAY_START = datetime(2026, 11, 30, 10, tzinfo=TZ)
_CHAT_ARGS = ("chat", "--as", "小周", "--fake")
_CLI_BOOTSTRAP = """
from functools import partial

from human.cli import main as cli
from human.config import load_config
from human.llm.provider import FakeProvider, Response

cli.load_config = partial(load_config, read_dotenv=False, for_test=True)
"""

_SCRIPTED_CLI = (
    _CLI_BOOTSTRAP
    + """
def scripted_provider(clock, rng, *, date_rules):
    return FakeProvider(clock, [
        Response('{"reply":"now","inner_thought":"打个招呼",'
                 '"messages":[{"key":"m1","text":"你好呀"}],"new_details":[]}', "stop"),
        Response('{"reply":"now","inner_thought":"就照实说",'
                 '"messages":[{"key":"m1","text":"我刚吃完早饭"}],"new_details":[]}', "stop"),
    ])

cli.TerminalFakeProvider = scripted_provider
cli.app()
"""
)

_STOP_HOOK = (
    _CLI_BOOTSTRAP
    + """
import os
import signal
import sys
from pathlib import Path

marker = Path(sys.argv.pop(1))

def stop_at_marker(value):
    temporary = marker.with_suffix(".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(marker)
    os.kill(os.getpid(), signal.SIGSTOP)
"""
)

_CRASHING_CLI = (
    _STOP_HOOK
    + """
from human.channels.cli_sim import CliSim, SendStep

async def stop_before_receipt(receipt):
    stop_at_marker(receipt.channel_receipt)

def scripted_provider(clock, rng, *, date_rules):
    return FakeProvider(clock, [Response(
        '{"reply":"now","inner_thought":"就照实说",'
        '"messages":[{"key":"m1","text":"我今天去了图书馆"}],'
        '"new_details":[{"message_key":"m1","text":"她今天去了图书馆"}]}', "stop"
    )])

cli.TerminalFakeProvider = scripted_provider
cli.CliSim = partial(CliSim, send_steps=(SendStep(after_delivery=stop_before_receipt),))
cli.app()
"""
)

_JUMP_CLI = (
    _STOP_HOOK
    + """
from human.channels.cli_sim.terminal import TerminalInput

class StopAfterJump(TerminalInput):
    _jump_submitted = False

    async def next_line(self, timeout):
        if self._jump_submitted:
            stop_at_marker("time jump finished")
        line = await super().next_line(timeout)
        self._jump_submitted = line == "/time +2d"
        return line

cli.TerminalInput = StopAfterJump
cli.TerminalFakeProvider = lambda clock, rng, *, date_rules: FakeProvider(clock, [])
cli.app()
"""
)

_CHECK_RESTARTED_TIME_CLI = (
    _CLI_BOOTSTRAP
    + """
import sys
from pathlib import Path

from human.channels.cli_sim import CliSim

marker = Path(sys.argv.pop(1))

def observe_clock(config, clock, **kwargs):
    marker.write_text(clock.now().isoformat(), encoding="utf-8")
    return CliSim(config, clock, **kwargs)

cli.CliSim = observe_clock
cli.TerminalFakeProvider = lambda clock, rng, *, date_rules: FakeProvider(clock, [])
cli.app()
"""
)

_RECOVERY_CLI = (
    _CLI_BOOTSTRAP
    + """
cli.TerminalFakeProvider = lambda clock, rng, *, date_rules: FakeProvider(clock, [])
cli.app()
"""
)

_FAKE_CLI = _CLI_BOOTSTRAP + "\ncli.app()\n"


async def _start_cli(config, *args, launcher, launcher_args=()):
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        launcher,
        *launcher_args,
        "--config",
        str(config),
        *args,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )


async def _invoke_cli(config, *args, inputs=b"", launcher=_SCRIPTED_CLI, launcher_args=()):
    process = await _start_cli(config, *args, launcher=launcher, launcher_args=launcher_args)
    try:
        async with asyncio.timeout(20):
            stdout, stderr = await process.communicate(inputs)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    output = stdout.decode() + stderr.decode()
    assert process.returncode == 0, output
    return output


async def _monday_sandbox(database_factory):
    sandbox = await database_factory()
    assert sandbox.config.clock.start is not None
    sandbox.path.write_text(
        sandbox.path.read_text(encoding="utf-8").replace(
            sandbox.config.clock.start.isoformat(), _MONDAY_START.isoformat()
        ),
        encoding="utf-8",
    )
    await _invoke_cli(sandbox.path, "mode", "normal")
    return sandbox


@pytest.mark.asyncio
async def test_chat_reads_from_a_pipe_and_shuts_down_at_eof(database_factory):
    sandbox = await _monday_sandbox(database_factory)

    output = await _invoke_cli(
        sandbox.path,
        *_CHAT_ARGS,
        inputs="你好\n/time +10m\n在干嘛\n/time +10m\n".encode(),
    )

    assert output.count("姜海怡：已读") == 2, output
    assert "姜海怡：你好呀" in output
    assert "姜海怡：我刚吃完早饭" in output
    print(output, end="")


@pytest.mark.asyncio
async def test_chat_pipe_delivers_a_thursday_follow_up(database_factory):
    sandbox = await _monday_sandbox(database_factory)
    output = await _invoke_cli(
        sandbox.path,
        *_CHAT_ARGS,
        launcher=_FAKE_CLI,
        inputs="周四我有个面试\n/time 2026-12-03 21:00\n".encode(),
    )

    assert "姜海怡：周四我问你" in output
    assert output.count("姜海怡：面试咋样") == 1
    assert (await _simulated_deliveries(sandbox.config))[-1].content == "面试咋样"
    print(output, end="")


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_line", [None, "/quit"], ids=["eof", "quit"])
async def test_chat_shutdown_saves_last_elapsed_time_without_starting_more_work(
    sandbox_database: Config, monkeypatch: pytest.MonkeyPatch, exit_line: str | None
) -> None:
    config = sandbox_database.model_copy(
        update={
            "clock": sandbox_database.clock.model_copy(update={"start": _MONDAY_START}),
            "runtime": sandbox_database.runtime.model_copy(
                update={
                    "free_glance_seconds": DurationRange(minimum=50, maximum=50),
                    "read_quiet_seconds": 50,
                }
            ),
        }
    )
    await switch_mode(config, "normal")
    wall = 0.0
    input_events = iter(((0.0, "在吗"), (0.25, ""), (0.25, ""), (0.25, ""), (0.24, exit_line)))

    class TimedInput:
        async def next_line(self, timeout: float) -> str | None:
            nonlocal wall
            elapsed, line = next(input_events)
            wall += elapsed
            if line == "":
                raise TimeoutError
            return line

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli, "TerminalInput", TimedInput)
    monkeypatch.setattr(cli, "monotonic", lambda: wall)

    await cli._chat(config, "小周", fake=True, speed=60)

    assert wall == pytest.approx(0.99)
    async with connect(config) as conn:
        progress = await (
            await conn.execute("SELECT life_progress_at FROM public.character_state")
        ).fetchone()
        assert progress is not None
        assert 55 <= (progress[0] - _MONDAY_START).total_seconds() <= 65
        assert await (
            await conn.execute(
                "SELECT status, due_world_time FROM public.mailbox WHERE kind = 'read'"
            )
        ).fetchall() == [("pending", _MONDAY_START + timedelta(seconds=50))]
        assert await (await conn.execute("SELECT count(*) FROM public.llm_calls")).fetchone() == (
            0,
        )


async def _simulated_deliveries(config):
    assert config.clock.start is not None
    async with connect(config) as conn:
        row = await (
            await conn.execute(
                "SELECT character_id, channel, self_account, channel_conversation_key"
                " FROM public.conversations"
            )
        ).fetchone()
    assert row is not None
    clock = SimClock(config.clock.start)
    await clock.advance(timedelta())
    try:
        phone = CliSim(config, clock)
        observer = clock.spawn(phone.history(Conversation(*row)), name="inspect-simulated-phone")
        await clock.advance(timedelta())
        return [activity for activity in observer.result() if activity.kind == "message"]
    finally:
        await clock.close()


@asynccontextmanager
async def _chat_at_crash_hook(config, marker, launcher, inputs):
    process = await _start_cli(
        config,
        *_CHAT_ARGS,
        launcher=launcher,
        launcher_args=(str(marker),),
    )
    assert process.stdin is not None
    try:
        process.stdin.write(inputs.encode())
        await process.stdin.drain()
        async with asyncio.timeout(20):
            while not marker.exists():
                if process.returncode is not None:
                    stdout, stderr = await process.communicate()
                    pytest.fail((stdout + stderr).decode())
                await asyncio.sleep(0.02)
        yield
    finally:
        if process.returncode is None:
            process.kill()
        await process.communicate()
    assert process.returncode == -signal.SIGKILL


@pytest.mark.asyncio
async def test_sigkill_after_phone_delivery_reconciles_without_resending(
    database_factory, tmp_path
):
    sandbox = await _monday_sandbox(database_factory)
    marker = tmp_path / "phone-delivered"
    async with _chat_at_crash_hook(
        sandbox.path, marker, _CRASHING_CLI, "最近在忙什么\n/time +10m\n"
    ):
        receipt = marker.read_text(encoding="utf-8")
        async with connect(sandbox.config) as conn:
            assert await (
                await conn.execute("SELECT status, channel_receipt FROM public.outbox")
            ).fetchall() == [("sending", None)]
        before = await _simulated_deliveries(sandbox.config)
        assert [(str(row.sim_seq), row.content) for row in before] == [
            (receipt, "我今天去了图书馆")
        ]

    await _invoke_cli(sandbox.path, *_CHAT_ARGS, launcher=_RECOVERY_CLI)

    assert await _simulated_deliveries(sandbox.config) == before
    async with connect(sandbox.config) as conn:
        assert await (
            await conn.execute("SELECT status, channel_receipt FROM public.outbox")
        ).fetchall() == [("sent", receipt)]
        assert await (
            await conn.execute("SELECT content FROM public.messages WHERE direction = 'outbound'")
        ).fetchall() == [("我今天去了图书馆",)]
        assert await (await conn.execute("SELECT text FROM public.self_facts")).fetchall() == [
            ("她今天去了图书馆",)
        ]
        assert await (await conn.execute("SELECT status FROM public.llm_calls")).fetchall() == [
            ("ok",)
        ]


@pytest.mark.asyncio
async def test_sigkill_after_time_jump_restarts_at_or_after_target(database_factory, tmp_path):
    sandbox = await _monday_sandbox(database_factory)
    marker = tmp_path / "time-jump-finished"
    async with _chat_at_crash_hook(sandbox.path, marker, _JUMP_CLI, "/time +2d\n"):
        assert marker.read_text(encoding="utf-8") == "time jump finished"

    restarted = tmp_path / "restarted-clock"
    await _invoke_cli(
        sandbox.path,
        *_CHAT_ARGS,
        launcher=_CHECK_RESTARTED_TIME_CLI,
        launcher_args=(str(restarted),),
    )

    assert datetime.fromisoformat(restarted.read_text()) >= _MONDAY_START + timedelta(days=2)
    async with connect(sandbox.config) as conn:
        assert await (await conn.execute("SELECT count(*) FROM public.messages")).fetchone() == (0,)
        assert await (await conn.execute("SELECT count(*) FROM public.llm_calls")).fetchone() == (
            0,
        )
