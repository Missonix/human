from datetime import datetime, timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from human.channels.cli_sim import Activity
from human.cli import main as cli
from human.config import Config, load_config
from human.core.clock import TZ, SimClock
from human.core.errors import ConfigError
from human.runtime import life


@pytest.mark.parametrize(
    ("environment", "command"),
    [
        ("production", "chat"),
        ("qq_acceptance", "chat"),
        ("production", "run"),
        ("qq_acceptance", "run"),
        ("sandbox", "run"),
    ],
)
def test_simulated_channel_cli_refuses_disallowed_environments_before_opening(
    monkeypatch: pytest.MonkeyPatch,
    environment: str,
    command: str,
) -> None:
    async def unexpected_runtime(*args: object, **kwargs: object) -> None:
        pytest.fail("不允许的环境不能打开运行时或写数据库")

    def unexpected_terminal() -> None:
        pytest.fail("不允许的环境不能打开聊天终端")

    monkeypatch.setattr(cli, "load_config", partial(load_config, read_dotenv=False))
    monkeypatch.setattr(cli, "start_runtime", unexpected_runtime)
    monkeypatch.setattr(cli, "TerminalInput", unexpected_terminal)
    args = ["--config", f"config/{environment}.toml", command]
    if command == "chat":
        args += ["--as", "小周", "--fake"]

    result = CliRunner().invoke(cli.app, args)

    assert result.exit_code == 1, result.output
    if command == "chat":
        assert "config/sandbox.toml" in result.output
    assert "config/rehearsal.toml" in result.output


@pytest.mark.asyncio
@pytest.mark.parametrize("environment", ["production", "qq_acceptance"])
async def test_runtime_refuses_simulation_before_reading_database(
    monkeypatch: pytest.MonkeyPatch, environment: str
) -> None:
    config = load_config(Path(f"config/{environment}.toml"), read_dotenv=False)

    async def unexpected_database_read(config: Config) -> None:
        pytest.fail("不允许的环境不能打开数据库")

    monkeypatch.setattr(life, "read_character", unexpected_database_read)
    with pytest.raises(ConfigError, match=r"config/sandbox\.toml.*config/rehearsal\.toml"):
        await life.start_runtime(config)


def test_blind_demands_explicit_spend_before_opening_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_load(*args: object, **kwargs: object) -> None:
        pytest.fail("缺少 --allow-spend 时不能加载配置或尝试打开模型")

    monkeypatch.setattr(cli, "load_config", unexpected_load)
    result = CliRunner().invoke(
        cli.app,
        ["blind", "--models", "a,b,c,d", "--out", "var/blind/test"],
    )
    assert result.exit_code == 1
    assert "--allow-spend" in result.output


def test_fast_forward_parser_uses_beijing_time() -> None:
    now = datetime(2026, 11, 30, 10, tzinfo=TZ)
    assert cli._time_target(now, "+30m") == now + timedelta(minutes=30)
    assert cli._time_target(now, "+3h") == now + timedelta(hours=3)
    assert cli._time_target(now, "+2d") == now + timedelta(days=2)
    assert cli._time_target(now, "2026-11-30 20:00") == now.replace(hour=20)
    with pytest.raises(ConfigError, match="不能早于"):
        cli._time_target(now, "2026-11-30 09:00")


@pytest.mark.asyncio
async def test_terminal_speed_counts_advance_and_printing_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config(Path("config/sandbox.toml"), read_dotenv=False)
    start = datetime(2026, 11, 30, 10, tzinfo=TZ)
    clock = SimClock(start)
    advance = clock.advance
    wall = 0.0
    lines = iter(("在吗", "你好", "再见", "晚安", None))
    output = iter([[Activity("小周", 1, "message", start, "嗯")]] * 4)

    class TimedInput:
        async def next_line(self, timeout: float) -> str | None:
            nonlocal wall
            line = next(lines)
            if line is not None:
                wall += 0.205
            return line

        def close(self) -> None:
            pass

    async def timed_advance(delta: timedelta) -> None:
        nonlocal wall
        await advance(delta)
        wall += 0.030

    def timed_output(activity: Activity) -> None:
        nonlocal wall
        wall += 0.030

    async def stop_fake_runtime(*, progress_at: datetime | None = None) -> None:
        await clock.close()

    async def start_fake_runtime(config, *, channel_factory, provider_factory):
        channel = channel_factory(clock)
        monkeypatch.setattr(channel, "drain_activity", lambda: next(output, []))
        return SimpleNamespace(
            clock=clock,
            handle=SimpleNamespace(done=lambda: False),
            store=SimpleNamespace(config=config),
            submit=lambda item: None,
            stop=stop_fake_runtime,
        )

    monkeypatch.setattr(cli, "TerminalInput", TimedInput)
    monkeypatch.setattr(cli, "start_runtime", start_fake_runtime)
    monkeypatch.setattr(cli, "_show_chat_activity", timed_output)
    monkeypatch.setattr(cli, "monotonic", lambda: wall)
    monkeypatch.setattr(clock, "advance", timed_advance)

    await cli._chat(config, "小周", fake=True, speed=60)

    assert wall == pytest.approx(1.0, abs=0.1)
    assert 55 <= (clock.now() - start).total_seconds() <= 65
