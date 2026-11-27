from datetime import datetime, timedelta

import pytest
from typer.testing import CliRunner

from human.cli import main as cli
from human.core.clock import TZ
from human.core.errors import ConfigError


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
