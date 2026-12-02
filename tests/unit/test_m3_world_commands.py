from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

import human.cli.main as cli
import human.startup as startup
import human.store.provision as provision
from human.config import load_config
from human.core.clock import TZ, RealClock
from human.core.errors import ConfigError
from human.world.seed import MAX_WORLD_SEED, configured_world_seed


def test_db_create_passes_beijing_morning_to_provision(monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_config(Path("config/sandbox.toml"), read_dotenv=False)
    monkeypatch.setattr(cli, "load_config", lambda _: config)
    create = AsyncMock()
    monkeypatch.setattr(cli, "create_database", create)

    result = CliRunner().invoke(cli.app, ["db", "create", "--as-of", "2026-12-13"])

    assert result.exit_code == 0, result.output
    create.assert_awaited_once_with(
        config,
        as_of=datetime(2026, 12, 13, 8, tzinfo=TZ),
        for_test=False,
        confirm_production=False,
    )


def test_as_of_refuses_real_environment_and_before_origin() -> None:
    date = datetime(2026, 12, 13, tzinfo=UTC)
    real = load_config(Path("config/rehearsal.toml"), read_dotenv=False)
    with pytest.raises(ConfigError, match="仅限.*沙盒"):
        provision._world_at_creation(real, date)
    sim = load_config(Path("config/sandbox.toml"), read_dotenv=False)
    with pytest.raises(ConfigError, match="不能早于角色起点"):
        provision._world_at_creation(sim, date.replace(month=11, day=25))


def test_rehearsal_world_creation_captures_real_time_once(monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_config(Path("config/rehearsal.toml"), read_dotenv=False)
    captured = datetime(2026, 12, 2, 22, 30, 11, tzinfo=TZ)
    calls: list[datetime] = []

    def now() -> datetime:
        calls.append(captured)
        return captured

    monkeypatch.setattr(RealClock, "now", lambda _: now())
    world = provision._world_at_creation(config, None)

    assert calls == [captured]
    assert world.state.world_progress_at == captured


def test_timeline_preview_works_without_configuration_or_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("预览不得加载环境配置或连接数据库")

    monkeypatch.setattr(cli, "load_config", unexpected)
    monkeypatch.setattr(startup, "check", unexpected)
    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        ["timeline", "--preview", "--date", "2026-12-12T09:25:00Z", "--seed", "42"],
    )
    assert result.exit_code == 0, result.output
    assert "模式：离线预览" in result.output
    assert "角色：姜海怡（jiang-haiyi）" in result.output
    assert "北京时间截点：2026-12-12 17:25:00+08:00" in result.output
    assert "cet6_attempts = 3" in result.output
    assert "[storyline:cet6:exam_completed]" in result.output
    assert all(
        f"  {key}/" in result.output
        for key in ("cet6", "offer_decision", "thesis_proposal", "winter_home", "xiaoyu_kaoyan")
    )
    assert "英语六级考试" in result.output
    assert "2026-12-12 日程：" in result.output and "2026-12-12 事件：" in result.output
    assert "下一个待执行闹钟：2026-12-12" in result.output

    missing_date = runner.invoke(cli.app, ["timeline", "--preview"])
    assert missing_date.exit_code != 0
    assert "需要提供 --date" in missing_date.output


@pytest.mark.parametrize("seed", [0, -41, 2**63 - 1, 2**100])
def test_world_seed_maps_configured_integer_to_positive_bigint(seed: int) -> None:
    mapped = configured_world_seed(seed)
    assert 1 <= mapped <= MAX_WORLD_SEED
    assert configured_world_seed(seed) == mapped
    if 1 <= seed <= MAX_WORLD_SEED:
        assert mapped == seed
