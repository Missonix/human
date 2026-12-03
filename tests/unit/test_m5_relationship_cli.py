from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import pytest
from typer.testing import CliRunner

from human.cli import main as cli
from human.config import load_config
from human.core.clock import TZ
from human.social import RelationshipCard, RelationshipStage

_CHARACTER = UUID(int=1)
_PEER = UUID(int=2)
_NOW = datetime(2026, 12, 3, 20, tzinfo=TZ)


@pytest.mark.parametrize("action", ["show", "explain", "cancel-unfriend"])
def test_relationship_cli_routes_and_transaction_modes(action, monkeypatch):
    config = load_config(Path("config/sandbox.toml"), read_dotenv=False)
    monkeypatch.setattr(cli, "load_config", lambda _: config)
    conn = Mock()
    conn.execute = AsyncMock(return_value=Mock(fetchall=AsyncMock(return_value=[(_PEER, "琪琪")])))

    @asynccontextmanager
    async def transaction():
        yield

    @asynccontextmanager
    async def check(_):
        yield conn

    conn.transaction = transaction
    monkeypatch.setattr(cli.startup, "check", check)
    monkeypatch.setattr(
        cli.startup, "character_state", AsyncMock(return_value=(_CHARACTER, "normal", _NOW, None))
    )
    monkeypatch.setattr(cli, "read_recovery_times", AsyncMock(return_value=(_NOW, _NOW)))
    read = AsyncMock(
        return_value=RelationshipCard(_PEER, stage=RelationshipStage.CLOSE_FRIEND, affection=68)
    )
    explain = AsyncMock(return_value=("shared_experience +4.00",))
    cancel = AsyncMock(return_value=True)
    monkeypatch.setattr(cli.social, "current_relationship", read)
    monkeypatch.setattr(cli.social, "explain_relationship", explain)
    monkeypatch.setattr(cli.social, "cancel_pending_unfriend", cancel)

    result = CliRunner().invoke(cli.app, ["relationship", action, "qiqi"])

    assert result.exit_code == 0, result.output
    first_sql = conn.execute.await_args_list[0].args[0]
    if action == "cancel-unfriend":
        assert "FOR UPDATE" in first_sql
        assert "已撤回待执行的删好友" in result.output
        assert cancel.await_args.args[1] == _PEER
        read.assert_not_awaited()
    else:
        assert "READ ONLY" in first_sql
        assert "琪琪" in result.output and "close_friend" in result.output
        assert "68.00" in result.output
        assert ("shared_experience" in result.output) == (action == "explain")
        cancel.assert_not_awaited()
