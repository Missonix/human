from pathlib import Path

import pytest

from human.config import load_config
from human.core.errors import ConfigError
from human.store import provision


@pytest.mark.asyncio
@pytest.mark.parametrize("prefixed_field", ["name", "user"])
@pytest.mark.parametrize("for_test", [False, True])
async def test_create_rejects_mixed_test_and_business_names(
    monkeypatch: pytest.MonkeyPatch, prefixed_field: str, for_test: bool
) -> None:
    def reject_connection(*args: object, **kwargs: object) -> None:
        pytest.fail("前缀校验必须先于数据库连接")

    monkeypatch.setattr(provision, "connect_admin", reject_connection)
    config = load_config(Path("config/sandbox.toml"), read_dotenv=False)
    database = config.database.model_copy(update={prefixed_field: "human_test_mixed"})
    config = config.model_copy(update={"database": database})

    with pytest.raises(ConfigError, match="human_test_"):
        await provision.create_database(config, for_test=for_test)
