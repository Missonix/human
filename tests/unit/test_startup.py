from pathlib import Path
from shutil import copyfile

import pytest

from human.config import load_config
from human.core.errors import ClockMismatch, EnvironmentMismatch, QQCredentialMismatch
from human.startup import validate_identity, validate_qq_credentials


def test_identity_checks_environment_before_clock() -> None:
    config = load_config(Path("config/rehearsal.toml"), read_dotenv=False)
    with pytest.raises(EnvironmentMismatch):
        validate_identity(config, "production", "real")
    with pytest.raises(EnvironmentMismatch):
        validate_identity(config, "sandbox", "sim")
    with pytest.raises(ClockMismatch):
        validate_identity(config, "rehearsal", "sim")


def test_qq_marker_must_match_enabled_environment(tmp_path: Path) -> None:
    original = Path("config/qq_acceptance.toml").read_text()
    copyfile("config/llm.toml", tmp_path / "llm.toml")
    copyfile("config/runtime.toml", tmp_path / "runtime.toml")
    config_path = tmp_path / "config.toml"
    config_path.write_text(original.replace("../var/qq/qq_acceptance", "qq"))
    config = load_config(config_path, read_dotenv=False)
    marker = tmp_path / "qq" / "human-environment"
    marker.parent.mkdir()
    with pytest.raises(QQCredentialMismatch):
        validate_qq_credentials(config)
    marker.write_text("production\n")
    with pytest.raises(QQCredentialMismatch):
        validate_qq_credentials(config)
    marker.write_text(" qq_acceptance\n")
    validate_qq_credentials(config)
