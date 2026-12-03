from pathlib import Path

import pytest
from pydantic import ValidationError

from human.config import EmbedderConfig, MemoryEvolutionConfig, RuntimeConfig, load_config
from human.core.errors import ConfigError
from human.llm.embedder import BGE_M3_FINGERPRINT

pytestmark = pytest.mark.unit


def test_memory_config_loads_shared_profiles_with_offline_default():
    root = Path(__file__).parents[2]
    config = load_config(root / "config" / "sandbox.toml", read_dotenv=False)
    assert config.llm.embedder == EmbedderConfig()
    assert config.llm.embedder.fingerprint == BGE_M3_FINGERPRINT
    assert config.llm.embedder.local_files_only
    assert config.runtime.memory_evolution == RuntimeConfig().memory_evolution
    assert config.runtime.memory_evolution.term_private_adopt_exposures == 3
    assert config.runtime.memory_evolution.term_cooldown_hours == 24
    assert config.runtime.memory_evolution.person_weekly_promote_cap == 10


def test_memory_config_rejects_inconsistent_model_metadata_and_invalid_thresholds():
    with pytest.raises(ConfigError, match="锁定"):
        EmbedderConfig(revision="main")
    with pytest.raises(ConfigError, match="锁定"):
        EmbedderConfig(normalized=False)
    with pytest.raises(ValidationError, match="term_session_gap_minutes"):
        MemoryEvolutionConfig(term_session_gap_minutes=0)
