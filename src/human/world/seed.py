"""Stable entropy for independently replayable world effects."""

from hashlib import blake2b
from secrets import randbelow

MAX_WORLD_SEED = 2**63 - 1


def configured_world_seed(seed: int | None) -> int:
    """Map a configured seed into positive bigint, or generate it once."""
    if seed is None:
        return randbelow(MAX_WORLD_SEED) + 1
    return (seed - 1) % MAX_WORLD_SEED + 1


def effect_number(world_seed: int, rules_version: str, effect_key: str) -> int:
    digest = blake2b(f"{world_seed}:{rules_version}:{effect_key}".encode()).digest()
    return int.from_bytes(digest, "big")
