"""Stable entropy for independently replayable world effects."""

from hashlib import blake2b


def effect_number(world_seed: int, rules_version: str, effect_key: str) -> int:
    digest = blake2b(f"{world_seed}:{rules_version}:{effect_key}".encode()).digest()
    return int.from_bytes(digest, "big")
