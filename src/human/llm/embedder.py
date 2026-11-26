"""Embedding interface and a deterministic, normalized implementation for tests."""

from collections.abc import Sequence
from hashlib import shake_256
from math import hypot
from struct import iter_unpack
from typing import Protocol


class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...

    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class FakeEmbedder:
    def __init__(self, dimension: int = 1024) -> None:
        if dimension <= 0:
            raise ValueError("向量维度必须为正整数。")
        self.dimension = dimension

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        result: list[list[float]] = []
        for text in texts:
            digest = shake_256(text.encode("utf-8")).digest(self.dimension * 4)
            vector = [float(value) + 0.5 for (value,) in iter_unpack(">i", digest)]
            norm = hypot(*vector)
            result.append([value / norm for value in vector])
        return result
