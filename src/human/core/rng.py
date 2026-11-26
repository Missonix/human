from hashlib import sha256
from random import Random
from secrets import randbits


class Rng:
    def __init__(self, seed: int | None = None) -> None:
        self._seed = randbits(128) if seed is None else seed
        self._streams: dict[str, Random] = {}

    @property
    def seed(self) -> int:
        return self._seed

    def stream(self, name: str) -> Random:
        if name not in self._streams:
            digest = sha256(f"{self._seed:x}:{name}".encode("utf-8")).digest()
            self._streams[name] = Random(int.from_bytes(digest, "big"))
        return self._streams[name]
