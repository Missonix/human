import re
from time import time_ns
from uuid import RFC_4122

import pytest

from human.core import ids
from human.core.rng import Rng


def test_named_rng_streams_repeat_and_are_independent() -> None:
    rng = Rng(20261126)
    replay = Rng(20261126)
    life = rng.stream("life")
    assert [life.random() for _ in range(4)] == [replay.stream("life").random() for _ in range(4)]

    for _ in range(4):
        life.random()

    assert [rng.stream("chat").random() for _ in range(4)] == [
        replay.stream("chat").random() for _ in range(4)
    ]


def test_generated_rng_seed_can_replay() -> None:
    rng = Rng()
    replay = Rng(rng.seed)
    assert replay.stream("life").random() == rng.stream("life").random()


def test_uuid7_is_monotonic_within_one_millisecond_and_after_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system_time = time_ns()
    monkeypatch.setattr(ids, "time_ns", lambda: system_time)
    generated = [ids.new_id() for _ in range(64)]
    system_time -= 2_000_000
    generated.append(ids.new_id())

    assert all(value.version == 7 and value.variant == RFC_4122 for value in generated)
    assert all(previous < following for previous, following in zip(generated, generated[1:]))


def test_trace_and_span_ids_have_opentelemetry_format(monkeypatch: pytest.MonkeyPatch) -> None:
    for create_id, digits in [(ids.new_trace_id, 32), (ids.new_span_id, 16)]:
        identifier = create_id()
        assert re.fullmatch(rf"[0-9a-f]{{{digits}}}", identifier)
        assert int(identifier, 16) != 0

        candidates = iter(["0" * digits, "1" * digits])
        with monkeypatch.context() as patch:
            patch.setattr(ids, "token_hex", lambda _byte_count: next(candidates))
            assert create_id() == "1" * digits
