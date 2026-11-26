from secrets import randbits, token_hex
from threading import Lock
from time import time_ns  # noqa: TID251 - UUIDv7 的时间戳需要系统 Unix 毫秒。
from uuid import UUID

_lock = Lock()
_last_ms = -1
_payload = 0
_max_payload = (1 << 74) - 1


def new_id() -> UUID:
    """用 Unix 毫秒和进程内单调递增的字段生成 UUIDv7。"""
    global _last_ms, _payload

    with _lock:
        now_ms = time_ns() // 1_000_000
        if now_ms > _last_ms:
            _last_ms = now_ms
            _payload = randbits(74)
        elif _payload == _max_payload:
            _last_ms += 1
            _payload = randbits(74)
        else:
            _payload += 1

        rand_a, rand_b = divmod(_payload, 1 << 62)
        return UUID(int=(_last_ms << 80) | (7 << 76) | (rand_a << 64) | (0b10 << 62) | rand_b)


def _nonzero_hex(byte_count: int) -> str:
    while True:
        value = token_hex(byte_count)
        if int(value, 16):
            return value


def new_trace_id() -> str:
    return _nonzero_hex(16)


def new_span_id() -> str:
    return _nonzero_hex(8)
