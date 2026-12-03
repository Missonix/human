"""Apply the promise fingerprint's word rules to incoming topics."""

from human.memory.promises_logic import _normalized_terms


def has_promise_topic(value: str) -> bool:
    return bool(_normalized_terms((value,)))


def validate_promise_topic(value: str) -> str:
    if not has_promise_topic(value):
        raise ValueError("约定主题必须含可区分的事件词项。")
    return value
