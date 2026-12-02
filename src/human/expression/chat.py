"""Split chat drafts and compute their earliest send times."""

from dataclasses import dataclass
from datetime import datetime, timedelta

from human.mind.chat import MAX_MESSAGE_LENGTH, ChatOutput

_PUNCTUATION = frozenset("。？！，、；：…—.,!?;:\n")


@dataclass(frozen=True, slots=True)
class MessagePart:
    source_message_key: str
    text: str
    start: int


def split_messages(output: ChatOutput) -> list[MessagePart]:
    parts = []
    for message in output.messages:
        start = 0
        text = message.text
        while len(text) - start > MAX_MESSAGE_LENGTH:
            window = text[start : start + MAX_MESSAGE_LENGTH]
            length = max(
                (index for index, char in enumerate(window, 1) if char in _PUNCTUATION),
                default=MAX_MESSAGE_LENGTH,
            )
            parts.append(MessagePart(message.key, window[:length], start))
            start += length
        if start < len(text):
            parts.append(MessagePart(message.key, text[start:], start))
    return parts


def typing_time(text: str, *, jitter_seconds: float) -> timedelta:
    return timedelta(seconds=1.0 + len(text) * 0.25 + jitter_seconds)


def first_send_time(
    read_at: datetime, thought_at: datetime, thinking_delay: timedelta, typing_delay: timedelta
) -> datetime:
    return max(read_at + thinking_delay, thought_at) + typing_delay


def next_send_time(sent_at: datetime, typing_delay: timedelta) -> datetime:
    return sent_at + typing_delay
