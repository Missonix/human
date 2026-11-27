"""The channel operations used by the private-chat runtime."""

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol
from uuid import UUID

from human.core.errors import HumanError


@dataclass(frozen=True, slots=True)
class Conversation:
    character_id: UUID
    channel: str
    self_account: str
    channel_conversation_key: str


@dataclass(frozen=True, slots=True)
class Receipt:
    channel_receipt: str
    delivered_world_time: datetime


class SendUncertain(HumanError):
    default_message = "渠道未确认消息是否送达。"


class SendFailed(HumanError):
    default_message = "渠道确认消息未送达。"


class Channel(Protocol):
    @property
    def echo_client_ref(self) -> bool: ...

    async def send(self, conversation: Conversation, text: str, client_ref: UUID) -> Receipt: ...

    async def mark_read(self, conversation: Conversation, up_to_seq: int) -> None: ...

    async def find_sent(
        self, conversation: Conversation, text: str, after: datetime, client_ref: UUID
    ) -> tuple[Receipt, ...]: ...
