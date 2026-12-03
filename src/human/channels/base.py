"""The channel operations used by the chat runtime."""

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
    conversation_id: UUID | None = None


@dataclass(frozen=True, slots=True)
class Receipt:
    channel_receipt: str
    delivered_world_time: datetime
    trusted_channel_seq: int | None = None


class SendUncertain(HumanError):
    default_message = "渠道未确认消息是否送达。"


class SendFailed(HumanError):
    default_message = "渠道确认消息未送达。"


class AudienceChangedRejected(SendFailed):
    default_message = "会话受众已变更，渠道拒绝送达。"


class RomanticExclusivityRejected(SendFailed):
    default_message = "感情专一位置已变化，渠道拒绝送达暧昧消息。"


class KeyFactChangedRejected(SendFailed):
    default_message = "投递时的关键事实与消息冲突，渠道拒绝送达。"

    def __init__(self, fact_keys: tuple[str, ...]) -> None:
        super().__init__()
        self.fact_keys = fact_keys


class Channel(Protocol):
    @property
    def echo_client_ref(self) -> bool: ...

    async def send(self, conversation: Conversation, text: str, client_ref: UUID) -> Receipt: ...

    async def mark_read(self, conversation: Conversation, up_to_seq: int) -> None: ...

    async def find_sent(
        self, conversation: Conversation, text: str, after: datetime, client_ref: UUID
    ) -> tuple[Receipt, ...]: ...
