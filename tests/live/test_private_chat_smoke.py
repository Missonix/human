from asyncio import sleep, timeout
from dataclasses import dataclass
from datetime import time

import pytest

from human.channels.base import Conversation
from human.channels.cli_sim import CliSim
from human.config import Config, DurationRange, load_config
from human.core.environment import Environment
from human.store.chat import Inbound, read_character
from human.store.db import connect

_PEER = "周夕"
_INPUTS = (
    "哈喽 是刚才课上加我的姜姜吗？",
    "我怕加错人了，你念的是软件工程吧？",
    "我刚从食堂出来 人挤爆了 你吃饭没？",
)


def _configure_turns(config: Config, model: str) -> Config:
    chat = config.llm.routes["chat"].model_copy(update={"model": model})
    llm = config.llm.model_copy(update={"routes": {**config.llm.routes, "chat": chat}})
    zero = DurationRange(minimum=0, maximum=0)
    runtime = config.runtime.model_copy(
        update={
            "wake_at": time.min,
            "sleep_at": time.max,
            "classes": (),
            "free_glance_seconds": zero,
            "read_quiet_seconds": 0,
            "thinking_seconds": zero,
            "typing_jitter_seconds": 0,
        }
    )
    return config.model_copy(update={"llm": llm, "runtime": runtime})


@dataclass(frozen=True)
class _Turn:
    reply: str
    model: str
    batch_status: str | None
    sent: list[str]
    read_receipt_sent_seq: int

    @property
    def finished(self) -> bool:
        return self.reply != "now" or self.batch_status == "sent"


async def _read_turn(config: Config, watermark: int) -> _Turn | None:
    async with connect(config) as conn:
        row = await (
            await conn.execute(
                """
                SELECT d.decision ->> 'reply', c.model, b.status, ARRAY(
                    SELECT o.content FROM public.outbox o
                    WHERE o.batch_id = b.batch_id AND o.status = 'sent'
                    ORDER BY o.seq_in_batch
                ), room.read_receipt_sent_seq
                FROM public.thoughts t
                JOIN public.conversations room ON room.conversation_id = t.conversation_id
                JOIN public.decision_records d ON d.decision_id = t.decision_id
                JOIN public.llm_calls c ON c.call_id = ANY(d.llm_call_ids)
                LEFT JOIN public.batches b ON b.thought_id = t.thought_id
                WHERE room.channel_conversation_key = %s AND t.trigger_kind = 'read'
                    AND t.read_watermark_seq = %s AND c.route = 'chat' AND c.status = 'ok'
                """,
                (_PEER, watermark),
            )
        ).fetchone()
    return _Turn(*row) if row is not None else None


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["deepseek-v4.1-flash", "glm-5.3-flash"])
async def test_live_private_chat_three_turns(database_factory, model: str) -> None:
    from human.runtime.life import ModeChange, start_runtime

    database = await database_factory(Environment.REHEARSAL)
    config = _configure_turns(load_config(database.path, for_test=True), model)
    character_id, _ = await read_character(config)
    conversation = Conversation(character_id, "cli_sim", config.character, _PEER)
    life = await start_runtime(config, channel_factory=lambda clock: CliSim(config, clock))
    assert isinstance(life.channel, CliSim)
    life.submit(ModeChange("normal"))
    try:
        expected_replies: list[str] = []
        for seq, text in enumerate(_INPUTS, 1):
            life.submit(Inbound(_PEER, text, channel_seq=seq, self_account=config.character))
            try:
                async with timeout(config.llm.routes["chat"].deadline_seconds + 30):
                    while True:
                        turn = await _read_turn(config, seq)
                        if turn is not None and turn.finished and turn.read_receipt_sent_seq >= seq:
                            break
                        if life.handle.done():
                            life.handle.result()
                            pytest.fail("生命参与者在私聊结束前退出。")
                        await sleep(0.25)
            except TimeoutError:
                pytest.fail(
                    f"第 {seq} 轮未完成对应的渠道行为，请查本轮决策和模型账本。", pytrace=False
                )

            assert turn.model == model
            if turn.reply == "now":
                assert turn.sent
                expected_replies.extend(turn.sent)
            else:
                assert turn.reply in {"later", "seen_no_reply"} and turn.batch_status is None

            phone = await life.channel.history(conversation)
            assert [activity.up_to_seq for activity in phone if activity.kind == "read"] == list(
                range(1, seq + 1)
            )
            assert [activity.content for activity in phone if activity.kind == "message"] == (
                expected_replies
            )
        assert expected_replies, "这三轮需至少验证一次从模型到送达的完整回复。"
    finally:
        await life.stop()
