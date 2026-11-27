"""Deterministic chat responses for the sandbox terminal."""

from human.core.clock import Clock
from human.core.rng import Rng
from human.llm.provider import FakeProvider, Request, Response
from human.mind.chat import ChatOutput, MessageDraft


class TerminalFakeProvider(FakeProvider):
    def __init__(self, clock: Clock, rng: Rng) -> None:
        super().__init__(clock, ())
        self._random = rng.stream("terminal-fake-chat")

    async def complete(self, request: Request) -> Response:
        self.requests.append(request)
        choice = self._random.randrange(12)
        if choice == 0:
            output = ChatOutput(reply="seen_no_reply", inner_thought="刚好在忙")
        elif choice == 1:
            output = ChatOutput(reply="later", later_minutes=4, inner_thought="过会儿再说")
        else:
            phrases = ("在呢", "刚摸了会儿鱼", "嗯嗯", "哈哈哈哈", "我看到啦", "刚回宿舍")
            messages = [
                MessageDraft(key=f"m{index + 1}", text=phrase)
                for index, phrase in enumerate(self._random.sample(phrases, 1 + choice % 2))
            ]
            output = ChatOutput(reply="now", inner_thought="想回两句", messages=messages)
        return Response(output.model_dump_json(), "stop")
