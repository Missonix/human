"""Deterministic chat responses for the sandbox terminal."""

from collections.abc import Iterable
from datetime import datetime
from json import loads
from re import MULTILINE, compile

from human.core.clock import Clock
from human.core.rng import Rng
from human.llm.provider import FakeProvider, FakeStep, Request, Response
from human.mind.chat import ChatOutput, DuePromiseDecision, MessageDraft, PromiseDraft
from human.promises.dates import PromiseDateRules, resolve

_DUE_HANDLE = compile(r"^\[(P[1-9][0-9]*)\] 你之前答应过：", MULTILINE)
_INBOUND_LINE = compile(r"^[0-9]+月[0-9]+日 [0-9:]+ 对方：(.*)$", MULTILINE)
_INTERVIEW_WEEKDAY = compile(r"(下周|这周|周|星期|礼拜)([一二三四五六日天1-7])")


class TerminalFakeProvider(FakeProvider):
    def __init__(
        self,
        clock: Clock,
        rng: Rng,
        *,
        date_rules: PromiseDateRules = PromiseDateRules(),
        script: Iterable[Response | BaseException | FakeStep] | None = None,
    ) -> None:
        super().__init__(clock, script if script is not None else ())
        self._date_rules = date_rules
        self._scripted = script is not None
        self._random = rng.stream("terminal-fake-chat")

    async def complete(self, request: Request) -> Response:
        if self._scripted:
            return await super().complete(request)
        self.requests.append(request)
        context = next(
            (
                message["content"]
                for message in request.messages
                if message["role"] == "user" and isinstance(message["content"], str)
            ),
            "",
        )
        output = _promise_turn(context, self._clock.now(), self._date_rules)
        if output is None:
            output = self._casual_turn()
        return Response(output.model_dump_json(), "stop")

    def _casual_turn(self) -> ChatOutput:
        choice = self._random.randrange(12)
        if choice == 0:
            return ChatOutput(reply="seen_no_reply", inner_thought="刚好在忙")
        if choice == 1:
            return ChatOutput(reply="later", later_minutes=4, inner_thought="过会儿再说")
        phrases = ("在呢", "刚摸了会儿鱼", "嗯嗯", "哈哈哈哈", "我看到啦", "刚回宿舍")
        messages = [
            MessageDraft(key=f"m{index + 1}", text=phrase)
            for index, phrase in enumerate(self._random.sample(phrases, 1 + choice % 2))
        ]
        return ChatOutput(reply="now", inner_thought="想回两句", messages=messages)


def _promise_turn(context: str, now: datetime, rules: PromiseDateRules) -> ChatOutput | None:
    handles = _DUE_HANDLE.findall(context)
    if handles:
        first, *remaining = handles
        return ChatOutput(
            reply="now",
            inner_thought="到时间了，问问面试",
            messages=[MessageDraft(key="m1", text="在吗"), MessageDraft(key="m2", text="面试咋样")],
            due_promises=[
                DuePromiseDecision(handle=first, asked=True, message_key="m2"),
                *(DuePromiseDecision(handle=handle, asked=False) for handle in remaining),
            ],
        )

    inbound = _INBOUND_LINE.findall(context)
    if not inbound:
        return None
    latest = loads(inbound[-1])
    if "面试" not in latest:
        return None
    weekday = _INTERVIEW_WEEKDAY.search(latest)
    if weekday is None:
        return None
    prefix = weekday[1] if weekday[1] in ("下周", "这周") else "周"
    when = prefix + weekday[2]
    when_text = f"{when}晚上"
    if resolve(when_text, now, rules) is None:
        return None
    return ChatOutput(
        reply="now",
        inner_thought="记着周几问问面试",
        messages=[MessageDraft(key="m1", text=f"{when}我问你")],
        promises=[PromiseDraft(topic="问面试结果", when_text=when_text, message_key="m1")],
    )
