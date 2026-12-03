"""Deterministic chat responses for the sandbox terminal."""

from collections.abc import Iterable, Mapping
from datetime import datetime
from json import loads
from re import MULTILINE, compile

from human.core.clock import TZ, Clock
from human.core.rng import Rng
from human.llm.provider import FakeOutcome, FakeProvider, Request, RequestMatch, Response
from human.mind.chat import ChatOutput, DuePromiseDecision, MessageDraft, PromiseDraft
from human.promises.dates import PromiseDateRules, resolve

_DUE_HANDLE = compile(r"^\[(P[1-9][0-9]*)\] 你之前答应过：", MULTILINE)
_INBOUND_LINE = compile(
    r"^[0-9]+月[0-9]+日 (?:星期[一二三四五六日] )?\d{2}:\d{2} 对方：(.*)$", MULTILINE
)
_INTERVIEW_WEEKDAY = compile(
    r"(上个?(?:周|星期|礼拜)|[下这]周|周|星期|礼拜)([一二三四五六日天1-7])"
)
_SNAPSHOT_TIME = compile(
    r"\A现在是北京时间 (\d{4})年(\d{2})月(\d{2})日 星期[一二三四五六日] (\d{2}):(\d{2})。"
)


class TerminalFakeProvider(FakeProvider):
    def __init__(
        self,
        clock: Clock,
        rng: Rng,
        *,
        date_rules: PromiseDateRules = PromiseDateRules(),
        script: Iterable[FakeOutcome] | None = None,
        by_request: Mapping[RequestMatch, Iterable[FakeOutcome]] | None = None,
    ) -> None:
        super().__init__(clock, script if script is not None else (), by_request=by_request)
        self._date_rules = date_rules
        self._scripted = script is not None
        self._random = rng.stream("terminal-fake-chat")

    async def complete(self, request: Request) -> Response:
        if (
            self._scripted
            or self.is_world_request(request)
            or self.is_memory_request(request)
            or self.is_offense_request(request)
            or self.has_script(request.route, request.purpose)
        ):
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
        output = _promise_turn(context, self._date_rules)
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


def _promise_turn(context: str, rules: PromiseDateRules) -> ChatOutput | None:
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
    snapshot_time = _SNAPSHOT_TIME.match(context)
    if weekday is None or snapshot_time is None:
        return None
    prefix, day_of_week = weekday.groups()
    if prefix.startswith("上"):
        return None
    # The prompt is rendered from the same snapshot as the output validator.
    # Its minute precision is sufficient for these weekday/evening rules.
    year, month, day, hour, minute = map(int, snapshot_time.groups())
    basis = datetime(year, month, day, hour, minute, tzinfo=TZ)
    when = (prefix if prefix in ("下周", "这周") else "周") + day_of_week
    when_text = f"{when}晚上"
    if resolve(when_text, basis, rules) is None:
        return None
    return ChatOutput(
        reply="now",
        inner_thought="记着周几问问面试",
        messages=[MessageDraft(key="m1", text=f"{when}我问你")],
        promises=[PromiseDraft(topic="问面试结果", when_text=when_text, message_key="m1")],
    )
