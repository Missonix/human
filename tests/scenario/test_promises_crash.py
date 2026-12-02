from datetime import timedelta

import pytest
from conftest import TestDatabase as SandboxDatabase
from test_promises import _NEXT_DUE, _THURSDAY, _WORLD_WORK_THROUGH, _ask, _scenario
from test_terminal_chat import (
    _CHAT_ARGS,
    _FAKE_CLI,
    _RECOVERY_CLI,
    _STOP_HOOK,
    _chat_at_crash_hook,
    _invoke_cli,
    _monday_sandbox,
    _simulated_deliveries,
)

from human.store.chat import read_character
from human.store.db import connect

pytestmark = pytest.mark.asyncio

_COMMIT_CRASH = """
from human.runtime.life import start_runtime

def stop_after_commit(point):
    if point == TARGET:
        stop_at_marker(point)

cli.start_runtime = partial(start_runtime, hook=stop_after_commit)
cli.app()
"""

_SEND_CRASH = """
from human.channels.cli_sim import CliSim

class CrashingPhone(CliSim):
    async def send(self, conversation, text, client_ref):
        if text == TARGET and not DELIVER:
            stop_at_marker(text)
        receipt = await super().send(conversation, text, client_ref)
        if text == TARGET:
            stop_at_marker(text)
        return receipt

cli.CliSim = CrashingPhone
cli.app()
"""

_MAKE_PROMISE = "周四我有个面试\n/time +10m\n"
_ADVANCE_TO_DUE = "/time 2026-12-03 20:05\n"
_GREETING = "在吗"
_QUESTION = "面试咋样"


async def _rows(config, statement, params=()):
    async with connect(config) as conn:
        return await (await conn.execute(statement, params)).fetchall()


async def _received(config):
    return [delivery.content for delivery in await _simulated_deliveries(config)]


async def _register_before_due(sandbox: SandboxDatabase) -> None:
    before_due = _THURSDAY - timedelta(minutes=5)
    await _invoke_cli(
        sandbox.path,
        *_CHAT_ARGS,
        "--speed",
        "1",
        launcher=_FAKE_CLI,
        inputs=(_MAKE_PROMISE + f"/time {before_due:%Y-%m-%d %H:%M}\n").encode(),
    )
    _, progress = await read_character(sandbox.config, resume_thoughts=True)
    assert before_due <= progress < _THURSDAY
    assert await _rows(sandbox.config, _WORLD_WORK_THROUGH, (progress,)) == [(0, 0)]


@pytest.mark.parametrize(
    ("target", "delivered", "recovered_status", "final_status", "final_chances"),
    [
        (_QUESTION, True, "fulfilled", "fulfilled", 0),
        (_QUESTION, False, "awaiting", "awaiting", 0),
        (_GREETING, True, "pending", "fulfilled", 1),
    ],
    ids=["question-delivered", "question-not-delivered", "greeting-in-flight"],
)
async def test_sigkill_during_a_promise_batch_does_not_repeat_the_question(
    database_factory, tmp_path, target, delivered, recovered_status, final_status, final_chances
):
    sandbox = await _monday_sandbox(database_factory)
    await _register_before_due(sandbox)
    launcher = _STOP_HOOK + f"\nTARGET = {target!r}\nDELIVER = {delivered!r}\n" + _SEND_CRASH
    marker = tmp_path / "promise-send"
    async with _chat_at_crash_hook(sandbox.path, marker, launcher, _ADVANCE_TO_DUE):
        assert marker.read_text(encoding="utf-8") == target
        assert await _rows(
            sandbox.config,
            "SELECT content, status FROM public.outbox WHERE status IN ('sending', 'planned')"
            " ORDER BY seq_in_batch",
        ) == (
            [(_QUESTION, "sending")]
            if target == _QUESTION
            else [(_GREETING, "sending"), (_QUESTION, "planned")]
        )
        assert (await _received(sandbox.config)).count(target) == int(delivered)

    _, restart_at = await read_character(sandbox.config, resume_thoughts=True)
    await _invoke_cli(sandbox.path, *_CHAT_ARGS, launcher=_RECOVERY_CLI)
    assert await _rows(
        sandbox.config,
        "SELECT status, chances_used FROM public.promises",
    ) == [(recovered_status, final_chances)]
    if target == _GREETING:
        assert await _rows(
            sandbox.config,
            """
            SELECT content, status FROM public.outbox
            WHERE content IN ('在吗', '面试咋样') ORDER BY seq_in_batch
            """,
        ) == [(_GREETING, "sent"), (_QUESTION, "cancelled")]
        before_retry = await _received(sandbox.config)
        assert _QUESTION not in before_retry
        [(next_due,)] = await _rows(sandbox.config, _NEXT_DUE)
        assert next_due == restart_at + timedelta(minutes=30)

        async with _scenario(sandbox.config, _ask()) as resumed:
            await resumed.clock.advance_to(next_due - timedelta(minutes=1))
            assert await _received(sandbox.config) == before_retry
            assert resumed.provider.requests == []

            await resumed.clock.advance_to(next_due + timedelta(minutes=1))
            assert await _received(sandbox.config) == [*before_retry, _GREETING, _QUESTION]
            assert len(resumed.provider.requests) == 1
    else:
        await _invoke_cli(sandbox.path, *_CHAT_ARGS, launcher=_RECOVERY_CLI, inputs=b"/time +2h\n")
    assert await _rows(sandbox.config, "SELECT status, chances_used FROM public.promises") == [
        (final_status, final_chances)
    ]
    assert (await _received(sandbox.config)).count(_QUESTION) == int(final_status == "fulfilled")


@pytest.mark.parametrize(
    ("point", "registered", "thought_count", "claimed", "rounds"),
    [
        ("after_promise_registration", False, 0, False, 1),
        ("after_promise_due", True, 1, False, 1),
        ("after_promise_claim", True, 1, True, 2),
    ],
    ids=["register-and-mail", "mail-and-thought", "claim-and-outbox"],
)
async def test_sigkill_after_promise_commit_recovers_the_durable_work(
    database_factory, tmp_path, point, registered, thought_count, claimed, rounds
):
    sandbox = await _monday_sandbox(database_factory)
    if registered:
        await _register_before_due(sandbox)
    launcher = _STOP_HOOK + f"\nTARGET = {point!r}\n" + _COMMIT_CRASH
    marker = tmp_path / "promise-commit"
    inputs = _ADVANCE_TO_DUE if registered else _MAKE_PROMISE
    async with _chat_at_crash_hook(sandbox.path, marker, launcher, inputs):
        assert marker.read_text(encoding="utf-8") == point
        assert await _rows(
            sandbox.config,
            """
            SELECT status, run_seq,
                   (SELECT count(*) FROM public.promise_sources),
                   (SELECT count(*) FROM public.mailbox
                    WHERE kind = 'promise_due' AND status = 'pending'),
                   (SELECT count(*) FROM public.thoughts WHERE trigger_kind = 'promise'),
                   (SELECT count(*) FROM public.outbox WHERE fulfills_promise_id IS NOT NULL)
            FROM public.promises
            """,
        ) == [
            (
                "asking" if claimed else "pending",
                1,
                1,
                int(not registered),
                thought_count,
                int(claimed),
            )
        ]
        assert _QUESTION not in await _received(sandbox.config)

    await _invoke_cli(
        sandbox.path,
        *_CHAT_ARGS,
        launcher=_FAKE_CLI,
        inputs="/time 2026-12-03 21:00\n".encode(),
    )
    assert (await _received(sandbox.config)).count(_QUESTION) == 1
    assert await _rows(
        sandbox.config,
        """
        SELECT status, run_seq, chances_used,
               (SELECT count(*) FROM public.promises),
               (SELECT count(*) FROM public.promise_sources),
               (SELECT count(*) FROM public.mailbox WHERE kind = 'promise_due'),
               (SELECT count(*) FROM public.thoughts WHERE trigger_kind = 'promise')
        FROM public.promises
        """,
    ) == [("fulfilled", rounds, 0, 1, 1, rounds, rounds)]
