# TID251 recognizes static qualified names. With member bans, the measured
# `getattr(asyncio.tasks, "current_task")()` and `loop.call_soon(...)` are not caught.
import json
import subprocess
import sys
from pathlib import Path

import pytest

_ASYNCIO_APIS = (
    "create_task current_task ensure_future TaskGroup gather wait wait_for timeout timeout_at Timeout "
    "shield sleep to_thread Event Semaphore BoundedSemaphore Lock Condition Barrier Queue "
    "as_completed Runner "
    "get_event_loop get_running_loop new_event_loop"
)
_SUBMODULE_APIS = {
    "tasks": "create_task current_task ensure_future gather wait wait_for shield sleep as_completed",
    "locks": "Event Semaphore BoundedSemaphore Lock Condition Barrier",
    "queues": "Queue",
    "timeouts": "timeout timeout_at Timeout",
    "taskgroups": "TaskGroup",
    "threads": "to_thread",
}
_BANNED_APIS = (
    [f"asyncio.{api}" for api in _ASYNCIO_APIS.split()]
    + [
        f"asyncio.{module}.{api}"
        for module, apis in _SUBMODULE_APIS.items()
        for api in apis.split()
    ]
    + [
        f"asyncio.AbstractEventLoop.{method}"
        for method in ("call_soon", "call_later", "call_at", "run_in_executor", "create_task")
    ]
    + ["datetime.datetime.now", "time.time_ns"]
)


def _lint(filename: str, source: str) -> subprocess.CompletedProcess[str]:
    root = Path(__file__).resolve().parents[2]
    return subprocess.run(
        [
            str(Path(sys.executable).with_name("ruff")),
            "check",
            "--output-format",
            "json",
            "--stdin-filename",
            filename,
            "-",
        ],
        input=source,
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )


@pytest.mark.parametrize("filename", ["src/human/runtime/sample.py", "src/human/core/ids.py"])
def test_project_ruff_rules_ban_asyncio_and_system_time(filename: str) -> None:
    imports = ["import asyncio", "import datetime", "import time", ""]
    lines = [*imports, *(f"{api}(None)" for api in _BANNED_APIS)]
    lines.extend(["asyncio.run(None)", "asyncio.CancelledError()"])
    lint = _lint(filename, "\n".join(lines) + "\n")
    assert lint.returncode == 1, lint.stderr
    diagnostics = json.loads(lint.stdout)
    first_use = len(imports) + 1
    assert {diagnostic["location"]["row"] for diagnostic in diagnostics} == set(
        range(first_use, first_use + len(_BANNED_APIS))
    )
    assert {diagnostic["code"] for diagnostic in diagnostics} == {"TID251"}


@pytest.mark.parametrize(
    "source",
    [
        "from asyncio.tasks import current_task\n\ncurrent_task()\n",
        "import asyncio.tasks\n\nasyncio.tasks.current_task()\n",
        "from asyncio import tasks\n\ntasks.current_task()\n",
        "import asyncio.tasks as tasks\n\ntasks.create_task(None)\n",
        "from asyncio.locks import Event\n\nEvent()\n",
        "from asyncio.queues import Queue\n\nQueue()\n",
        "from asyncio.timeouts import timeout\n\ntimeout(1)\n",
        "from asyncio.taskgroups import TaskGroup\n\nTaskGroup()\n",
        "from asyncio.threads import to_thread\n\nto_thread(str)\n",
        "import asyncio.threads as threads\n\nthreads.to_thread(str)\n",
    ],
)
def test_asyncio_submodule_imports_are_banned(source: str) -> None:
    lint = _lint("src/human/runtime/sample.py", source)
    assert lint.returncode == 1, lint.stderr
    assert "TID251" in {diagnostic["code"] for diagnostic in json.loads(lint.stdout)}


def test_to_thread_import_is_banned() -> None:
    lint = _lint("src/human/runtime/sample.py", "from asyncio import to_thread\n\nto_thread(str)\n")
    assert lint.returncode == 1, lint.stderr
    assert {diagnostic["code"] for diagnostic in json.loads(lint.stdout)} == {"TID251"}
