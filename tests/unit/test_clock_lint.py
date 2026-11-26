import json
import subprocess
import sys
from pathlib import Path

import pytest

_ASYNCIO_APIS = (
    "create_task current_task ensure_future TaskGroup gather wait wait_for timeout timeout_at Timeout "
    "shield sleep Event Semaphore BoundedSemaphore Lock Condition Barrier Queue as_completed Runner "
    "get_event_loop get_running_loop new_event_loop"
)
_BANNED_APIS = (
    [f"asyncio.{api}" for api in _ASYNCIO_APIS.split()]
    + [
        f"asyncio.AbstractEventLoop.{method}"
        for method in ("call_soon", "call_later", "call_at", "run_in_executor", "create_task")
    ]
    + ["datetime.datetime.now", "time.time_ns"]
)


@pytest.mark.parametrize("filename", ["src/human/runtime/sample.py", "src/human/core/ids.py"])
def test_project_ruff_rules_ban_asyncio_and_system_time(filename: str) -> None:
    imports = ["import asyncio", "import datetime", "import time", ""]
    lines = [*imports, *(f"{api}(None)" for api in _BANNED_APIS)]
    lines.extend(["asyncio.run(None)", "asyncio.CancelledError()"])
    root = Path(__file__).resolve().parents[2]

    lint = subprocess.run(
        [
            str(Path(sys.executable).with_name("ruff")),
            "check",
            "--output-format",
            "json",
            "--stdin-filename",
            filename,
            "-",
        ],
        input="\n".join(lines) + "\n",
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )

    assert lint.returncode == 1, lint.stderr
    diagnostics = json.loads(lint.stdout)
    first_use = len(imports) + 1
    assert {diagnostic["location"]["row"] for diagnostic in diagnostics} == set(
        range(first_use, first_use + len(_BANNED_APIS))
    )
    assert {diagnostic["code"] for diagnostic in diagnostics} == {"TID251"}
