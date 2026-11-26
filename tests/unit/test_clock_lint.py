import json
import subprocess
import sys
from pathlib import Path


def test_ruff_bans_asyncio_waits_and_task_scheduling_in_business_code(tmp_path: Path) -> None:
    apis = (
        "create_task ensure_future TaskGroup gather wait wait_for timeout timeout_at Timeout shield "
        "sleep Event Semaphore BoundedSemaphore Lock Condition Barrier Queue as_completed Runner "
        "get_event_loop get_running_loop new_event_loop"
    ).split()
    apis += [
        f"AbstractEventLoop.{method}"
        for method in ("call_soon", "call_later", "call_at", "run_in_executor", "create_task")
    ]
    sample = tmp_path / "business_waits.py"
    sample.write_text(
        "import asyncio\n"
        + "".join(f"asyncio.{api}(None)\n" for api in apis)
        + "asyncio.run(None)\n"
        + "asyncio.CancelledError()\n",
        encoding="utf-8",
    )
    root = Path(__file__).resolve().parents[2]
    lint = subprocess.run(
        [
            str(Path(sys.executable).with_name("ruff")),
            "check",
            "--config",
            str(root / "pyproject.toml"),
            "--select",
            "TID251",
            "--output-format",
            "json",
            str(sample),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert lint.returncode == 1, lint.stderr
    diagnostics = json.loads(lint.stdout)
    assert {diagnostic["location"]["row"] for diagnostic in diagnostics} == set(
        range(2, 2 + len(apis))
    )
    assert {diagnostic["code"] for diagnostic in diagnostics} == {"TID251"}
