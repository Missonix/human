"""Run with .venv/bin/python tests/check_m3a_wheel.py using an offline UV_CACHE_DIR."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", action="store_true", help="run the isolated PostgreSQL case")
    args = parser.parse_args()
    if args.database and not os.environ.get("POSTGRES_PASSWORD"):
        parser.error("--database requires POSTGRES_PASSWORD in the process environment")

    root = Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix="human-m3a-wheel-") as directory:
        workspace = Path(directory).resolve()
        subprocess.run(
            ["uv", "build", "--offline", "--wheel", "--out-dir", str(workspace / "dist")],
            cwd=root,
            check=True,
        )
        (wheel,) = (workspace / "dist").glob("human-*.whl")
        env_dir = workspace / "env"
        subprocess.run(
            [
                "uv",
                "sync",
                "--offline",
                "--frozen",
                "--no-install-project",
                "--python",
                sys.executable,
            ],
            cwd=root,
            env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(env_dir)},
            check=True,
        )
        python = env_dir / "bin" / "python"
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--offline",
                "--no-deps",
                "--python",
                str(python),
                str(wheel),
            ],
            cwd=workspace,
            check=True,
        )
        (workspace / "config").mkdir()
        for name in ("sandbox.toml", "rehearsal.toml", "runtime.toml", "llm.toml"):
            shutil.copyfile(root / "config" / name, workspace / "config" / name)
        character_fixtures = Path("tests/fixtures/characters")
        shutil.copytree(root / character_fixtures, workspace / character_fixtures)
        test = root / "tests" / "unit" / "test_m3_character_routes.py"
        shutil.copyfile(test, workspace / test.name)
        subprocess.run(
            [
                str(python),
                "-I",
                "-m",
                "pytest",
                "-q",
                "-o",
                "asyncio_default_fixture_loop_scope=function",
                test.name,
            ],
            cwd=workspace,
            env={
                **{
                    key: value for key, value in os.environ.items() if key != "HUMAN_CHARACTER_ROOT"
                },
                "HUMAN_M3_CHECK_WHEEL": "1",
            },
            check=True,
        )
        if args.database:
            scenario = Path("tests/scenario/test_chat_flow.py")
            (workspace / scenario.parent).mkdir(parents=True)
            for path in (Path("tests/conftest.py"), scenario):
                shutil.copyfile(root / path, workspace / path)
            subprocess.run(
                [
                    str(python),
                    "-I",
                    "-m",
                    "pytest",
                    "-q",
                    "-o",
                    "asyncio_default_fixture_loop_scope=function",
                    f"{scenario}::test_configured_lin_role_runs_through_the_0005_private_chat",
                ],
                cwd=workspace,
                check=True,
            )


if __name__ == "__main__":
    main()
