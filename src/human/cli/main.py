"""humanctl command-line entry point."""

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, cast

import typer
from psycopg import AsyncConnection, Error
from psycopg.rows import TupleRow

from human import startup
from human.config import Config, load_config
from human.core.clock import TZ, Clock, RealClock, SimClock
from human.core.environment import ClockMode, Environment
from human.core.errors import DatabaseNotInitialized, HumanError, StartupRefused
from human.core.events import EventType
from human.store.events import append_event
from human.store.migrate import migrate, migration_status
from human.store.provision import clean_test_databases, create_database

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)
db = typer.Typer(no_args_is_help=True)
app.add_typer(db, name="db")

ConfigOption = Annotated[Path | None, typer.Option("--config", help="环境 TOML 配置路径")]
_ENVIRONMENT_NAMES = {
    Environment.SANDBOX: "沙盒",
    Environment.REHEARSAL: "排练",
    Environment.QQ_ACCEPTANCE: "QQ 验收",
    Environment.PRODUCTION: "正式",
}
_MODE_NAMES = {"normal": "正常", "listen_only": "只收不发", "paused": "暂停"}
_WEEKDAYS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


@app.callback()
def main(ctx: typer.Context, config: ConfigOption = None) -> None:
    """查看角色状态并管理环境数据库。"""
    ctx.obj = config


def _config(ctx: typer.Context, local: Path | None) -> Config:
    return load_config(local or cast(Path | None, ctx.find_root().obj))


@contextmanager
def _command_errors() -> Iterator[None]:
    try:
        yield
    except HumanError as error:
        code = 1
        if isinstance(error, DatabaseNotInitialized):
            code = 4
        elif isinstance(error, StartupRefused):
            code = 3
        typer.echo(str(error), err=True)
        raise typer.Exit(code) from None
    except Error:
        typer.echo("数据库操作失败。请检查数据库状态和账号权限。", err=True)
        raise typer.Exit(1) from None


def _beijing_time(value: datetime) -> str:
    local = value.astimezone(TZ)
    return f"{local:%Y-%m-%d} {_WEEKDAYS[local.weekday()]} {local:%H:%M}"


async def _show_status(config: Config) -> None:
    async with startup.check(config) as conn:
        _, state, progress, heartbeat = await startup.character_state(conn, config.character)
        applied, total = await migration_status(conn)

    typer.echo(f"环境：{_ENVIRONMENT_NAMES[config.environment]}（{config.environment.value}）")
    if config.clock.mode == ClockMode.SIM:
        typer.echo(f"时钟：模拟（sim）；生活进度：{_beijing_time(progress)}")
    else:
        now = _beijing_time(RealClock().now())
        typer.echo(f"时钟：真实（real）；当前北京时间：{now}；生活进度：{_beijing_time(progress)}")
    database = config.database
    migration_count = f"迁移 {applied}/{total}"
    if applied < total:
        migration_count += f"，待执行 {total - applied}"
    typer.echo(
        f"数据库：正常（{database.name} @ {database.host}:{database.port}，{migration_count}）"
    )
    typer.echo(f"她的模式：{_MODE_NAMES[state]}")
    typer.echo(f"最后心跳：{_beijing_time(heartbeat) if heartbeat is not None else '无'}")


@app.command()
def status(ctx: typer.Context, config: ConfigOption = None) -> None:
    """显示当前环境、数据库和角色状态。"""
    with _command_errors():
        asyncio.run(_show_status(_config(ctx, config)))


@db.command("create")
def db_create(
    ctx: typer.Context,
    config: ConfigOption = None,
    confirm_production: Annotated[bool, typer.Option(help="确认初始化正式数据库")] = False,
) -> None:
    """创建并初始化一个环境数据库。"""
    with _command_errors():
        settings = _config(ctx, config)
        asyncio.run(
            create_database(settings, for_test=False, confirm_production=confirm_production)
        )
        typer.echo(f"数据库已初始化（{settings.database.name}）。")


async def _migrate_environment(config: Config) -> tuple[int, ...]:
    async with startup.check(config) as conn:

        async def record_migration(transaction: AsyncConnection[TupleRow], version: int) -> None:
            character_id, _, progress, _ = await startup.character_state(
                transaction, config.character
            )
            clock: Clock = SimClock(progress) if config.clock.mode == ClockMode.SIM else RealClock()
            await append_event(
                transaction,
                character_id=character_id,
                event_type=EventType.MIGRATED,
                world_time=clock.now(),
                actor="system",
                payload={"version": version},
            )

        return await migrate(conn, on_applied=record_migration)


@db.command("migrate")
def db_migrate(ctx: typer.Context, config: ConfigOption = None) -> None:
    """核对环境后执行待处理的迁移。"""
    with _command_errors():
        applied = asyncio.run(_migrate_environment(_config(ctx, config)))
        typer.echo(f"已执行 {len(applied)} 项迁移。" if applied else "没有待执行的迁移。")


@db.command("clean-tests")
def db_clean_tests(ctx: typer.Context, config: ConfigOption = None) -> None:
    """清理测试数据库和未拥有数据库的测试账号。"""
    with _command_errors():
        databases, roles, skipped_databases, skipped_roles = asyncio.run(
            clean_test_databases(_config(ctx, config).database)
        )
        typer.echo(f"已清理 {databases} 个测试库和 {roles} 个测试账号。")
        if skipped_databases:
            typer.echo(f"以下库的所有者不是测试账号，已跳过：{', '.join(skipped_databases)}。")
        if skipped_roles:
            typer.echo(f"以下测试账号删除失败，已跳过：{', '.join(skipped_roles)}。")
