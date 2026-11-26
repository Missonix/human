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
from human.core.errors import ConfigError, DatabaseNotInitialized, HumanError, StartupRefused
from human.core.events import EventType
from human.llm import diagnostics
from human.llm.service import open_ledger
from human.store.events import append_event
from human.store.migrate import migrate, migration_status
from human.store.provision import clean_test_databases, create_database

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)
db = typer.Typer(no_args_is_help=True)
app.add_typer(db, name="db")
llm_commands = typer.Typer(no_args_is_help=True)
app.add_typer(llm_commands, name="llm")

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


def _real_llm_config(
    ctx: typer.Context, local: Path | None, route: str, model: str | None
) -> Config:
    config = _config(ctx, local)
    if config.clock.mode != ClockMode.REAL:
        raise ConfigError("真模型命令需要真实时钟。请使用排练库 --config config/rehearsal.toml。")
    if route not in config.llm.routes:
        raise ConfigError("未知的 LLM 路由。请检查 llm.toml。")
    if model is not None and model not in config.llm.models:
        raise ConfigError("未知的 LLM 模型。请检查 llm.toml。")
    return config


@llm_commands.command("ping")
def llm_ping(
    ctx: typer.Context,
    route: Annotated[str, typer.Option()],
    model: Annotated[str | None, typer.Option()] = None,
    config: ConfigOption = None,
) -> None:
    """发出一次真模型请求，并输出用量和解析后的回复。"""
    with _command_errors():
        reply, sample = asyncio.run(
            diagnostics.ping(_real_llm_config(ctx, config, route, model), route, model)
        )
        if sample is None:
            typer.echo("未读取到本次结算记录，请检查数据库记账状态。", err=True)
            typer.echo(f"回复 {reply.reply}")
            return
        typer.echo(f"模型 {sample.model}，耗时 {sample.latency_ms} ms")
        if sample.cost_source == "platform":
            typer.echo("token 用量缺失")
        else:
            typer.echo(
                f"token 输入 {sample.input_tokens}，缓存命中 {sample.cached_tokens}，"
                f"输出 {sample.output_tokens}，思考 {sample.reasoning_tokens}"
            )
        cost_label = "实收" if sample.cost_source == "platform" else "估算"
        typer.echo(f"finish_reason {sample.finish_reason}，{cost_label} ¥{sample.cost:.6f}")
        typer.echo(f"回复 {reply.reply}")


@llm_commands.command("bench")
def llm_bench(
    ctx: typer.Context,
    route: Annotated[str, typer.Option()],
    calls: Annotated[int, typer.Option(min=1, max=100)],
    concurrency: Annotated[int, typer.Option(min=1, max=3)],
    prefix_file: Annotated[Path, typer.Option(dir_okay=False)],
    prefix_chars: Annotated[int, typer.Option(min=1)],
    model: Annotated[str | None, typer.Option()] = None,
    allow_spend: Annotated[bool, typer.Option("--allow-spend")] = False,
    config: ConfigOption = None,
) -> None:
    """发出有限数量的真模型请求，测量延迟、缓存和用量。"""
    with _command_errors():
        if not allow_spend:
            raise ConfigError("此命令会产生模型费用，请显式提供 --allow-spend。")
        settings = _real_llm_config(ctx, config, route, model)
        if prefix_file.resolve().name == ".env":
            raise ConfigError("请为 --prefix-file 提供用于测试缓存的文本。")
        try:
            with prefix_file.open(encoding="utf-8") as file:
                prefix = file.read(prefix_chars)
        except (OSError, UnicodeError, OverflowError):
            raise ConfigError("无法读取 --prefix-file 指定的 UTF-8 文本。") from None
        result = asyncio.run(
            diagnostics.bench(
                settings, route, model, calls=calls, concurrency=concurrency, prefix=prefix
            )
        )
        _echo_bench_result(result)


def _echo_bench_result(result: diagnostics.BenchResult) -> None:
    typer.echo(f"已发出 {result.dispatched} 个请求。")
    if result.unsettled:
        typer.echo(f"未结账的请求 {result.unsettled} 个，这部分费用未知。")
    measured = [sample for sample in result.samples if sample is not None]
    if measured:
        p50, p95, maximum = diagnostics.percentiles(measured)
        typer.echo(f"耗时 P50 {p50} ms，P95 {p95} ms，最大 {maximum} ms")
        size = len(measured)
        typer.echo(
            f"平均 token 输入 {sum(s.input_tokens for s in measured) / size:.1f}，"
            f"缓存命中 {sum(s.cached_tokens for s in measured) / size:.1f}，"
            f"输出 {sum(s.output_tokens for s in measured) / size:.1f}"
        )
    typer.echo(
        "错误 "
        + ("，".join(f"{name} {count}" for name, count in sorted(result.errors.items())) or "无")
    )
    for index, sample in enumerate(result.samples[1:], start=2):
        ratio = (
            f"{sample.cached_tokens / sample.input_tokens:.1%}"
            if sample and sample.input_tokens
            else "无用量"
        )
        typer.echo(f"第 {index} 次缓存命中比例 {ratio}")
    estimates = [sample.cost for sample in measured if sample.cost_source == "estimate"]
    platform_costs = [sample.cost for sample in measured if sample.cost_source == "platform"]
    if estimates:
        typer.echo(f"已结账请求估算总花费 ¥{sum(estimates):.6f}")
    if platform_costs:
        typer.echo(f"已结账请求实收总额 ¥{sum(platform_costs):.6f}")


async def _purge_payloads(config: Config) -> int:
    ledger = await open_ledger(config, RealClock(), recover=False)
    try:
        return await ledger.purge()
    finally:
        await ledger.close()


@llm_commands.command("purge")
def llm_purge(ctx: typer.Context, config: ConfigOption = None) -> None:
    """删除当前数据库中已经过期的模型请求和回复。"""
    with _command_errors():
        count = asyncio.run(_purge_payloads(_config(ctx, config)))
        typer.echo(f"已删除 {count} 条过期请求和回复。")
