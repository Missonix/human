"""humanctl command-line entry point."""

import asyncio
from collections import defaultdict
from collections.abc import Coroutine, Iterator
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta
from math import isfinite
from pathlib import Path
from re import fullmatch
from time import monotonic
from typing import Annotated, Literal, TypedDict, cast
from uuid import UUID

import typer
from psycopg import AsyncConnection, Error
from psycopg.rows import TupleRow

from human import startup
from human.channels.cli_sim import Activity, CliSim
from human.channels.cli_sim.terminal import TerminalInput
from human.config import Config, load_config
from human.core.clock import TZ, Clock, RealClock, SimClock
from human.core.environment import ClockMode, Environment
from human.core.errors import ConfigError, DatabaseNotInitialized, HumanError, StartupRefused
from human.core.events import EventType
from human.core.rng import Rng
from human.llm import diagnostics
from human.llm.provider import Provider
from human.llm.service import open_ledger
from human.persona import CharacterPackError, load_character
from human.runtime.blind import run_blind
from human.runtime.blind_group import DEFAULT_MEMBER_MODEL, run_blind_group
from human.runtime.blind_interactive import DEFAULT_PEER_MODEL, run_blind_interactive
from human.runtime.fake import TerminalFakeProvider
from human.runtime.life import Life, TimeJump, start_runtime, switch_mode
from human.store import social
from human.store.chat import ChatTransaction, Inbound, Mode, read_recovery_times
from human.store.events import append_event
from human.store.memory_seed import seed_memory
from human.store.migrate import migrate, migration_status
from human.store.provision import clean_test_databases, create_database
from human.store.world import initialize_world
from human.store.world_timeline import Timeline, read_timeline, timeline_at
from human.world.fast_forward import WORLD_RULES_VERSION, advance_world, initial_world_state
from human.world.seed import MAX_WORLD_SEED, configured_world_seed

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)
db = typer.Typer(no_args_is_help=True)
app.add_typer(db, name="db")
world_commands = typer.Typer(no_args_is_help=True)
app.add_typer(world_commands, name="world")
memory_commands = typer.Typer(no_args_is_help=True)
app.add_typer(memory_commands, name="memory")
relationship_commands = typer.Typer(no_args_is_help=True)
app.add_typer(relationship_commands, name="relationship")
llm_commands = typer.Typer(no_args_is_help=True)
app.add_typer(llm_commands, name="llm")

ConfigOption = Annotated[Path | None, typer.Option("--config", help="环境 TOML 配置路径")]
BlindScriptsDirectoryOption = Annotated[
    Path | None,
    typer.Option("--scripts-dir", file_okay=False, help="盲评 YAML 脚本目录，可配合自选输出位置"),
]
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


def _run_command[T](operation: Coroutine[object, object, T]) -> T:
    return asyncio.run(operation)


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


def _world_cutoff(value: str) -> datetime:
    try:
        if fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            return datetime.combine(date.fromisoformat(value), time(8), TZ)
        parsed = datetime.fromisoformat(value)
        if parsed.utcoffset() is None:
            return parsed.replace(tzinfo=TZ)
        return parsed.astimezone(TZ)
    except (ValueError, OverflowError):
        raise ConfigError("请提供 YYYY-MM-DD 或 ISO 日期时间。") from None


async def _show_status(config: Config) -> None:
    async with startup.check(config) as conn:
        _, state, progress, heartbeat = await startup.character_state(conn, config.character)
        applied, total = await migration_status(conn)

    typer.echo(f"环境：{_ENVIRONMENT_NAMES[config.environment]}（{config.environment.value}）")
    typer.echo(f"角色：{config.character_pack.voice.display_name}")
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
    as_of: Annotated[str | None, typer.Option(help="沙盒建库时的日期或 ISO 日期时间")] = None,
    confirm_production: Annotated[bool, typer.Option(help="确认初始化正式数据库")] = False,
) -> None:
    """创建并初始化一个环境数据库。"""
    with _command_errors():
        settings = _config(ctx, config)
        _run_command(
            create_database(
                settings,
                for_test=False,
                confirm_production=confirm_production,
                as_of=None if as_of is None else _world_cutoff(as_of),
            )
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


async def _init_world(config: Config) -> bool:
    pack = config.character_pack
    with RealClock().no_park("初始化世界"):
        async with startup.check(config) as conn, conn.transaction():
            character_id, _, _, _ = await startup.character_state(conn, config.character)
            return await initialize_world(
                conn,
                character_id,
                pack,
                seed=configured_world_seed(config.random.seed),
                social_config=config.runtime.social,
            )


@world_commands.command("init")
def world_init(ctx: typer.Context, config: ConfigOption = None) -> None:
    """为已迁移的数据库补建世界历史。"""
    with _command_errors():
        initialized = _run_command(_init_world(_config(ctx, config)))
        typer.echo("已初始化世界。" if initialized else "世界已经初始化。")


async def _init_memory(config: Config) -> None:
    with RealClock().no_park("初始化记忆种子"):
        async with startup.check(config) as conn, conn.transaction():
            applied, total = await migration_status(conn)
            if applied != total:
                raise ConfigError("请先运行 humanctl db migrate，再初始化记忆种子。")
            character_id, _, _, _ = await startup.character_state(conn, config.character)
            await seed_memory(
                conn, character_id, config.character_pack, social_config=config.runtime.social
            )


@memory_commands.command("init")
def memory_init(ctx: typer.Context, config: ConfigOption = None) -> None:
    """为已迁移的数据库补种人物和词表。"""
    with _command_errors():
        _run_command(_init_memory(_config(ctx, config)))
        typer.echo("已补齐记忆种子。")


async def _relationship_command(
    config: Config, person: str, action: Literal["show", "explain", "cancel-unfriend"]
) -> None:
    clock = RealClock()
    with clock.no_park("管理关系卡"):
        async with startup.check(config) as conn, conn.transaction():
            if action != "cancel-unfriend":
                await conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            character_id, mode, progress, _ = await startup.character_state(conn, config.character)
            now = progress
            if action == "cancel-unfriend":
                await conn.execute(
                    "SELECT mode FROM public.character_state WHERE character_id = %s FOR UPDATE",
                    (character_id,),
                )
                now, _ = await read_recovery_times(conn, character_id)
                if config.clock.mode == ClockMode.REAL:
                    now = max(now, clock.now())
            tx = ChatTransaction(conn, character_id, config, now, mode)
            matches = await (
                await conn.execute(
                    """
                    SELECT p.person_id, p.display_name
                    FROM public.people p JOIN public.relationships r USING (character_id, person_id)
                    WHERE p.character_id = %s
                      AND (p.person_id::text = %s OR p.npc_key = %s OR p.display_name = %s)
                    LIMIT 2
                    """,
                    (character_id, person, person, person),
                )
            ).fetchall()
            if not matches:
                raise ConfigError("找不到对应的关系卡。")
            if len(matches) > 1:
                raise ConfigError("有多个同名人物，请使用人物 UUID 或 NPC 键。")
            person_id: UUID
            person_id, display_name = matches[0]
            if action == "cancel-unfriend":
                changed = await social.cancel_pending_unfriend(tx, person_id)
                typer.echo("已撤回待执行的删好友。" if changed else "没有可撤回的删好友。")
                return

            card = await social.current_relationship(tx, person_id)
            assert card is not None
            typer.echo(f"{display_name}（{person_id}）  {card.stage.value}")
            typer.echo(
                f"熟悉 {card.familiarity:.2f}  好感 {card.affection:.2f}  "
                f"信任 {card.trust:.2f}/{card.trust_ceiling:.2f}"
            )
            typer.echo(
                f"恋爱资格 {'有' if card.eligible_for_romance else '无'}  "
                f"习惯联系间隔 {card.baseline_contact_hours:g} 小时  "
                f"未豁免沉默 {card.unexcused_silent_hours:g} 小时"
            )
            for name, at in (
                ("上次来信", card.last_inbound_at),
                ("上次送达", card.last_outbound_at),
                ("表达不满", card.dissatisfaction_warned_at),
                ("心理拉黑", card.blocked_at),
                ("待删好友", card.pending_unfriend_at),
                ("撤回删好友", card.unfriend_cancelled_at),
                ("已删好友", card.unfriended_at),
            ):
                if at is not None:
                    typer.echo(f"{name}  {_beijing_time(at)}")
            if action == "explain":
                for line in await social.explain_relationship(tx, person_id):
                    typer.echo(line)


@relationship_commands.command("show")
def relationship_show(ctx: typer.Context, person: str, config: ConfigOption = None) -> None:
    """查看人物关系卡。人物可用 UUID、NPC 键或显示名称。"""
    with _command_errors():
        _run_command(_relationship_command(_config(ctx, config), person, "show"))


@relationship_commands.command("explain")
def relationship_explain(ctx: typer.Context, person: str, config: ConfigOption = None) -> None:
    """按时间查看关系评分、阶段及每项变更的来源。"""
    with _command_errors():
        _run_command(_relationship_command(_config(ctx, config), person, "explain"))


@relationship_commands.command("cancel-unfriend")
def relationship_cancel_unfriend(
    ctx: typer.Context, person: str, config: ConfigOption = None
) -> None:
    """撤回仍在等待执行的删好友。"""
    with _command_errors():
        _run_command(_relationship_command(_config(ctx, config), person, "cancel-unfriend"))


async def _database_timeline(config: Config, cutoff: datetime | None) -> Timeline:
    with RealClock().no_park("读取世界时间线"):
        async with startup.check(config) as conn:
            return await read_timeline(conn, config.character, cutoff)


def _preview_timeline(character: str, cutoff: datetime, seed: int) -> Timeline:
    try:
        pack = load_character(character)
    except CharacterPackError as error:
        raise ConfigError(str(error)) from None
    if cutoff < pack.origin_at:
        raise ConfigError(f"预览时刻不能早于角色起点 {pack.origin_at.isoformat()}。")
    origin = initial_world_state(pack, world_seed=seed, rules_version=WORLD_RULES_VERSION)
    state = advance_world(origin, cutoff, pack=pack).state
    alarm = state.next_alarm
    return timeline_at(
        state,
        pack.voice.display_name,
        cutoff,
        None if alarm is None else (alarm.kind, alarm.at, alarm.effect_key),
    )


def _show_timeline(view: Timeline, *, preview: bool) -> None:
    typer.echo(f"模式：{'离线预览' if preview else '库内记录'}")
    typer.echo(f"角色：{view.display_name}（{view.slug}）")
    typer.echo(f"北京时间截点：{view.cutoff.astimezone(TZ).isoformat(sep=' ')}")
    typer.echo("已生效关键事实")
    for fact in sorted(view.facts, key=lambda item: item.fact_key):
        typer.echo(f"  {fact.fact_key} = {fact.value} · {fact.statement} [{fact.source_event_key}]")
    typer.echo("故事线当前节点")
    for phase in sorted(view.storylines, key=lambda item: item.key):
        typer.echo(f"  {phase.key}/{phase.stage} · {phase.statement}")
    schedules: dict[date, list[str]] = defaultdict(list)
    for block in view.blocks:
        start, end = block.start_at.astimezone(TZ), block.end_at.astimezone(TZ)
        schedules[block.wake_date].append(f"{start:%H:%M}–{end:%H:%M} {block.title}")
    events: dict[date, list[str]] = defaultdict(list)
    for event in view.events:
        at = event.at.astimezone(TZ)
        events[at.date()].append(f"{at:%H:%M} {event.summary}")
    typer.echo("每日日程与事件")
    for day in sorted(schedules.keys() | events.keys()):
        typer.echo(f"  {day} 日程：{'；'.join(schedules.get(day, [])) or '无'}")
        typer.echo(f"  {day} 事件：{'；'.join(events.get(day, [])) or '无'}")
    if view.alarm is None:
        typer.echo("下一个待执行闹钟：无")
    else:
        kind, due, key = view.alarm
        local = due.astimezone(TZ).isoformat(sep=" ")
        typer.echo(f"下一个待执行闹钟：{local} {kind} [{key or kind}]")


@app.command()
def timeline(
    ctx: typer.Context,
    config: ConfigOption = None,
    preview: Annotated[bool, typer.Option(help="离线快进世界后预览")] = False,
    date_text: Annotated[str | None, typer.Option("--date", help="日期或 ISO 日期时间")] = None,
    character: Annotated[str | None, typer.Option(help="离线预览角色 slug")] = None,
    seed: Annotated[int | None, typer.Option(min=1, max=MAX_WORLD_SEED)] = None,
) -> None:
    """核查角色的事实、故事线、日程和待执行闹钟。"""
    with _command_errors():
        cutoff = None if date_text is None else _world_cutoff(date_text)
        if preview:
            if cutoff is None:
                raise ConfigError("--preview 需要提供 --date。")
            if config is not None or ctx.find_root().obj is not None:
                raise ConfigError("--preview 不能与 --config 同时使用。")
            view = _preview_timeline(character or "jiang-haiyi", cutoff, seed or 1)
        else:
            if character is not None or seed is not None:
                raise ConfigError("--character 和 --seed 仅用于 --preview。")
            view = _run_command(_database_timeline(_config(ctx, config), cutoff))
        _show_timeline(view, preview=preview)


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


@app.command()
def mode(
    ctx: typer.Context, mode: Literal["normal", "paused"], config: ConfigOption = None
) -> None:
    """在对应环境切换私聊模式。"""
    with _command_errors():
        asyncio.run(switch_mode(_config(ctx, config), mode))
        typer.echo(f"她的模式：{_MODE_NAMES[mode]}")


async def _run_life(config: Config) -> None:
    life = await start_runtime(config)
    try:
        await life.handle.join()
    finally:
        await life.stop()


@app.command()
def run(ctx: typer.Context, config: ConfigOption = None) -> None:
    """用真实时钟常驻运行私聊生命进程。"""
    with _command_errors():
        settings = _config(ctx, config)
        if settings.environment != Environment.REHEARSAL:
            raise ConfigError(
                "模拟渠道的 run 只接受排练环境，请用 --config config/rehearsal.toml。"
            )
        asyncio.run(_run_life(settings))


def _time_target(current: datetime, command: str) -> datetime:
    relative = fullmatch(r"\+(\d+)([mhd])", command)
    try:
        if relative:
            amount, unit = relative.groups()
            seconds = {"m": 60, "h": 3600, "d": 86400}[unit]
            target = current + timedelta(seconds=int(amount) * seconds)
        else:
            target = datetime.strptime(command, "%Y-%m-%d %H:%M").replace(tzinfo=TZ)
    except (OverflowError, ValueError):
        raise ConfigError(
            "请用 /time +30m、/time +3h、/time +2d 或 /time YYYY-MM-DD HH:MM。"
        ) from None
    if target < current:
        raise ConfigError("目标时刻不能早于当前时间。")
    return target


async def _terminal_line(life: Life, name: str, line: str) -> bool:
    if line == "/quit":
        return False
    if line.startswith("/mode"):
        arg = line.removeprefix("/mode").strip()
        if arg not in ("normal", "paused"):
            raise ConfigError("请用 /mode normal 或 /mode paused。")
        await switch_mode(life.store.config, cast(Mode, arg))
        life.wake()
    elif line.startswith("/time"):
        if not isinstance(life.clock, SimClock):
            raise ConfigError("/time 只在沙盒里可用。")
        target = _time_target(life.clock.now(), line.removeprefix("/time").strip())
        life.submit(TimeJump(target))
        await life.clock.advance_to(target)
    elif line.startswith("/"):
        raise ConfigError("可用命令：/time、/mode、/quit。")
    elif line:
        life.submit(Inbound(name, line, self_account=life.store.config.character))
    return True


def _show_chat_activity(activity: Activity) -> None:
    when = activity.delivered_world_time.astimezone(TZ)
    content = {
        "read": f"已读（至第 {activity.up_to_seq} 条）",
        "unfriend": "删除好友",
    }.get(activity.kind, activity.content)
    display_name = activity.display_name or load_character().voice.display_name
    typer.echo(f"[{when:%m-%d %H:%M}] {display_name}：{content}")


async def _chat(config: Config, name: str, *, fake: bool, speed: float) -> None:
    rng = Rng(config.random.seed)
    terminal = TerminalInput()
    sim: CliSim | None = None

    def channel_factory(clock: Clock) -> CliSim:
        nonlocal sim
        sim = CliSim(config, clock)
        return sim

    def fake_factory(clock: Clock) -> Provider:
        return TerminalFakeProvider(clock, rng, date_rules=config.runtime.promise_dates)

    def show_activity() -> None:
        assert sim is not None
        for activity in sim.drain_activity():
            if activity.channel_conversation_key == name:
                _show_chat_activity(activity)

    try:
        life = await start_runtime(
            config,
            channel_factory=channel_factory,
            provider_factory=fake_factory if fake else None,
        )
        stop_progress = None
        try:
            sampled_at = monotonic()
            while not life.handle.done():
                try:
                    line = await terminal.next_line(0.25)
                except TimeoutError:
                    line = ""
                try:
                    keep_running = line is not None and await _terminal_line(
                        life, name, line.strip()
                    )
                except ConfigError as error:
                    typer.echo(str(error), err=True)
                    keep_running = True
                if isinstance(life.clock, SimClock):
                    now = monotonic()
                    elapsed = timedelta(seconds=(now - sampled_at) * speed)
                    sampled_at = now
                    if keep_running:
                        await life.clock.advance(elapsed)
                    else:
                        stop_progress = life.clock.now() + elapsed
                if not keep_running:
                    break
                show_activity()
        finally:
            try:
                await life.stop(progress_at=stop_progress)
            finally:
                show_activity()
    finally:
        terminal.close()


@app.command()
def chat(
    ctx: typer.Context,
    name: Annotated[str, typer.Option("--as", help="你在私聊里用的名字")],
    fake: Annotated[bool, typer.Option("--fake")] = False,
    speed: Annotated[float, typer.Option()] = 60,
    config: ConfigOption = None,
) -> None:
    """在终端与她私聊，支持从管道读取。"""
    with _command_errors():
        settings = _config(ctx, config)
        if settings.environment not in (Environment.SANDBOX, Environment.REHEARSAL):
            raise ConfigError(
                "chat 只接受沙盒和排练环境，请用 config/sandbox.toml 或 config/rehearsal.toml。"
            )
        if not name.strip() or not isfinite(speed) or speed <= 0:
            raise ConfigError("聊天名称须非空，模拟速度须为有限正数。")
        asyncio.run(
            _chat(
                settings,
                name.strip(),
                fake=fake or settings.clock.mode == ClockMode.SIM,
                speed=speed,
            )
        )


class _BlindScriptOptions(TypedDict, total=False):
    scripts_directory: Path


def _blind_script_options(directory: Path | None) -> _BlindScriptOptions:
    return {} if directory is None else {"scripts_directory": directory}


@app.command()
def blind(
    ctx: typer.Context,
    models: Annotated[str, typer.Option(help="2–26 个候选模型，以逗号分隔")],
    out: Annotated[Path, typer.Option(file_okay=False)],
    scripts: Annotated[str | None, typer.Option(help="脚本 ID，以逗号分隔，省略运行全部")] = None,
    scripts_dir: BlindScriptsDirectoryOption = None,
    allow_spend: Annotated[bool, typer.Option("--allow-spend")] = False,
    config: ConfigOption = None,
) -> None:
    """生成跨天私聊的盲评稿、答案和统计。"""
    with _command_errors():
        if not allow_spend:
            raise ConfigError("此命令会产生模型费用，请显式提供 --allow-spend。")
        script_ids = None if scripts is None else [name.strip() for name in scripts.split(",")]
        _run_command(
            run_blind(
                _config(ctx, config),
                [name.strip() for name in models.split(",")],
                out,
                script_ids=script_ids,
                **_blind_script_options(scripts_dir),
            )
        )
        typer.echo(f"已生成盲评材料：{out}")


@app.command()
def blind_interactive(
    ctx: typer.Context,
    models: Annotated[str, typer.Option(help="2–26 个候选模型，以逗号分隔")],
    out: Annotated[Path, typer.Option(file_okay=False, help="新批次目录，默认位于 var/blind/")],
    peer_model: Annotated[str, typer.Option(help="扮演聊天对方的固定模型")] = DEFAULT_PEER_MODEL,
    scripts: Annotated[
        str | None, typer.Option(help="动态脚本 ID，以逗号分隔，省略运行全部")
    ] = None,
    scripts_dir: BlindScriptsDirectoryOption = None,
    allow_spend: Annotated[bool, typer.Option("--allow-spend")] = False,
    config: ConfigOption = None,
) -> None:
    """按动态双向对话生成盲评稿、答案和统计。"""
    with _command_errors():
        if not allow_spend:
            raise ConfigError("此命令会产生模型费用，请显式提供 --allow-spend。")
        script_ids = None if scripts is None else [name.strip() for name in scripts.split(",")]
        _run_command(
            run_blind_interactive(
                _config(ctx, config),
                [name.strip() for name in models.split(",")],
                out,
                peer_model=peer_model.strip(),
                script_ids=script_ids,
                **_blind_script_options(scripts_dir),
            )
        )
        typer.echo(f"已生成动态盲评材料：{out}")


@app.command()
def blind_group(
    ctx: typer.Context,
    models: Annotated[str, typer.Option(help="2–26 个候选模型，以逗号分隔")],
    out: Annotated[Path, typer.Option(file_okay=False, help="新批次目录，默认位于 var/blind/")],
    member_model: Annotated[
        str, typer.Option(help="扮演所有群友的固定模型")
    ] = DEFAULT_MEMBER_MODEL,
    scripts: Annotated[
        str | None, typer.Option(help="群聊脚本 ID，以逗号分隔，省略运行全部")
    ] = None,
    scripts_dir: BlindScriptsDirectoryOption = None,
    seed: Annotated[int | None, typer.Option(help="覆盖配置中的随机种子")] = None,
    concurrency: Annotated[int | None, typer.Option(min=1, help="独立对话链的并发数")] = None,
    allow_spend: Annotated[bool, typer.Option("--allow-spend")] = False,
    config: ConfigOption = None,
) -> None:
    """按多人群聊时间线生成盲评稿、答案和统计。"""
    with _command_errors():
        if not allow_spend:
            raise ConfigError("此命令会产生模型费用，请显式提供 --allow-spend。")
        script_ids = None if scripts is None else [name.strip() for name in scripts.split(",")]
        _run_command(
            run_blind_group(
                _config(ctx, config),
                [name.strip() for name in models.split(",")],
                out,
                member_model=member_model.strip(),
                script_ids=script_ids,
                seed=seed,
                concurrency=concurrency,
                **_blind_script_options(scripts_dir),
            )
        )
        typer.echo(f"已生成群聊盲评材料：{out}")
