import hashlib
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from psycopg import AsyncConnection, Error
from psycopg.pq import TransactionStatus
from psycopg.rows import TupleRow

from human.core.errors import MigrationError

_MIGRATION_FILENAME = re.compile(r"([0-9]{4})_.+\.sql")
_MIGRATION_LOCK = 0x48554D414E4D4947  # HUMANMIG

type MigrationHook = Callable[[AsyncConnection[TupleRow], int], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class _Migration:
    version: int
    name: str
    checksum: str
    script: str


def _load_migrations(directory: Path | None) -> dict[int, _Migration]:
    source = directory if directory is not None else files("human").joinpath("store", "migrations")
    migrations: dict[int, _Migration] = {}
    try:
        for file in sorted(source.iterdir(), key=lambda file: file.name):
            if not file.is_file() or not file.name.endswith(".sql"):
                continue
            match = _MIGRATION_FILENAME.fullmatch(file.name)
            if match is None:
                raise MigrationError(f"迁移文件 {file.name} 的命名应为 NNNN_名字.sql。")
            version = int(match[1])
            if version in migrations:
                raise MigrationError(f"迁移编号 {version:04d} 重复，请检查迁移文件名。")
            content = file.read_bytes()
            migrations[version] = _Migration(
                version, file.name, hashlib.sha256(content).hexdigest(), content.decode("utf-8")
            )
    except (OSError, UnicodeError):
        raise MigrationError("无法读取迁移文件，请检查安装包和 SQL 文件编码。") from None
    if not migrations:
        raise MigrationError("没有找到迁移文件，请检查安装包或迁移目录。")
    return migrations


async def _applied_migrations(conn: AsyncConnection[TupleRow]) -> dict[int, tuple[str, str]]:
    exists = await conn.execute("SELECT to_regclass('public.schema_migrations') IS NOT NULL")
    row = await exists.fetchone()
    if row is None or not row[0]:
        return {}

    cursor = await conn.execute("SELECT version, name, checksum FROM public.schema_migrations")
    return {version: (name, checksum) for version, name, checksum in await cursor.fetchall()}


def _pending_migrations(
    migrations: dict[int, _Migration], applied: dict[int, tuple[str, str]]
) -> list[_Migration]:
    for version, (name, checksum) in applied.items():
        migration = migrations.get(version)
        if migration is None:
            raise MigrationError(f"缺少已执行的迁移 {name}，请恢复对应文件后重试。")
        if migration.name != name or migration.checksum != checksum:
            raise MigrationError(f"已执行的迁移 {name} 校验和或文件名不符，请恢复原文件后重试。")
    pending = [migration for version, migration in migrations.items() if version not in applied]
    last_applied = max(applied, default=0)
    if pending and pending[0].version < last_applied:
        raise MigrationError(
            f"待执行的迁移 {pending[0].name} 早于已执行的编号 {last_applied:04d}。"
            "请改用新编号再执行。"
        )
    return pending


async def migration_status(
    conn: AsyncConnection[TupleRow], *, directory: Path | None = None
) -> tuple[int, int]:
    """Return (applied, total) without making any database changes."""
    migrations = _load_migrations(directory)
    applied = await _applied_migrations(conn)
    pending = _pending_migrations(migrations, applied)
    return len(migrations) - len(pending), len(migrations)


async def migrate(
    conn: AsyncConnection[TupleRow],
    *,
    directory: Path | None = None,
    on_applied: MigrationHook | None = None,
) -> tuple[int, ...]:
    """Apply each pending file and its optional hook in one transaction."""
    if not conn.autocommit or conn.info.transaction_status != TransactionStatus.IDLE:
        raise MigrationError("迁移需要处于空闲状态的自动提交连接，请在事务外运行迁移。")

    migrations = _load_migrations(directory)
    try:
        await conn.execute("SELECT pg_catalog.pg_advisory_lock(%s)", (_MIGRATION_LOCK,))
        try:
            return await _apply_pending(conn, migrations, on_applied)
        finally:
            await conn.execute("SELECT pg_catalog.pg_advisory_unlock(%s)", (_MIGRATION_LOCK,))
    except Error as exc:
        raise _migration_error("持有迁移锁", exc) from None


async def initialize_schema(
    conn: AsyncConnection[TupleRow], *, directory: Path | None = None
) -> None:
    """Run migrations inside the caller's database initialization transaction."""
    if not conn.autocommit or conn.info.transaction_status != TransactionStatus.INTRANS:
        raise MigrationError("初始化迁移需要调用方先开启事务。")

    migrations = _load_migrations(directory)
    try:
        await conn.execute("SELECT pg_catalog.pg_advisory_xact_lock(%s)", (_MIGRATION_LOCK,))
    except Error as exc:
        raise _migration_error("取得迁移锁", exc) from None
    await _apply_pending(conn, migrations)


async def _apply_pending(
    conn: AsyncConnection[TupleRow],
    migrations: dict[int, _Migration],
    on_applied: MigrationHook | None = None,
) -> tuple[int, ...]:
    current = "准备迁移记录表"
    try:
        applied = await _applied_migrations(conn)
        pending = _pending_migrations(migrations, applied)
        if pending:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS public.schema_migrations (
                    version integer PRIMARY KEY,
                    name text NOT NULL,
                    checksum text NOT NULL,
                    applied_at timestamptz NOT NULL DEFAULT now()
                )
                """
            )
        for migration in pending:
            current = f"执行迁移 {migration.name}"
            # With an outer initialization transaction, these contexts are savepoints.
            async with conn.transaction():
                await conn.execute(migration.script, prepare=False)
                await conn.execute(
                    "INSERT INTO public.schema_migrations (version, name, checksum) "
                    "VALUES (%s, %s, %s)",
                    (migration.version, migration.name, migration.checksum),
                )
                if on_applied is not None:
                    await on_applied(conn, migration.version)
    except Error as exc:
        raise _migration_error(current, exc) from None
    return tuple(migration.version for migration in pending)


def _migration_error(action: str, error: Error) -> MigrationError:
    sqlstate = error.sqlstate or "无"
    return MigrationError(
        f"{action}时数据库报错（SQLSTATE {sqlstate}），请检查迁移文件和数据库状态。"
    )
