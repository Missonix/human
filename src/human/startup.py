"""Shared read-only checks for commands and future processes."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from uuid import UUID

from psycopg import AsyncConnection, errors
from psycopg.rows import TupleRow

from human.config import Config
from human.core.errors import (
    ClockMismatch,
    DatabaseNotInitialized,
    EnvironmentMismatch,
    QQCredentialMismatch,
    SuperuserNotAllowed,
)
from human.store.db import connect


def validate_identity(config: Config, environment: str, clock_mode: str) -> None:
    if environment != config.environment:
        raise EnvironmentMismatch()
    if clock_mode != config.clock.mode:
        raise ClockMismatch()


def validate_qq_credentials(config: Config) -> None:
    qq = config.channels.qq
    if not qq.enabled:
        return
    if qq.credential_dir is None:
        raise QQCredentialMismatch()
    try:
        marker = (qq.credential_dir / "human-environment").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        raise QQCredentialMismatch() from None
    if marker != config.environment:
        raise QQCredentialMismatch()


async def read_instance_identity(conn: AsyncConnection[TupleRow]) -> tuple[str, str] | None:
    try:
        row = await (
            await conn.execute(
                "SELECT environment, clock_mode FROM public.instance_identity WHERE singleton"
            )
        ).fetchone()
    except (errors.UndefinedTable, errors.UndefinedColumn):
        return None
    if row is None:
        return None
    environment, clock_mode = row
    return environment, clock_mode


@asynccontextmanager
async def check(config: Config) -> AsyncIterator[AsyncConnection[TupleRow]]:
    """Open and verify a connection before giving it to a caller."""
    async with connect(config) as conn:
        superuser = await (
            await conn.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM pg_catalog.pg_roles
                    WHERE rolsuper AND rolname IN (session_user, current_user)
                )
                """
            )
        ).fetchone()
        if superuser and superuser[0]:
            raise SuperuserNotAllowed()
        identity = await read_instance_identity(conn)
        if identity is None:
            raise DatabaseNotInitialized()
        validate_identity(config, identity[0], identity[1])
        validate_qq_credentials(config)
        yield conn


async def character_state(
    conn: AsyncConnection[TupleRow], slug: str
) -> tuple[UUID, str, datetime, datetime | None]:
    try:
        row = await (
            await conn.execute(
                """
                SELECT c.id, s.mode, s.life_progress_at, s.last_heartbeat_at
                FROM public.characters AS c
                JOIN public.character_state AS s ON s.character_id = c.id
                WHERE c.slug = %s
                """,
                (slug,),
            )
        ).fetchone()
    except errors.UndefinedTable:
        raise DatabaseNotInitialized() from None
    if row is None:
        raise DatabaseNotInitialized("找不到配置角色的状态。请核对角色 slug 和数据库初始化结果。")
    character_id, mode, life_progress, heartbeat = row
    return character_id, mode, life_progress, heartbeat
