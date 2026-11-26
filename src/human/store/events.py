from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import cast
from uuid import UUID

from psycopg import AsyncConnection
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from human.core.ids import new_id


async def append_event(
    conn: AsyncConnection[TupleRow],
    *,
    character_id: UUID,
    event_type: str,
    world_time: datetime,
    actor: str,
    subjects: Sequence[UUID] = (),
    payload: Mapping[str, object] | None = None,
    trace_id: str | None = None,
    span_id: str | None = None,
    cause_event_id: UUID | None = None,
) -> tuple[int, UUID]:
    """Append an event within the caller's transaction and return (seq, event_id)."""
    if world_time.utcoffset() is None:
        raise ValueError("事件的世界时间必须带时区。")

    event_id = new_id()
    cursor = await conn.execute(
        """
        INSERT INTO public.domain_events (
            event_id, character_id, world_time, event_type, actor, subjects,
            payload, trace_id, span_id, cause_event_id
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING seq
        """,
        (
            event_id,
            character_id,
            world_time,
            str(event_type),
            actor,
            list(subjects),
            Jsonb(dict(payload) if payload is not None else {}),
            trace_id,
            span_id,
            cause_event_id,
        ),
    )
    row = await cursor.fetchone()
    assert row is not None
    return cast(int, row[0]), event_id
