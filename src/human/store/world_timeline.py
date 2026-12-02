"""Read a consistent view of the committed world at a given cutoff."""

from dataclasses import dataclass
from datetime import datetime

from psycopg import AsyncConnection
from psycopg.rows import TupleRow

from human.core.clock import TZ
from human.core.errors import ConfigError, DatabaseNotInitialized
from human.persona.facts import FactEntry, facts_at
from human.store.world import WORLD_ALARM_PRIORITY_SQL, load_world
from human.world.director import WorldEvent
from human.world.fast_forward import WorldState
from human.world.schedule import ScheduleBlock
from human.world.storylines import StorylineState

type TimelineAlarm = tuple[str, datetime, str | None]


@dataclass(frozen=True, slots=True)
class Timeline:
    slug: str
    display_name: str
    cutoff: datetime
    facts: tuple[FactEntry, ...]
    storylines: tuple[StorylineState, ...]
    blocks: tuple[ScheduleBlock, ...]
    events: tuple[WorldEvent, ...]
    alarm: TimelineAlarm | None


def timeline_at(
    state: WorldState,
    display_name: str,
    cutoff: datetime,
    alarm: TimelineAlarm | None,
    *,
    blocks: tuple[ScheduleBlock, ...] | None = None,
) -> Timeline:
    storylines: dict[str, StorylineState] = {}
    for phase in sorted(state.storyline_history, key=lambda phase: phase.started_at):
        if phase.started_at <= cutoff:
            storylines[phase.key] = phase
    return Timeline(
        slug=state.character_slug,
        display_name=display_name,
        cutoff=cutoff,
        facts=tuple(facts_at(state.facts, cutoff, subject="self").values()),
        storylines=tuple(storylines.values()),
        blocks=state.blocks if blocks is None else blocks,
        events=tuple(event for event in state.events if event.at <= cutoff),
        alarm=alarm,
    )


async def read_timeline(
    conn: AsyncConnection[TupleRow], slug: str, cutoff: datetime | None = None
) -> Timeline:
    async with conn.transaction():
        await conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        character = await (
            await conn.execute(
                """
                SELECT c.id, c.display_name,
                       greatest(s.world_committed_at, s.world_progress_at)
                FROM public.characters c
                JOIN public.character_state s ON s.character_id = c.id
                WHERE c.slug = %s
                """,
                (slug,),
            )
        ).fetchone()
        if character is None:
            raise DatabaseNotInitialized("找不到配置角色的时间线。")
        character_id, display_name, progress = character
        if progress is None:
            raise DatabaseNotInitialized("世界尚未初始化，请先运行 humanctl world init。")
        cutoff = cutoff or progress
        if cutoff > progress:
            limit = progress.astimezone(TZ).isoformat()
            raise ConfigError(
                f"该查询时间晚于库内世界已记录的上限 {limit}。查看未来请用 --preview。"
            )
        state = await load_world(conn, character_id)
        blocks = await (
            await conn.execute(
                """
                SELECT data FROM public.schedule_blocks
                WHERE character_id = %s AND NOT provisional AND valid_from <= %s
                  AND (superseded_at IS NULL OR superseded_at > %s)
                ORDER BY start_at
                """,
                (character_id, cutoff, cutoff),
            )
        ).fetchall()
        alarm_row = await (
            await conn.execute(
                f"""
                SELECT kind, due_world_time, dedupe_key
                FROM public.alarms a
                WHERE character_id = %s AND created_world_time <= %s
                  AND (status = 'pending'
                       OR (status = 'fired' AND fired_world_time > %s)
                       OR (status = 'cancelled' AND cancelled_world_time > %s))
                ORDER BY due_world_time, {WORLD_ALARM_PRIORITY_SQL}, created_world_time, alarm_id
                LIMIT 1
                """,
                (character_id, cutoff, cutoff, cutoff),
            )
        ).fetchone()
    alarm = None if alarm_row is None else (alarm_row[0], alarm_row[1], alarm_row[2])
    return timeline_at(
        state,
        display_name,
        cutoff,
        alarm,
        blocks=tuple(ScheduleBlock.model_validate(data) for (data,) in blocks),
    )
