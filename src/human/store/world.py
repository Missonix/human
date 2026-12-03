"""Committed world state, alarm dispatch and the durable world job lifecycle."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, time
from typing import Any, Literal, cast
from uuid import UUID, uuid5

from psycopg import AsyncConnection
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb
from pydantic import BaseModel, TypeAdapter, ValidationError

from human.body import BodyState, describe_body, project_body
from human.config import SocialConfig
from human.core.clock import TZ
from human.core.errors import ConfigError
from human.core.ids import new_id
from human.memory.models import AudiencePolicy, ScheduledMemory, TargetScene
from human.memory.privacy import PUBLIC_AUDIENCE, SELF_AUDIENCE, UNKNOWN_AUDIENCE, schedule_view
from human.persona import CharacterPack, FactEntry, facts_at, render_world_context
from human.persona.pack import NpcSpec
from human.store.events import append_event
from human.store.memory_seed import seed_memory
from human.store.social import (
    StoreSocialContext,
    apply_event_mood,
    apply_npc_interaction,
    seed_mood,
)
from human.store.world_commitments import backfill_anchors, render_block_anchors, sync_block_summary
from human.world.calendar import local_at
from human.world.director import WorldEvent
from human.world.fast_forward import (
    WORLD_RULES_VERSION,
    AdvanceResult,
    WorldAlarm,
    WorldState,
    advance_world,
    initial_world_state,
    reconcile_intentions,
)
from human.world.schedule import PlannedIntention, ScheduleBlock, active_block
from human.world.storylines import StorylineState
from human.world.weather import Weather, fallback_weather

type Connection = AsyncConnection[TupleRow]
type JobKind = Literal["schedule", "elaborate_block", "block_summary", "browse"]

WORLD_ALARM_KINDS = (
    "block_end",
    "plan_day",
    "block_start",
    "calendar",
    "storyline_milestone",
    "illness_end",
    "intention",
    "director",
    "browse",
)
WORLD_ALARM_PRIORITY_SQL = """
    CASE a.kind WHEN 'block_end' THEN 0 WHEN 'plan_day' THEN 1
        WHEN 'block_start' THEN 2 WHEN 'director' THEN 4 WHEN 'browse' THEN 5 ELSE 3 END
"""
_BLOCKS = TypeAdapter(tuple[ScheduleBlock, ...])
SCHEDULE_PRIVACY_VERSION = 1
_PHONE_CONTEXT = {
    "unavailable": "这会儿顾不上看手机。",
    "brief": "这会儿只能抽空看一眼手机。",
    "normal": "这会儿能看看手机。",
    "free": "这会儿有空看手机。",
}


@dataclass(frozen=True, slots=True)
class ActiveBlock:
    block_id: UUID
    block: ScheduleBlock
    detail_status: str
    detail_text: str | None
    provisional: bool = False
    audience: AudiencePolicy = SELF_AUDIENCE
    redacted: bool = False


@dataclass(frozen=True, slots=True)
class WorldJob:
    job_id: UUID
    kind: JobKind
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _Alarm:
    id: UUID
    kind: str
    due: datetime
    key: str
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _PromptFacts:
    character_slug: str
    world_progress_at: datetime
    facts: tuple[FactEntry, ...]


def _json(model: BaseModel) -> Jsonb:
    return Jsonb(model.model_dump(mode="json"))


async def world_progress(conn: Connection, character_id: UUID) -> datetime | None:
    row = await (
        await conn.execute(
            "SELECT world_progress_at FROM public.character_state WHERE character_id = %s",
            (character_id,),
        )
    ).fetchone()
    return cast(datetime | None, row[0]) if row is not None else None


async def _record_world_commit(conn: Connection, character_id: UUID, now: datetime) -> None:
    await conn.execute(
        """
        UPDATE public.character_state
        SET world_committed_at = greatest(world_committed_at, %s)
        WHERE character_id = %s
        """,
        (now, character_id),
    )


async def check_world_version(
    conn: Connection, character_id: UUID, pack: CharacterPack, now: datetime
) -> bool:
    row = await (
        await conn.execute(
            """
            SELECT world_rules_version, world_data_version FROM public.character_state
            WHERE character_id = %s AND world_state_at IS NOT NULL
            """,
            (character_id,),
        )
    ).fetchone()
    if row is None:
        return False
    if row == (WORLD_RULES_VERSION, pack.data_version):
        return True
    key = f"version_mismatch:{row[0]}:{row[1]}:{WORLD_RULES_VERSION}:{pack.data_version}"
    if await _record_effect(conn, character_id, key, now):
        await append_event(
            conn,
            character_id=character_id,
            event_type="world.version_mismatch",
            world_time=now,
            actor="life",
            payload={
                "stored_rules_version": row[0],
                "stored_data_version": row[1],
                "rules_version": WORLD_RULES_VERSION,
                "data_version": pack.data_version,
            },
        )
    return False


async def load_world(conn: Connection, character_id: UUID) -> WorldState:
    row = await (
        await conn.execute(
            """
            SELECT c.slug, s.world_seed, s.world_rules_version, s.world_data_version,
                   s.world_state_at,
                   (SELECT b.data FROM public.body_states b
                    WHERE b.character_id = c.id ORDER BY b.effective_at DESC LIMIT 1),
                   (SELECT jsonb_agg(l.data ORDER BY l.effective_at, l.storyline_key)
                    FROM public.world_storylines l WHERE l.character_id = c.id),
                   (SELECT jsonb_agg(n.data ORDER BY n.npc_key)
                    FROM public.world_npcs n WHERE n.character_id = c.id),
                   (SELECT jsonb_agg(f.data ORDER BY f.effective_from, f.subject, f.fact_key)
                    FROM public.character_facts f WHERE f.character_id = c.id),
                   (SELECT jsonb_agg(b.data ORDER BY b.start_at)
                    FROM public.schedule_blocks b
                    WHERE b.character_id = c.id AND NOT b.provisional AND b.superseded_at IS NULL),
                   (SELECT jsonb_agg(p.data ORDER BY p.confirmed_at, p.intention_key)
                    FROM public.planned_intentions p WHERE p.character_id = c.id),
                   (SELECT jsonb_agg(e.data ORDER BY e.effective_at, e.effect_key)
                    FROM public.world_events e WHERE e.character_id = c.id),
                   (SELECT jsonb_agg(d.weather ORDER BY d.wake_date)
                    FROM public.world_days d WHERE d.character_id = c.id AND d.weather IS NOT NULL),
                   (SELECT jsonb_build_object(
                              'kind', a.kind, 'at', a.due_world_time, 'effect_key', a.dedupe_key
                           )
                    FROM public.alarms a
                    WHERE a.character_id = c.id AND a.status = 'pending'
                      AND a.payload->>'core' = 'true'
                    ORDER BY a.due_world_time LIMIT 1)
            FROM public.character_state s JOIN public.characters c ON c.id = s.character_id
            WHERE c.id = %s AND s.world_state_at IS NOT NULL
            """,
            (character_id,),
        )
    ).fetchone()
    if row is None:
        raise ConfigError("世界尚未初始化，请先运行 humanctl world init。")
    history = tuple(StorylineState.model_validate(item) for item in row[6] or ())
    storylines = {phase.key: phase for phase in history}
    return WorldState(
        character_slug=row[0],
        world_seed=row[1],
        rules_version=row[2],
        data_version=row[3],
        world_progress_at=row[4],
        body=BodyState.model_validate(row[5]),
        storylines=tuple(storylines.values()),
        storyline_history=history,
        npcs=tuple(NpcSpec.model_validate(item) for item in row[7] or ()),
        facts=tuple(FactEntry.model_validate(item) for item in row[8] or ()),
        blocks=tuple(ScheduleBlock.model_validate(item) for item in row[9] or ()),
        planned_intentions=tuple(PlannedIntention.model_validate(item) for item in row[10] or ()),
        events=tuple(WorldEvent.model_validate(item) for item in row[11] or ()),
        weather_days=tuple(Weather.model_validate(item) for item in row[12] or ()),
        next_alarm=WorldAlarm.model_validate(row[13]) if row[13] is not None else None,
    )


async def self_facts_at(
    conn: Connection, character_id: UUID, now: datetime
) -> Mapping[str, FactEntry]:
    rows = await (
        await conn.execute(
            """
            SELECT data FROM public.character_facts
            WHERE character_id = %s AND subject = 'self' AND effective_from <= %s
              AND (effective_until IS NULL OR effective_until > %s)
            """,
            (character_id, now, now),
        )
    ).fetchall()
    return facts_at((FactEntry.model_validate(value) for (value,) in rows), now, subject="self")


async def self_facts_at_delivery(
    conn: Connection, character_id: UUID, pack: CharacterPack, now: datetime
) -> Mapping[str, FactEntry]:
    """Project over a crossed fact boundary while Life awaits the channel receipt."""
    row = await (
        await conn.execute(
            "SELECT world_state_at FROM public.character_state WHERE character_id = %s",
            (character_id,),
        )
    ).fetchone()
    if (
        row is not None
        and row[0] is not None
        and any(row[0] < transition.effective_from <= now for transition in pack.facts.transitions)
    ):
        state = await load_world(conn, character_id)
        projected = advance_world(state, now, pack=pack).state
        return facts_at(projected.facts, now, subject="self")
    return await self_facts_at(conn, character_id, now)


async def active_schedule_block(
    conn: Connection, character_id: UUID, now: datetime
) -> ActiveBlock | None:
    from human.store.chat import audience_from_row

    row = await (
        await conn.execute(
            """
            SELECT block_id, data, detail_status, detail_text, provisional,
                   visibility_scope, source_scene, audience_person_ids
            FROM public.schedule_blocks
            WHERE character_id = %s AND start_at <= %s AND end_at > %s AND superseded_at IS NULL
            ORDER BY start_at DESC LIMIT 1
            """,
            (character_id, now, now),
        )
    ).fetchone()
    if row is None:
        return None
    block = active_block((ScheduleBlock.model_validate(row[1]),), now)
    assert block is not None
    return ActiveBlock(row[0], block, row[2], row[3], row[4], audience_from_row(*row[5:]))


def schedule_block_view(
    active: ActiveBlock, scene: TargetScene, members: frozenset[UUID] | None
) -> ActiveBlock:
    block = active.block
    original = ScheduledMemory(active.audience, block.title, block.location)
    visible = schedule_view(original, scene, members)
    if visible is original:
        return active
    return replace(
        active,
        block=block.model_copy(
            update={"title": visible.title, "location": "", "location_changes": ()}
        ),
        detail_text=None,
        audience=visible.audience,
        redacted=True,
    )


async def _weather_at(
    conn: Connection, character_id: UUID, pack: CharacterPack, now: datetime
) -> Weather:
    day = now.astimezone(TZ).date()
    row = await (
        await conn.execute(
            "SELECT weather FROM public.world_days WHERE character_id = %s AND wake_date = %s",
            (character_id, day),
        )
    ).fetchone()
    if row is not None and row[0] is not None:
        return Weather.model_validate(row[0])
    return fallback_weather(pack.location, day)


async def _project_body_at(
    conn: Connection,
    character_id: UUID,
    now: datetime,
    block: ActiveBlock | None,
    weather: Weather,
) -> BodyState:
    if block is not None and block.provisional:
        block = None
    row = await (
        await conn.execute(
            """
            SELECT data FROM public.body_states
            WHERE character_id = %s AND effective_at <= %s ORDER BY effective_at DESC LIMIT 1
            """,
            (character_id, now),
        )
    ).fetchone()
    if row is None:
        earliest = await (
            await conn.execute(
                "SELECT min(effective_at) FROM public.body_states WHERE character_id = %s",
                (character_id,),
            )
        ).fetchone()
        if earliest is not None and earliest[0] is not None:
            raise ConfigError(f"查询时间早于已保存的最早身体状态 {earliest[0].isoformat()}。")
        raise ConfigError("世界尚未初始化，请先运行 humanctl world init。")
    return project_body(
        BodyState.model_validate(row[0]),
        now,
        temperature_c=weather.temperature_c,
        precipitation_mm=weather.precipitation_mm,
        outdoors=block is not None and block.block.outdoors,
        sleeping=block is not None and block.block.kind == "sleep",
    )


async def body_at(
    conn: Connection, character_id: UUID, pack: CharacterPack, now: datetime
) -> BodyState:
    block = await active_schedule_block(conn, character_id, now)
    weather = await _weather_at(conn, character_id, pack, now)
    return await _project_body_at(conn, character_id, now, block, weather)


async def chat_world_context(
    conn: Connection,
    character_id: UUID,
    pack: CharacterPack,
    now: datetime,
    *,
    active: ActiveBlock | None = None,
    scene: TargetScene | None = None,
    members: frozenset[UUID] | None = None,
    restricted: list[tuple[str, AudiencePolicy]] | None = None,
) -> str:
    block = active or await active_schedule_block(conn, character_id, now)
    if block is not None and active is None and scene is not None:
        block = schedule_block_view(block, scene, members)
    weather = await _weather_at(conn, character_id, pack, now)
    body = await _project_body_at(conn, character_id, now, block, weather)
    facts = await self_facts_at(conn, character_id, now)
    snapshot = _PromptFacts(pack.voice.slug, now, tuple(facts.values()))
    near = [render_world_context(pack, snapshot)]
    phases = await (
        await conn.execute(
            """
            SELECT DISTINCT ON (storyline_key) data->>'statement'
            FROM public.world_storylines WHERE character_id = %s AND effective_at <= %s
            ORDER BY storyline_key, effective_at DESC
            """,
            (character_id, now),
        )
    ).fetchall()
    near.extend(statement for (statement,) in phases)
    if block is not None and not block.provisional:
        if block.redacted:
            near.append("这会儿有点私事在忙。")
        else:
            anchors = await render_block_anchors(
                conn,
                character_id,
                block.block_id,
                at=now,
                scene=scene,
                members=members,
                restricted=restricted,
            )
            block_text: tuple[str | None, ...]
            if anchors:
                near.append(f"这段活动是{block.block.title}。这段时间自己确认过的状态：{anchors}。")
                block_text = (block.block.title,)
            else:
                near.append(f"这会儿在{block.block.location}，{block.block.title}。")
                if block.detail_text:
                    near.append(block.detail_text)
                block_text = (block.block.title, block.block.location, block.detail_text)
            if restricted is not None and not block.audience.is_general:
                restricted.extend((text, block.audience) for text in block_text if text)
        near.append(_PHONE_CONTEXT[block.block.phone_availability])
    near.append(describe_body(body, now))
    near.append(
        f"今天{pack.location.city}气温 {weather.temperature_c:g}°C，"
        f"降水 {weather.precipitation_mm:g} 毫米。"
    )
    recent_browse = await (
        await conn.execute(
            """
            SELECT summary FROM public.world_events
            WHERE character_id = %s AND source = 'browse' AND effective_at <= %s
            ORDER BY effective_at DESC LIMIT 1
            """,
            (character_id, now),
        )
    ).fetchone()
    if recent_browse is not None:
        near.append(f"刷手机时看到：{recent_browse[0]}")
    return "\n".join(near)


async def _record_effect(conn: Connection, character_id: UUID, key: str, at: datetime) -> bool:
    result = await conn.execute(
        """
        INSERT INTO public.world_effects (character_id, effect_key, applied_world_time)
        VALUES (%s, %s, %s) ON CONFLICT DO NOTHING
        """,
        (character_id, key, at),
    )
    return result.rowcount == 1


async def record_world_events(
    conn: Connection,
    character_id: UUID,
    events: Sequence[WorldEvent],
    *,
    publish: bool,
    social_config: SocialConfig | None = None,
    applied_at: datetime | None = None,
) -> None:
    from human.store.memory_jobs import record_episode_source

    if not events:
        return
    await conn.execute(
        "SELECT mode FROM public.character_state WHERE character_id = %s FOR UPDATE",
        (character_id,),
    )
    social_config = social_config or SocialConfig()
    for event in events:
        if not await _record_effect(conn, character_id, event.effect_key, event.at):
            continue
        await conn.execute(
            """
            INSERT INTO public.world_events
                (character_id, effect_key, effective_at, source, summary, data)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (character_id, event.effect_key, event.at, event.source, event.summary, _json(event)),
        )
        social = StoreSocialContext(conn, character_id, social_config, applied_at or event.at)
        if event.valence != "neutral":
            await apply_event_mood(social, event, SELF_AUDIENCE)
        if event.npc_key is not None and event.relationship_signal is not None:
            npc = await (
                await conn.execute(
                    "SELECT person_id FROM public.people WHERE character_id = %s AND npc_key = %s",
                    (character_id, event.npc_key),
                )
            ).fetchone()
            if npc is not None:
                signal = event.relationship_signal
                await apply_npc_interaction(
                    social,
                    npc[0],
                    signal.kind,
                    "world_event",
                    uuid5(character_id, f"world:{event.effect_key}"),
                    social.now,
                    event_time=event.at,
                    romantic_intent=signal.romantic_intent,
                    reason=signal.reason or event.summary,
                )
        if event.source in ("calendar", "storyline_milestone", "director", "browse"):
            await record_episode_source(
                conn,
                character_id,
                effect_key=f"world:{event.effect_key}",
                text=event.summary,
                occurred_at=event.at,
                audience=SELF_AUDIENCE,
                now=event.at,
            )
        if publish:
            await append_event(
                conn,
                character_id=character_id,
                event_type=f"world.{event.source}_event",
                world_time=event.at,
                actor="life",
                payload=event.model_dump(mode="json"),
            )


async def _store_days(
    conn: Connection,
    character_id: UUID,
    blocks: Sequence[ScheduleBlock],
    weather: Sequence[Weather],
    source: str,
) -> None:
    starts: dict[date, datetime] = {}
    for block in blocks:
        starts.setdefault(block.wake_date, block.start_at)
    weather_by_day = {item.day: _json(item) for item in weather}
    async with conn.cursor() as cursor:
        await cursor.executemany(
            """
            INSERT INTO public.world_days
                (character_id, wake_date, planned_world_time, weather, schedule_source)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (character_id, wake_date) DO UPDATE SET
                planned_world_time = coalesce(
                    world_days.planned_world_time, EXCLUDED.planned_world_time
                ),
                weather = coalesce(EXCLUDED.weather, world_days.weather),
                schedule_source = coalesce(world_days.schedule_source, EXCLUDED.schedule_source)
            """,
            [
                (
                    character_id,
                    day,
                    starts.get(day),
                    weather_by_day.get(day),
                    source if day in starts else None,
                )
                for day in sorted(starts.keys() | weather_by_day.keys())
            ],
        )


async def _store_blocks(
    conn: Connection,
    character_id: UUID,
    blocks: Sequence[ScheduleBlock],
    *,
    published_at: datetime | None,
    provisional: bool = False,
) -> None:
    from human.store.chat import audience_from_row, audience_values

    first_start: dict[date, datetime] = {}
    for block in blocks:
        first_start.setdefault(block.wake_date, block.start_at)
    keys = {block.intention_key for block in blocks if block.intention_key is not None}
    policies: dict[str, AudiencePolicy] = {}
    if keys:
        rows = await (
            await conn.execute(
                """
                SELECT intention_key, visibility_scope, source_scene, audience_person_ids
                FROM public.planned_intentions
                WHERE character_id = %s AND intention_key = ANY(%s)
                """,
                (character_id, sorted(keys)),
            )
        ).fetchall()
        policies = {key: audience_from_row(scope, scene, ids) for key, scope, scene, ids in rows}
    async with conn.cursor() as cursor:
        await cursor.executemany(
            """
            INSERT INTO public.schedule_blocks
                (block_id, character_id, block_key, wake_date, start_at, end_at, data,
                 valid_from, provisional, visibility_scope, source_scene, audience_person_ids)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            [
                (
                    new_id(),
                    character_id,
                    b.key,
                    b.wake_date,
                    b.start_at,
                    b.end_at,
                    _json(b),
                    first_start[b.wake_date] if published_at is None else published_at,
                    provisional,
                    *audience_values(
                        policies.get(b.intention_key or "", UNKNOWN_AUDIENCE)
                        if b.kind == "intention"
                        else SELF_AUDIENCE
                    ),
                )
                for b in blocks
            ],
        )


async def _store_state(
    conn: Connection,
    character_id: UUID,
    state: WorldState,
    *,
    previous: WorldState | None = None,
    source: str,
    now: datetime,
    social_config: SocialConfig | None = None,
) -> None:
    old_blocks = {} if previous is None else {block.key: block for block in previous.blocks}
    new_blocks = {block.key: block for block in state.blocks}
    replaced = [
        key
        for key, block in old_blocks.items()
        if key not in new_blocks or block != new_blocks[key]
    ]
    if replaced:
        await conn.execute(
            """
            UPDATE public.alarms SET status = 'cancelled', cancelled_world_time = %s,
                                     cancelled_reason = 'world_replanned'
            WHERE character_id = %s AND status = 'pending'
              AND (
                  payload->>'block_key' = ANY(%s)
                  OR substr(dedupe_key, length('block_end:') + 1) = ANY(%s)
                  AND kind = 'block_end'
              )
            """,
            (now, character_id, replaced, replaced),
        )
        await conn.execute(
            """
            UPDATE public.schedule_blocks SET superseded_at = %s
            WHERE character_id = %s AND block_key = ANY(%s) AND superseded_at IS NULL
              AND NOT provisional
            """,
            (now, character_id, replaced),
        )

    changed_blocks = [b for b in state.blocks if old_blocks.get(b.key) != b]
    old_weather = {} if previous is None else {item.day: item for item in previous.weather_days}
    await _store_days(
        conn,
        character_id,
        changed_blocks,
        [item for item in state.weather_days if old_weather.get(item.day) != item],
        source,
    )
    await _store_blocks(
        conn, character_id, changed_blocks, published_at=None if previous is None else now
    )
    await conn.execute(
        """
        INSERT INTO public.body_states (character_id, effective_at, data) VALUES (%s, %s, %s)
        ON CONFLICT (character_id, effective_at) DO UPDATE SET data = EXCLUDED.data
        """,
        (character_id, state.world_progress_at, _json(state.body)),
    )

    old_facts = set() if previous is None else set(previous.facts)
    old_phases = set() if previous is None else set(previous.storyline_history)
    old_intents = set() if previous is None else set(previous.planned_intentions)
    async with conn.cursor() as cursor:
        await cursor.executemany(
            """
            INSERT INTO public.character_facts (
                character_id, subject, fact_key, effective_from, effective_until,
                source_event_key, data
            ) VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (character_id, subject, fact_key, effective_from) DO UPDATE
                SET effective_until = EXCLUDED.effective_until, data = EXCLUDED.data
            """,
            [
                (
                    character_id,
                    f.subject,
                    f.fact_key,
                    f.effective_from,
                    f.effective_until,
                    f.source_event_key,
                    _json(f),
                )
                for f in state.facts
                if f not in old_facts
            ],
        )
        await cursor.executemany(
            """
            INSERT INTO public.world_storylines
                (character_id, storyline_key, effective_at, effect_key, data)
            VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING
            """,
            [
                (character_id, phase.key, phase.started_at, phase.effect_key, _json(phase))
                for phase in state.storyline_history
                if phase not in old_phases
            ],
        )
        await cursor.executemany(
            """
            UPDATE public.planned_intentions SET data = %s, status = %s
            WHERE character_id = %s AND intention_key = %s
            """,
            [
                (_json(i), i.status, character_id, i.key)
                for i in state.planned_intentions
                if i not in old_intents
            ],
        )
    old_events = set() if previous is None else {event.effect_key for event in previous.events}
    await record_world_events(
        conn,
        character_id,
        [e for e in state.events if e.effect_key not in old_events],
        publish=previous is not None,
        social_config=social_config,
        applied_at=now if previous is not None else None,
    )
    await conn.execute(
        """
        UPDATE public.character_state
        SET world_state_at = %s, world_committed_at = greatest(world_committed_at, %s)
        WHERE character_id = %s
        """,
        (state.world_progress_at, now, character_id),
    )


async def _add_alarm(
    conn: Connection,
    character_id: UUID,
    kind: str,
    key: str,
    due: datetime,
    now: datetime,
    payload: Mapping[str, object],
) -> None:
    await conn.execute(
        """
        INSERT INTO public.alarms (
            alarm_id, character_id, kind, due_world_time, dedupe_key, created_world_time, payload
        )
        SELECT %s, %s, %s, %s, %s, %s, %s
        WHERE NOT EXISTS (
            SELECT 1 FROM public.world_effects WHERE character_id = %s AND effect_key = %s
        )
        ON CONFLICT (character_id, dedupe_key) WHERE status = 'pending' AND dedupe_key IS NOT NULL
        DO UPDATE SET payload = (
            EXCLUDED.payload || alarms.payload
            || CASE WHEN EXCLUDED.payload ? 'core' THEN '{"core": true}'::jsonb ELSE '{}'::jsonb END
        )
        """,
        (new_id(), character_id, kind, due, key, now, Jsonb(dict(payload)), character_id, key),
    )


async def _add_core_alarm(
    conn: Connection, character_id: UUID, alarm: WorldAlarm | None, now: datetime
) -> None:
    if alarm is not None:
        await _add_alarm(
            conn, character_id, alarm.kind, alarm.effect_key, alarm.at, now, {"core": True}
        )


async def seed_world(
    conn: Connection,
    character_id: UUID,
    advance: AdvanceResult,
    pack: CharacterPack,
    *,
    social_config: SocialConfig | None = None,
) -> None:
    state = advance.state
    at = state.world_progress_at
    async with conn.cursor() as cursor:
        await cursor.executemany(
            """
            INSERT INTO public.world_npcs (character_id, npc_key, data)
            VALUES (%s, %s, %s) ON CONFLICT DO NOTHING
            """,
            [(character_id, npc.key, _json(npc)) for npc in state.npcs],
        )
        await cursor.executemany(
            """
            INSERT INTO public.body_states (character_id, effective_at, data) VALUES (%s, %s, %s)
            ON CONFLICT (character_id, effective_at) DO NOTHING
            """,
            [
                (character_id, effective_at, _json(body))
                for effective_at, body in advance.body_history
                if effective_at < at
            ],
        )
    await seed_memory(conn, character_id, pack, social_config=social_config)
    await seed_mood(conn, character_id, pack.origin_at)
    await _store_state(
        conn, character_id, state, source="offline", now=at, social_config=social_config
    )
    await conn.execute(
        """
        UPDATE public.character_state
        SET world_seed = %s, world_rules_version = %s, world_data_version = %s,
            world_progress_at = %s
        WHERE character_id = %s
        """,
        (state.world_seed, state.rules_version, state.data_version, at, character_id),
    )
    created = advance.body_history[0][0]
    rows = []
    for alarm in advance.alarms:
        rows.append(
            (
                new_id(),
                character_id,
                alarm.kind,
                alarm.at,
                alarm.effect_key,
                created,
                alarm.at,
            )
        )
        await _record_effect(conn, character_id, alarm.effect_key, alarm.at)
        created = alarm.at
    async with conn.cursor() as cursor:
        await cursor.executemany(
            """
            INSERT INTO public.alarms (
                alarm_id, character_id, kind, due_world_time, dedupe_key, created_world_time,
                fired_world_time, status
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, 'fired')
            """,
            rows,
        )
    await _add_core_alarm(conn, character_id, state.next_alarm, created)


async def initialize_world(
    conn: Connection,
    character_id: UUID,
    pack: CharacterPack,
    seed: int,
    *,
    social_config: SocialConfig | None = None,
) -> bool:
    row = await (
        await conn.execute(
            """
            SELECT life_progress_at, world_progress_at FROM public.character_state
            WHERE character_id = %s FOR UPDATE
            """,
            (character_id,),
        )
    ).fetchone()
    if row is None:
        raise ConfigError("数据库没有可初始化的角色。")
    if row[1] is not None:
        return False
    if row[0] < pack.origin_at:
        raise ConfigError(f"库内世界时间早于角色起点 {pack.origin_at.isoformat()}。")
    initial = initial_world_state(pack, world_seed=seed, rules_version=WORLD_RULES_VERSION)
    advance = advance_world(initial, row[0], pack=pack)
    await seed_world(conn, character_id, advance, pack, social_config=social_config)
    await backfill_anchors(conn, character_id, row[0])
    return True


async def _sync_block_alarms(
    conn: Connection, character_id: UUID, cutoff: datetime, created_at: datetime
) -> None:
    rows = await (
        await conn.execute(
            """
            SELECT block_id, data FROM public.schedule_blocks
            WHERE character_id = %s AND end_at > %s AND NOT provisional AND superseded_at IS NULL
            ORDER BY start_at
            """,
            (character_id, cutoff),
        )
    ).fetchall()
    browsed_days: set[date] = set()
    for block_id, value in rows:
        block = ScheduleBlock.model_validate(value)
        payload = {"block_id": str(block_id), "block_key": block.key}
        if block.start_at >= cutoff:
            await _add_alarm(
                conn,
                character_id,
                "block_start",
                f"block_start:{block.key}",
                block.start_at,
                created_at,
                payload,
            )
        await _add_alarm(
            conn,
            character_id,
            "block_end",
            f"block_end:{block.key}",
            block.end_at,
            created_at,
            payload,
        )
        browse_at = max(block.start_at, local_at(block.wake_date, time(12)))
        if (
            block.wake_date not in browsed_days
            and cutoff <= browse_at < block.end_at
            and block.phone_availability in ("normal", "free")
        ):
            await _add_alarm(
                conn,
                character_id,
                "browse",
                f"browse:{block.wake_date}",
                browse_at,
                created_at,
                {**payload, "day": block.wake_date.isoformat()},
            )
            browsed_days.add(block.wake_date)


async def recover_jobs(
    conn: Connection,
    character_id: UUID,
    now: datetime | None = None,
    *,
    pack: CharacterPack | None = None,
) -> None:
    await _repair_schedule_jobs(conn, character_id, pack)
    await conn.execute(
        "UPDATE public.world_jobs SET status = 'queued' WHERE character_id = %s AND status = 'running'",
        (character_id,),
    )
    progress = await world_progress(conn, character_id)
    if progress is not None:
        await _sync_block_alarms(conn, character_id, progress, now or progress)


async def _queue_job(
    conn: Connection,
    character_id: UUID,
    kind: JobKind,
    key: str,
    payload: Mapping[str, object],
    due: datetime,
    now: datetime,
    alarm_id: UUID | None = None,
) -> UUID:
    job_id = new_id()
    await conn.execute(
        """
        INSERT INTO public.world_jobs (
            job_id, character_id, kind, dedupe_key, status, alarm_id, due_world_time,
            created_world_time, payload
        ) VALUES (%s, %s, %s, %s, 'queued', %s, %s, %s, %s)
        """,
        (job_id, character_id, kind, key, alarm_id, due, now, Jsonb(dict(payload))),
    )
    await _record_world_commit(conn, character_id, now)
    return job_id


async def queue_elaboration(
    conn: Connection,
    character_id: UUID,
    thought_id: UUID,
    current: ActiveBlock,
    now: datetime,
) -> bool:
    if current.provisional or not current.block.can_elaborate or current.detail_status == "ready":
        return False
    key = f"elaborate:{current.block_id}"
    if current.detail_status == "none":
        job_id = await _queue_job(
            conn,
            character_id,
            "elaborate_block",
            key,
            {
                "block_id": str(current.block_id),
                "block": current.block.model_dump(mode="json"),
                "detail_text": None,
            },
            now,
            now,
        )
        await conn.execute(
            "UPDATE public.schedule_blocks SET detail_status = 'pending' WHERE block_id = %s",
            (current.block_id,),
        )
    else:
        row = await (
            await conn.execute(
                """
                SELECT job_id FROM public.world_jobs
                WHERE character_id = %s AND dedupe_key = %s AND status <> 'applied'
                """,
                (character_id, key),
            )
        ).fetchone()
        assert row is not None
        job_id = row[0]
    await conn.execute(
        """
        UPDATE public.thoughts SET status = 'waiting_world', waiting_job_id = %s
        WHERE character_id = %s AND thought_id = %s AND status = 'queued'
        """,
        (job_id, character_id, thought_id),
    )
    return True


async def claim_world_job(
    conn: Connection, character_id: UUID, now: datetime, *, pack: CharacterPack | None = None
) -> WorldJob | None:
    row = await (
        await conn.execute(
            """
            UPDATE public.world_jobs SET status = 'running'
            WHERE job_id = (
                SELECT job_id FROM public.world_jobs
                WHERE character_id = %s AND status = 'queued' AND due_world_time <= %s
                ORDER BY due_world_time,
                    CASE kind WHEN 'block_summary' THEN 0 WHEN 'schedule' THEN 1
                              WHEN 'browse' THEN 2 ELSE 3 END,
                    job_id
                LIMIT 1 FOR UPDATE SKIP LOCKED
            ) RETURNING job_id, kind, payload, due_world_time
            """,
            (character_id, now),
        )
    ).fetchone()
    if row is None:
        return None
    job_id, kind, payload, due = row
    if kind == "schedule" and payload.get("schedule_privacy_version") != SCHEDULE_PRIVACY_VERSION:
        if pack is None:
            raise ConfigError("旧排程作业需要角色包才能安全重建。")
        payload = await _rebuild_schedule_job(
            conn, character_id, pack, job_id, due, status="running"
        )
    await _record_world_commit(conn, character_id, now)
    return WorldJob(job_id, kind, payload)


async def finish_world_job(
    conn: Connection, job_id: UUID, result: Mapping[str, object], now: datetime
) -> None:
    row = await (
        await conn.execute(
            """
            UPDATE public.world_jobs SET status = 'done', finished_world_time = %s,
                result = %s::jsonb || CASE
                    WHEN kind = 'schedule' AND payload->>'schedule_privacy_version' = %s
                    THEN jsonb_build_object('schedule_privacy_version', %s::int)
                    ELSE '{}'::jsonb END
            WHERE job_id = %s AND status = 'running' RETURNING character_id
            """,
            (
                now,
                Jsonb(dict(result)),
                str(SCHEDULE_PRIVACY_VERSION),
                SCHEDULE_PRIVACY_VERSION,
                job_id,
            ),
        )
    ).fetchone()
    if row is not None:
        await _record_world_commit(conn, row[0], now)


async def _finalize_alarm(
    conn: Connection, character_id: UUID, alarm: _Alarm, now: datetime
) -> None:
    if await _record_effect(conn, character_id, alarm.key, alarm.due):
        await append_event(
            conn,
            character_id=character_id,
            event_type=f"world.{alarm.kind}",
            world_time=alarm.due,
            actor="life",
            payload={"effect_key": alarm.key, "alarm_id": str(alarm.id)},
        )
    await conn.execute(
        """
        UPDATE public.alarms SET status = 'fired', fired_world_time = %s
        WHERE alarm_id = %s AND status = 'pending'
        """,
        (now, alarm.id),
    )
    await _record_world_commit(conn, character_id, now)


async def _commit_core_alarm(
    conn: Connection,
    character_id: UUID,
    pack: CharacterPack,
    alarm: _Alarm,
    now: datetime,
    result: Mapping[str, object] | None = None,
    *,
    social_config: SocialConfig | None = None,
) -> None:
    previous = await load_world(conn, character_id)
    state = previous
    proposal = None
    if result is not None:
        try:
            sample = Weather.model_validate(result.get("weather"))
        except ValidationError:
            sample = None
        if sample is not None and sample.day == alarm.due.astimezone(TZ).date():
            days = {weather.day: weather for weather in state.weather_days}
            days[sample.day] = sample
            state = state.model_copy(update={"weather_days": tuple(days.values())})
        try:
            proposal = _BLOCKS.validate_python(result.get("blocks"))
        except ValidationError:
            pass
        else:
            if any(block.kind == "intention" for block in proposal):
                unredacted = {
                    block.key: block
                    for block in advance_world(state, alarm.due, pack=pack).state.blocks
                    if block.kind == "intention"
                }
                proposal = tuple(
                    unredacted[block.key]
                    if block.key in unredacted and block == _planner_block(unredacted[block.key])
                    else block
                    for block in proposal
                )
    advance = advance_world(state, alarm.due, pack=pack, proposed_blocks=proposal)
    day = alarm.due.astimezone(TZ).date()
    if alarm.kind == "plan_day":
        await conn.execute(
            """
            DELETE FROM public.schedule_blocks
            WHERE character_id = %s AND wake_date = %s AND provisional
            """,
            (character_id, day),
        )
    await _store_state(
        conn,
        character_id,
        advance.state,
        previous=previous,
        source=advance.schedule_source or "template",
        now=now,
        social_config=social_config,
    )
    # The continuous watermark stays behind an outstanding summary even though the
    # body and calendar can keep progressing and the next core alarm is ready.
    await conn.execute(
        "UPDATE public.alarms SET payload = payload || '{\"core\": false}'::jsonb WHERE alarm_id = %s",
        (alarm.id,),
    )
    await _add_core_alarm(conn, character_id, advance.state.next_alarm, now)
    await _sync_block_alarms(conn, character_id, alarm.due, now)


def _planner_block(block: ScheduleBlock) -> ScheduleBlock:
    # Keep the appointment's time constraints without giving other blocks its content.
    if block.kind != "intention":
        return block
    return block.model_copy(
        update={"title": "处理私事", "location": "未提供", "location_changes": ()}
    )


async def _stage_schedule(
    conn: Connection, character_id: UUID, pack: CharacterPack, at: datetime
) -> dict[str, object]:
    previous = await load_world(conn, character_id)
    state = advance_world(previous, at, pack=pack).state
    day = at.astimezone(TZ).date()
    blocks = tuple(block for block in state.blocks if block.wake_date == day)
    weather = next((w for w in state.weather_days if w.day == day), None)
    if weather is None:
        weather = fallback_weather(pack.location, day)
    # Keep the waking day covered while the scheduler is out of transaction.
    # Provisional blocks cannot start effects or receive chat anchors.
    await conn.execute(
        """
        INSERT INTO public.world_days (character_id, wake_date) VALUES (%s, %s)
        ON CONFLICT DO NOTHING
        """,
        (character_id, day),
    )
    await _store_blocks(conn, character_id, blocks, published_at=at, provisional=True)
    row = await (
        await conn.execute(
            "SELECT consolidate_notes FROM public.world_days WHERE character_id = %s AND wake_date = %s",
            (character_id, day),
        )
    ).fetchone()
    return {
        "schedule_privacy_version": SCHEDULE_PRIVACY_VERSION,
        "day": day.isoformat(),
        "wake_at": at.astimezone(TZ).isoformat(),
        "sleep_at": blocks[-1].start_at.astimezone(TZ).isoformat(),
        "next_wake_at": blocks[-1].end_at.astimezone(TZ).isoformat(),
        "blocks": [_planner_block(block).model_dump(mode="json") for block in blocks],
        "body": state.body.model_dump(mode="json"),
        "weather": weather.model_dump(mode="json"),
        "consolidate_notes": row[0] if row else None,
    }


async def _repair_schedule_jobs(
    conn: Connection,
    character_id: UUID,
    pack: CharacterPack | None,
) -> None:
    rows = await (
        await conn.execute(
            """
            SELECT j.job_id, a.due_world_time
            FROM public.world_jobs j JOIN public.alarms a USING (character_id, alarm_id)
            WHERE j.character_id = %s AND j.kind = 'schedule' AND j.status <> 'applied'
                AND (j.payload->>'schedule_privacy_version' IS DISTINCT FROM %s OR
                    (j.status = 'done' AND j.result->>'schedule_privacy_version' IS DISTINCT FROM %s))
            ORDER BY a.due_world_time, j.job_id FOR UPDATE OF j
            """,
            (character_id, str(SCHEDULE_PRIVACY_VERSION), str(SCHEDULE_PRIVACY_VERSION)),
        )
    ).fetchall()
    for job_id, due in rows:
        if pack is None:
            raise ConfigError("旧排程作业需要角色包才能安全重建。")
        await _rebuild_schedule_job(conn, character_id, pack, job_id, due)


async def _rebuild_schedule_job(
    conn: Connection,
    character_id: UUID,
    pack: CharacterPack,
    job_id: UUID,
    due: datetime,
    *,
    status: Literal["queued", "running"] = "queued",
) -> dict[str, object]:
    await conn.execute(
        """
        DELETE FROM public.schedule_blocks
        WHERE character_id = %s AND wake_date = %s AND provisional
        """,
        (character_id, due.astimezone(TZ).date()),
    )
    payload = await _stage_schedule(conn, character_id, pack, due)
    await conn.execute(
        """
        UPDATE public.world_jobs SET payload = %s, result = NULL, status = %s
        WHERE character_id = %s AND job_id = %s
        """,
        (Jsonb(payload), status, character_id, job_id),
    )
    return payload


async def _block_input(
    conn: Connection, character_id: UUID, alarm: _Alarm
) -> dict[str, object] | None:
    key = alarm.payload.get("block_key", alarm.key.removeprefix("block_end:"))
    row = await (
        await conn.execute(
            """
            SELECT block_id, data, detail_text FROM public.schedule_blocks
            WHERE character_id = %s AND block_key = %s AND end_at = %s AND NOT provisional
              AND superseded_at IS NULL
            """,
            (character_id, key, alarm.due),
        )
    ).fetchone()
    if row is None:
        return None
    return {"block_id": str(row[0]), "block": row[1], "detail_text": row[2]}


_DISPATCHABLE = """
    a.character_id = %s AND a.status = 'pending' AND a.kind = ANY(%s)
    AND NOT EXISTS (SELECT 1 FROM public.world_jobs j WHERE j.alarm_id = a.alarm_id)
"""


async def next_world_due(conn: Connection, character_id: UUID) -> datetime | None:
    # Recovered jobs can become queued before the restarted clock reaches their due time.
    row = await (
        await conn.execute(
            f"""
            SELECT least(
                (SELECT min(a.due_world_time) FROM public.alarms a WHERE {_DISPATCHABLE}),
                (SELECT min(j.due_world_time) FROM public.world_jobs j
                 WHERE j.character_id = %s AND j.status = 'queued')
            )
            """,
            (character_id, list(WORLD_ALARM_KINDS), character_id),
        )
    ).fetchone()
    return cast(datetime | None, row[0]) if row is not None else None


async def dispatch_world_alarm(
    conn: Connection,
    character_id: UUID,
    pack: CharacterPack,
    now: datetime,
    *,
    social_config: SocialConfig | None = None,
) -> bool:
    row = await (
        await conn.execute(
            """
            SELECT a.alarm_id, a.kind, a.due_world_time, a.dedupe_key, a.payload
            FROM public.alarms a WHERE
            """
            + _DISPATCHABLE
            + " AND a.due_world_time <= %s "
            "ORDER BY a.due_world_time, " + WORLD_ALARM_PRIORITY_SQL + ", a.alarm_id LIMIT 1",
            (character_id, list(WORLD_ALARM_KINDS), now),
        )
    ).fetchone()
    if row is None:
        return False
    alarm = _Alarm(*row)
    if alarm.kind == "plan_day":
        payload = await _stage_schedule(conn, character_id, pack, alarm.due)
        await _queue_job(
            conn,
            character_id,
            "schedule",
            alarm.key,
            payload,
            alarm.due,
            now,
            alarm.id,
        )
        return True
    if alarm.payload.get("core"):
        await _commit_core_alarm(conn, character_id, pack, alarm, now, social_config=social_config)
    if alarm.kind == "block_start":
        active = await active_schedule_block(conn, character_id, alarm.due)
        if active is not None and not active.provisional and active.block.kind == "sleep":
            from human.store.memory_jobs import queue_sleep_consolidation

            await queue_sleep_consolidation(
                conn,
                character_id,
                now,
                active.block.end_at.astimezone(TZ).date(),
                alarm.due,
            )
    if alarm.kind == "block_end":
        block = await _block_input(conn, character_id, alarm)
        if block is not None:
            await _queue_job(
                conn,
                character_id,
                "block_summary",
                alarm.key,
                block,
                alarm.due,
                now,
                alarm.id,
            )
            return True
    if alarm.kind == "browse":
        await _queue_job(
            conn,
            character_id,
            "browse",
            alarm.key,
            alarm.payload,
            alarm.due,
            now,
            alarm.id,
        )
        return True
    await _finalize_alarm(conn, character_id, alarm, now)
    await update_world_progress(conn, character_id, now)
    return True


async def _apply_block_job(
    conn: Connection,
    character_id: UUID,
    job_id: UUID,
    kind: str,
    payload: dict[str, Any],
    result: dict[str, Any],
    now: datetime,
) -> None:
    block_id = UUID(payload["block_id"])
    block = ScheduleBlock.model_validate(payload["block"])
    fallback = f"在{block.location}{block.title}。"
    if kind == "elaborate_block":
        await conn.execute(
            """
            UPDATE public.schedule_blocks SET detail_text = %s, detail_status = 'ready'
            WHERE character_id = %s AND block_id = %s AND detail_status = 'pending'
            """,
            (result.get("detail_text") or fallback, character_id, block_id),
        )
        # Pause can retire a proactive waiter while the shared detail job keeps running.
        await conn.execute(
            """
            UPDATE public.thoughts SET status = 'queued', waiting_job_id = NULL
            WHERE character_id = %s AND waiting_job_id = %s AND status = 'waiting_world'
            """,
            (character_id, job_id),
        )
    else:
        await sync_block_summary(conn, character_id, block_id, now, proposed=result.get("summary"))


async def _record_browse_items(
    conn: Connection, character_id: UUID, result: Mapping[str, Any], now: datetime
) -> None:
    from hashlib import sha256

    from human.store.chat import observe_public_sticker
    from human.store.memory_evolution import record_public_term
    from human.store.memory_jobs import record_episode_source
    from human.world.feeds import PublicMediaObservation
    from human.world.job_outputs import BrowseTerm

    source = result.get("source_origin_key")
    if not source:
        return
    for attachment in result.get("public_media", []):
        await observe_public_sticker(
            conn, character_id, PublicMediaObservation.model_validate(attachment)
        )
    items = {item["item_uid"]: item["excerpt_text"] for item in result.get("public_items", [])}
    for uid, excerpt in items.items():
        effect = sha256(f"{source}\n{uid}".encode()).hexdigest()
        await record_episode_source(
            conn,
            character_id,
            effect_key=f"public:{effect}",
            text=excerpt,
            occurred_at=now,
            audience=PUBLIC_AUDIENCE,
            now=now,
            source_origin_key=source,
            item_uid=uid,
            excerpt_text=excerpt,
        )
    for raw in result.get("terms", []):
        term = BrowseTerm.model_validate(raw)
        if term.item_uid not in items:
            continue
        await record_public_term(
            conn,
            character_id,
            term=term.term,
            source_origin_key=source,
            item_uid=term.item_uid,
            excerpt_text=items[term.item_uid],
            occurred_at=now,
            term_kind=term.term_kind,
            meaning=term.meaning,
            character_fit=term.character_fit,
        )


async def apply_world_job(
    conn: Connection,
    character_id: UUID,
    pack: CharacterPack,
    now: datetime,
    *,
    social_config: SocialConfig | None = None,
) -> bool:
    row = await (
        await conn.execute(
            """
            SELECT j.job_id, j.kind, j.payload, j.result,
                   a.alarm_id, a.kind, a.due_world_time, a.dedupe_key, a.payload
            FROM public.world_jobs j LEFT JOIN public.alarms a ON a.alarm_id = j.alarm_id
            WHERE j.character_id = %s AND j.status = 'done'
            ORDER BY j.due_world_time, j.job_id LIMIT 1
            """,
            (character_id,),
        )
    ).fetchone()
    if row is None:
        return False
    job_id, kind, payload, result = row[:4]
    alarm = _Alarm(*row[4:]) if row[4] is not None else None
    if kind == "schedule":
        assert alarm is not None
        if any(
            data.get("schedule_privacy_version") != SCHEDULE_PRIVACY_VERSION
            for data in (payload, result)
        ):
            await _rebuild_schedule_job(conn, character_id, pack, job_id, alarm.due)
            return True
        await _commit_core_alarm(
            conn, character_id, pack, alarm, now, result, social_config=social_config
        )
        # Outbound delivery keeps running while the day's plan is in flight.
        await backfill_anchors(conn, character_id, now, since=alarm.due)
    elif kind == "browse":
        assert alarm is not None
        await _record_browse_items(conn, character_id, result, now)
        summary = result.get("summary")
        if summary:
            event = WorldEvent(
                effect_key=alarm.key,
                at=now,
                source="browse",
                summary=summary,
            )
            await record_world_events(
                conn, character_id, (event,), publish=True, social_config=social_config
            )
    else:
        await _apply_block_job(conn, character_id, job_id, kind, payload, result, now)
        if kind == "elaborate_block":
            key = f"elaborate:{payload['block_id']}"
            if await _record_effect(conn, character_id, key, now):
                await append_event(
                    conn,
                    character_id=character_id,
                    event_type="world.elaborate_block",
                    world_time=now,
                    actor="life",
                    payload={"effect_key": key},
                )
    if alarm is not None:
        await _finalize_alarm(conn, character_id, alarm, now)
    else:
        await _record_world_commit(conn, character_id, now)
    await conn.execute(
        """
        UPDATE public.world_jobs SET status = 'applied', applied_world_time = %s
        WHERE job_id = %s AND status = 'done'
        """,
        (now, job_id),
    )
    await update_world_progress(conn, character_id, now)
    return True


async def update_world_progress(conn: Connection, character_id: UUID, now: datetime) -> None:
    await conn.execute(
        """
        UPDATE public.character_state s SET world_progress_at = greatest(
            s.world_progress_at, least(
                %s,
                (SELECT min(a.due_world_time) FROM public.alarms a
                 WHERE a.character_id = s.character_id AND a.status = 'pending'
                   AND a.kind = ANY(%s)),
                (SELECT min(j.due_world_time) FROM public.world_jobs j
                 WHERE j.character_id = s.character_id AND j.status <> 'applied')
            )
        )
        WHERE s.character_id = %s AND s.world_progress_at IS NOT NULL
        """,
        (now, list(WORLD_ALARM_KINDS), character_id),
    )


async def replan_confirmed_intentions(
    conn: Connection,
    character_id: UUID,
    pack: CharacterPack,
    now: datetime,
    *,
    social_config: SocialConfig | None = None,
) -> None:
    if await world_progress(conn, character_id) is None:
        return
    before = await load_world(conn, character_id)
    state = reconcile_intentions(before, pack, now)
    if state == before:
        return
    # Re-select the next core alarm because a previously planned meal can move.
    advanced = advance_world(state, state.world_progress_at, pack=pack).state
    await _store_state(
        conn,
        character_id,
        advanced,
        previous=before,
        source="template",
        now=now,
        social_config=social_config,
    )
    if before.next_alarm != advanced.next_alarm and before.next_alarm is not None:
        await conn.execute(
            """
            UPDATE public.alarms SET payload = payload || '{"core": false}'::jsonb
            WHERE character_id = %s AND dedupe_key = %s AND status = 'pending'
            """,
            (character_id, before.next_alarm.effect_key),
        )
    await _add_core_alarm(conn, character_id, advanced.next_alarm, now)
    await _sync_block_alarms(conn, character_id, now, now)
    await update_world_progress(conn, character_id, now)
