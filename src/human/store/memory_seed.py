"""Insert birth NPC profiles and seed vocabulary in the caller's transaction."""

from uuid import UUID

from psycopg import AsyncConnection
from psycopg.rows import TupleRow

from human.memory.tokenizer import slang_seed_terms
from human.persona.pack import CharacterPack


async def seed_memory(
    conn: AsyncConnection[TupleRow], character_id: UUID, pack: CharacterPack
) -> None:
    await conn.execute("SELECT public.seed_memory_npcs(%s)", (character_id,))
    terms = slang_seed_terms(pack.slang, pack.voice.slug, origin_at=pack.origin_at)
    async with conn.cursor() as cursor:
        await cursor.executemany(
            """
            INSERT INTO public.learned_terms (
                character_id, term_id, term, normalized_term, term_kind, meaning, scope_key,
                visibility_scope, source_scene, origin, status, last_seen_world_time, adopted_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (character_id, normalized_term, scope_key) DO NOTHING
            """,
            [
                (
                    character_id,
                    term.term_id,
                    term.term,
                    term.normalized_term,
                    term.term_kind,
                    term.meaning,
                    term.audience.scope_key,
                    term.audience.visibility_scope,
                    term.audience.source_scene,
                    term.origin,
                    term.status,
                    term.last_seen_world_time,
                    term.adopted_at,
                )
                for term in terms
            ],
        )
