"""Character-scoped memory persistence and retrieval."""

from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace
from datetime import datetime
from math import hypot, isfinite, sqrt
from typing import Any, LiteralString
from uuid import UUID

from psycopg.types.json import Jsonb

from human.core.errors import ConfigError
from human.llm.embedder import BGE_M3_DIMENSION, Embedder, require_embedding_fingerprint
from human.memory.consistency import BlankFactSlot, recognize_blank_fact_slots, revise_facts
from human.memory.evolution import select_prompt_terms
from human.memory.forgetting import deepen_at_bedtime, project_forgetting, reinforce_recall
from human.memory.models import (
    AudiencePolicy,
    BitemporalFact,
    Episode,
    ImpressionSummary,
    LearnedTerm,
    ScopedPersonProfile,
    SelfNarrative,
    SourceScene,
    TargetScene,
    VisibilityScope,
)
from human.memory.privacy import is_visible_to
from human.memory.retrieval import (
    DEFAULT_MIN_SEMANTIC_SIMILARITY,
    MemoryContext,
    RetrievalQuery,
    TokenCounter,
    assemble_memory_context,
    cosine_similarity,
    parse_time_hints,
    retrieve_episodes,
)
from human.memory.tokenizer import ChineseTokenizer, contains_normalized_term, normalize_term
from human.store.chat import ChatTransaction, room_audience
from human.store.chat import audience_from_row as policy_from_row
from human.store.chat import audience_values as policy_values

__all__ = ["policy_from_row", "policy_values"]

_EPISODE_COLUMNS = """
    episode_id, text, occurred_at, visibility_scope, source_scene, audience_person_ids,
    importance, emotion_intensity, search_tokens, person_ids, embedding::text,
    source_effect_key, consolidated_at, base_strength, strength, base_at, deepened_at,
    recall_count, last_recalled_at
"""
_EPISODE_WITHOUT_VECTOR = _EPISODE_COLUMNS.replace("embedding::text", "NULL::text")
_FACT_COLUMNS = """
    fact_id, subject, fact_key, value, visibility_scope, source_scene, audience_person_ids,
    valid_from, recorded_world_time, valid_until, superseded_world_time, subject_person_id
"""
_FACT_TOPIC_TERMS = {
    "job": ("工作",),
    "residence": ("住处",),
    "hometown": ("家乡", "老家", "故乡"),
}
_FACT_TOPIC_LABELS = {key: terms[0] for key, terms in _FACT_TOPIC_TERMS.items()}
_FACT_LABELS = {
    **_FACT_TOPIC_LABELS,
    "childhood_best_friend": "小时候最好的朋友",
    "elementary_school": "读过的小学",
    "favorite_childhood_snack": "小时候最爱吃的零食",
}
_FACT_SOURCE_LABELS = {
    SourceScene.PRIVATE: "私聊",
    SourceScene.GROUP: "群聊",
    SourceScene.SELF: "自身记忆",
    SourceScene.PUBLIC: "公开来源",
    SourceScene.UNKNOWN: "来源未明",
}
_CURRENT_FACT = """
    valid_from <= %(now)s AND (valid_until IS NULL OR %(now)s < valid_until)
    AND recorded_world_time <= %(now)s
    AND (superseded_world_time IS NULL OR %(now)s < superseded_world_time)
"""
_VISIBLE = """
    source_scene <> 'unknown' AND (
        (visibility_scope IN ('self', 'public') AND source_scene IN ('self', 'public')) OR (
            visibility_scope = 'audience' AND cardinality(%s::uuid[]) > 0
            AND %s::uuid[] <@ audience_person_ids
            AND NOT (source_scene = 'private' AND %s = 'group')
        )
    )
"""


def vector_literal(vector: Sequence[float]) -> str:
    if len(vector) != BGE_M3_DIMENSION or not all(map(isfinite, vector)) or not hypot(*vector):
        raise ConfigError("记忆向量必须是 1024 维非零有限向量。")
    return "[" + ",".join(map(str, vector)) + "]"


async def check_embedder(tx: ChatTransaction, embedder: Embedder) -> None:
    row = await (
        await tx.conn.execute(
            "SELECT embedding_fingerprint FROM public.character_state WHERE character_id = %s",
            (tx.character_id,),
        )
    ).fetchone()
    assert row is not None
    require_embedding_fingerprint(embedder, row[0])


async def _check_fingerprint(tx: ChatTransaction, fingerprint: str | None, *, write: bool) -> None:
    if not fingerprint:
        raise ConfigError("读写记忆向量时必须指定嵌入指纹。")
    if write:
        await tx.conn.execute(
            """
            UPDATE public.character_state SET embedding_fingerprint = %s
            WHERE character_id = %s AND embedding_fingerprint IS NULL
            """,
            (fingerprint, tx.character_id),
        )
    row = await (
        await tx.conn.execute(
            "SELECT embedding_fingerprint FROM public.character_state WHERE character_id = %s",
            (tx.character_id,),
        )
    ).fetchone()
    assert row is not None
    if row[0] is not None and row[0] != fingerprint:
        raise ConfigError(f"嵌入指纹不匹配，已存 {row[0]!r}，当前 {fingerprint!r}。")


async def insert_episode(
    tx: ChatTransaction,
    episode: Episode,
    *,
    fingerprint: str | None = None,
    source_origin_key: str | None = None,
    item_uid: str | None = None,
    excerpt_text: str | None = None,
) -> bool:
    vector = vector_literal(episode.embedding) if episode.embedding is not None else None
    if vector is not None:
        await _check_fingerprint(tx, fingerprint, write=False)
    inserted = await tx.conn.execute(
        """
        INSERT INTO public.memory_episodes (
            character_id, episode_id, text, occurred_at, visibility_scope, source_scene,
            audience_person_ids, importance, emotion_intensity, search_tokens, person_ids,
            embedding, source_effect_key, base_at, source_origin_key, item_uid, excerpt_text,
            is_public_source
        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector(1024),%s,%s,%s,%s,%s,%s)
        ON CONFLICT DO NOTHING
        """,
        (
            tx.character_id,
            episode.episode_id,
            episode.text,
            episode.occurred_at,
            *policy_values(episode.audience),
            episode.importance,
            episode.emotion_intensity,
            sorted(episode.search_tokens),
            sorted(episode.person_ids),
            vector,
            episode.source_effect_key,
            episode.base_at,
            source_origin_key,
            item_uid,
            excerpt_text,
            episode.audience.visibility_scope == VisibilityScope.PUBLIC
            and source_origin_key is not None
            and item_uid is not None
            and excerpt_text is not None,
        ),
    )
    if inserted.rowcount == 1 and vector is not None:
        await _check_fingerprint(tx, fingerprint, write=True)
    return inserted.rowcount == 1


async def backfill_embedding(
    tx: ChatTransaction, episode_id: UUID, vector: Sequence[float], fingerprint: str
) -> None:
    await _check_fingerprint(tx, fingerprint, write=False)
    updated = await tx.conn.execute(
        """
        UPDATE public.memory_episodes SET embedding = %s::vector(1024)
        WHERE character_id = %s AND episode_id = %s AND embedding IS NULL
        """,
        (vector_literal(vector), tx.character_id, episode_id),
    )
    if updated.rowcount == 1:
        await _check_fingerprint(tx, fingerprint, write=True)


def _episode(row: tuple[Any, ...]) -> Episode:
    return Episode(
        row[0],
        row[1],
        row[2],
        policy_from_row(*row[3:6]),
        row[6],
        row[7],
        frozenset(row[8]),
        frozenset(row[9]),
        tuple(map(float, row[10][1:-1].split(","))) if row[10] else None,
        *row[11:],
    )


def _fact(row: tuple[Any, ...]) -> BitemporalFact:
    (
        fact_id,
        subject,
        key,
        value,
        scope,
        scene,
        ids,
        valid_from,
        recorded,
        valid_until,
        superseded,
        person_id,
    ) = row
    return BitemporalFact(
        fact_id,
        subject,
        key,
        value,
        policy_from_row(scope, scene, ids),
        valid_from,
        recorded,
        valid_until,
        superseded,
        person_id,
    )


async def facts_at(
    tx: ChatTransaction, as_of_valid: datetime, as_of_known: datetime
) -> tuple[BitemporalFact, ...]:
    rows = await (
        await tx.conn.execute(
            f"""
            SELECT {_FACT_COLUMNS} FROM public.memory_facts
            WHERE character_id = %s AND valid_from <= %s
            AND (valid_until IS NULL OR %s < valid_until)
            AND recorded_world_time <= %s
            AND (superseded_world_time IS NULL OR %s < superseded_world_time)
            ORDER BY subject, fact_key, fact_id
            """,
            (tx.character_id, as_of_valid, as_of_valid, as_of_known, as_of_known),
        )
    ).fetchall()
    return tuple(map(_fact, rows))


async def revise_fact(
    tx: ChatTransaction,
    replacement: BitemporalFact,
    *,
    embedding: Sequence[float] | None = None,
    fingerprint: str | None = None,
) -> None:
    await revise_fact_timeline(tx, ((replacement, embedding),), fingerprint=fingerprint)


async def revise_fact_timeline(
    tx: ChatTransaction,
    replacements: Sequence[tuple[BitemporalFact, Sequence[float] | None]],
    *,
    fingerprint: str | None = None,
) -> None:
    """Install a contiguous timeline under one knowledge timestamp."""
    if not replacements:
        return
    facts = [fact for fact, _ in replacements]
    replacement = facts[0]
    bucket = (
        replacement.subject,
        replacement.subject_person_id,
        replacement.fact_key,
        replacement.audience,
        replacement.recorded_world_time,
    )
    if any(
        (
            fact.subject,
            fact.subject_person_id,
            fact.fact_key,
            fact.audience,
            fact.recorded_world_time,
        )
        != bucket
        or fact.superseded_world_time is not None
        for fact in facts
    ) or any(left.valid_until != right.valid_from for left, right in zip(facts, facts[1:])):
        raise ValueError("批量事实必须属于同一受众与知识时点，且有效区间连续。")
    vectors = {
        fact.fact_id: vector_literal(embedding) if embedding is not None else None
        for fact, embedding in replacements
    }
    has_vectors = any(vector is not None for vector in vectors.values())
    if has_vectors:
        await _check_fingerprint(tx, fingerprint, write=False)
    vector_column = "embedding::text" if has_vectors else "NULL::text"
    rows = await (
        await tx.conn.execute(
            f"""
            SELECT {_FACT_COLUMNS}, {vector_column} FROM public.memory_facts
            WHERE character_id = %s AND subject = %s AND fact_key = %s
            AND subject_person_id IS NOT DISTINCT FROM %s
            AND visibility_scope = %s AND source_scene = %s
            AND audience_person_ids IS NOT DISTINCT FROM %s::uuid[]
            FOR UPDATE
            """,
            (
                tx.character_id,
                replacement.subject,
                replacement.fact_key,
                replacement.subject_person_id,
                *policy_values(replacement.audience),
            ),
        )
    ).fetchall()
    original = [_fact(row[:-1]) for row in rows]
    existing = {fact.fact_id: replace(fact, superseded_world_time=None) for fact in original}
    if any(fact.fact_id in existing for fact in facts):
        if all(existing.get(fact.fact_id) == fact for fact in facts):
            return
        raise ValueError("修订事实 ID 已指向另一版本")
    envelope = replace(replacement, valid_until=facts[-1].valid_until)
    change = revise_facts(original, envelope)
    vectors_by_id = {row[0]: row[-1] for row in rows}
    for old in change.superseded:
        await tx.conn.execute(
            """
            UPDATE public.memory_facts SET superseded_world_time = %s
            WHERE character_id = %s AND fact_id = %s
            """,
            (old.superseded_world_time, tx.character_id, old.fact_id),
        )
    tokenizer = ChineseTokenizer()
    preserved = [fact for fact in change.appended if fact.fact_id != envelope.fact_id]
    for new in (*facts, *preserved):
        stored_vector = vectors.get(new.fact_id)
        if new.fact_id not in vectors and has_vectors:
            stored_vector = next(
                (vectors_by_id[old.fact_id] for old in change.superseded if old.value == new.value),
                None,
            )
        await tx.conn.execute(
            """
            INSERT INTO public.memory_facts (
                character_id, fact_id, subject, fact_key, value, visibility_scope, source_scene,
                audience_person_ids, valid_from, valid_until, recorded_world_time,
                subject_person_id, search_tokens, embedding
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector(1024))
            """,
            (
                tx.character_id,
                new.fact_id,
                new.subject,
                new.fact_key,
                Jsonb(new.value),
                *policy_values(new.audience),
                new.valid_from,
                new.valid_until,
                new.recorded_world_time,
                new.subject_person_id,
                sorted(
                    tokenizer.tokenize(
                        f"{new.subject} {_FACT_TOPIC_LABELS.get(new.fact_key, new.fact_key)} {new.value}"
                    )
                ),
                stored_vector,
            ),
        )
    if has_vectors:
        await _check_fingerprint(tx, fingerprint, write=True)


async def _visible_episodes(tx: ChatTransaction, ids: Sequence[UUID]) -> tuple[Episode, ...]:
    rows = await (
        await tx.conn.execute(
            f"""
            SELECT {_EPISODE_WITHOUT_VECTOR} FROM public.memory_episodes
            WHERE character_id = %s AND episode_id = ANY(%s::uuid[]) FOR UPDATE
            """,
            (tx.character_id, list(ids)),
        )
    ).fetchall()
    return tuple(map(_episode, rows))


async def _save_strength(tx: ChatTransaction, episode: Episode) -> None:
    await tx.conn.execute(
        """
        UPDATE public.memory_episodes
        SET base_strength = %s, strength = %s, base_at = %s, deepened_at = %s,
            recall_count = %s, last_recalled_at = %s, consolidated_at = %s
        WHERE character_id = %s AND episode_id = %s
        """,
        (
            episode.base_strength,
            episode.strength,
            episode.base_at,
            episode.deepened_at,
            episode.recall_count,
            episode.last_recalled_at,
            episode.consolidated_at,
            tx.character_id,
            episode.episode_id,
        ),
    )


async def recall_episodes(
    tx: ChatTransaction, thought_id: UUID, episode_ids: Sequence[UUID]
) -> None:
    for episode in await _visible_episodes(tx, episode_ids):
        logged = await tx.conn.execute(
            """
            INSERT INTO public.memory_recall_log (character_id, thought_id, episode_id, recalled_world_time)
            VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING
            """,
            (tx.character_id, thought_id, episode.episode_id, tx.now),
        )
        if logged.rowcount:
            await _save_strength(
                tx, reinforce_recall(episode, thought_id=thought_id, at=tx.now, recalled=set())
            )


async def consolidate_strength(
    tx: ChatTransaction, episode_ids: Sequence[UUID], at: datetime
) -> None:
    rows = await (
        await tx.conn.execute(
            f"""
            SELECT {_EPISODE_WITHOUT_VECTOR} FROM public.memory_episodes
            WHERE character_id = %s AND occurred_at <= %s FOR UPDATE
            """,
            (tx.character_id, at),
        )
    ).fetchall()
    selected = frozenset(episode_ids)
    for episode in map(_episode, rows):
        projected = project_forgetting(episode, at)
        if episode.episode_id in selected and episode.consolidated_at is None:
            projected = replace(deepen_at_bedtime(projected, at), consolidated_at=tx.now)
        if projected != episode:
            await _save_strength(tx, projected)


async def _vector_candidates(
    tx: ChatTransaction, params: tuple[object, ...], vector: str, exact_scan_limit: int
) -> list[tuple[Any, ...]]:
    count = await (
        await tx.conn.execute(
            f"""
            SELECT count(*) FROM (
                SELECT 1 FROM public.memory_episodes
                WHERE character_id = %s AND occurred_at <= %s AND {_VISIBLE}
                AND embedding IS NOT NULL LIMIT %s
            ) visible
            """,
            (*params, exact_scan_limit + 1),
        )
    ).fetchone()
    assert count is not None
    if count[0] > exact_scan_limit:
        await tx.conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        await tx.conn.execute("SET LOCAL hnsw.max_scan_tuples = 20000")
        nearest = await (
            await tx.conn.execute(
                f"""
                SELECT {_EPISODE_COLUMNS} FROM public.memory_episodes
                WHERE character_id = %s AND occurred_at <= %s AND {_VISIBLE}
                    AND embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector(1024) LIMIT 30
                """,
                (*params, vector),
            )
        ).fetchall()
        if len(nearest) == 30:
            return nearest
    return await (
        await tx.conn.execute(
            f"""
            WITH visible AS MATERIALIZED (
                SELECT * FROM public.memory_episodes
                WHERE character_id = %s AND occurred_at <= %s AND {_VISIBLE}
                    AND embedding IS NOT NULL
            )
            SELECT {_EPISODE_COLUMNS} FROM visible
            ORDER BY embedding <=> %s::vector(1024), occurred_at DESC, episode_id LIMIT 30
            """,
            (*params, vector),
        )
    ).fetchall()


async def read_terms(tx: ChatTransaction) -> tuple[LearnedTerm, ...]:
    rows = await (
        await tx.conn.execute(
            """
            SELECT term_id, term, normalized_term, visibility_scope, source_scene,
                audience_person_ids, origin, status, term_kind, meaning, example_text,
                last_seen_world_time, last_used_world_time, faded_at, adopted_at, use_count
            FROM public.learned_terms WHERE character_id = %s
            """,
            (tx.character_id,),
        )
    ).fetchall()
    return tuple(
        LearnedTerm(
            term_id,
            term,
            normalized,
            policy_from_row(scope, scene, ids),
            origin,
            status,
            kind,
            meaning,
            example,
            seen,
            used,
            faded,
            adopted,
            count,
        )
        for (
            term_id,
            term,
            normalized,
            scope,
            scene,
            ids,
            origin,
            status,
            kind,
            meaning,
            example,
            seen,
            used,
            faded,
            adopted,
            count,
        ) in rows
    )


async def _recall_facts(
    tx: ChatTransaction,
    scene: TargetScene,
    members: frozenset[UUID],
    tokens: frozenset[str],
    people: frozenset[UUID],
    vectors: Sequence[str],
    slots: tuple[BlankFactSlot, ...],
) -> tuple[BitemporalFact, ...]:
    current_audience = room_audience(scene, members)
    # Keep validity and audience filters inside every candidate query.
    visible = """
        source_scene <> 'unknown' AND (
            (visibility_scope IN ('self', 'public') AND source_scene IN ('self', 'public'))
            OR (visibility_scope = 'audience' AND cardinality(%(members)s::uuid[]) > 0
                AND %(members)s::uuid[] <@ audience_person_ids
                AND NOT (source_scene = 'private' AND %(scene)s = 'group'))
        )
    """
    params = {
        "character": tx.character_id,
        "now": tx.now,
        "members": sorted(members),
        "scene": scene,
        "tokens": sorted(tokens),
        "people": sorted(people),
        "keys": [key for key, terms in _FACT_TOPIC_TERMS.items() if tokens.intersection(terms)],
        "slots": list(slots),
        "vectors": list(vectors),
    }
    vector_distance = "embedding <=> %(vector)s::vector(1024)"
    distance = vector_distance
    lexical_distance = "NULL::double precision"
    if len(vectors) > 1:
        distance = lexical_distance = """
            (SELECT min(embedding <=> query_vector::vector(1024))
                FROM unnest(%(vectors)s::text[]) AS queries(query_vector))
        """
    scored: dict[UUID, tuple[float, BitemporalFact]] = {}
    for vector in vectors:
        rows = await (
            await tx.conn.execute(
                f"""
                WITH visible_facts AS MATERIALIZED (
                    SELECT * FROM public.memory_facts
                    WHERE character_id = %(character)s AND {_CURRENT_FACT} AND {visible}
                        AND embedding IS NOT NULL
                )
                SELECT {_FACT_COLUMNS}, {distance} AS distance FROM visible_facts
                ORDER BY {vector_distance}, recorded_world_time DESC, fact_id LIMIT 30
                """,
                {**params, "vector": vector},
            )
        ).fetchall()
        for row in rows:
            relevance = 1 - row[-1]
            if relevance > DEFAULT_MIN_SEMANTIC_SIMILARITY:
                fact = _fact(row[:-1])
                scored[fact.fact_id] = (relevance, fact)
    if tokens or people or slots:
        rows = await (
            await tx.conn.execute(
                f"""
                SELECT {_FACT_COLUMNS},
                    (SELECT count(*) FROM unnest(search_tokens) AS term
                        WHERE term = ANY(%(tokens)s::text[])) AS matches,
                    fact_key = ANY(%(keys)s::text[]) AS key_match,
                    COALESCE(subject_person_id = ANY(%(people)s::uuid[]), false) AS person_match,
                    subject = 'self' AND fact_key = ANY(%(slots)s::text[]) AS slot_match,
                    COALESCE(subject_person_id IS NOT NULL AND (
                            cardinality(%(people)s::uuid[]) = 0
                            OR subject_person_id = ANY(%(people)s::uuid[]))
                        AND visibility_scope = 'audience' AND source_scene = %(scene)s
                        AND audience_person_ids = %(members)s::uuid[], false) AS current_person_match,
                    {lexical_distance} AS distance
                FROM public.memory_facts
                WHERE character_id = %(character)s AND {_CURRENT_FACT} AND {visible}
                    AND (search_tokens && %(tokens)s::text[] OR fact_key = ANY(%(keys)s::text[])
                        OR subject_person_id = ANY(%(people)s::uuid[])
                        OR subject = 'self' AND fact_key = ANY(%(slots)s::text[]))
                ORDER BY slot_match DESC, current_person_match DESC, person_match DESC,
                    matches DESC, key_match DESC,
                    recorded_world_time DESC, fact_id
                LIMIT 30
                """,
                params,
            )
        ).fetchall()
        for row in rows:
            fact = _fact(row[:-6])
            matches, key_match, person_match, _, _, best_distance = row[-6:]
            score = scored.get(fact.fact_id, (0.0, fact))[0]
            if best_distance is not None and 1 - best_distance > DEFAULT_MIN_SEMANTIC_SIMILARITY:
                score = 1 - best_distance
            relevance = score + matches / max(len(tokens), 1) + 0.2 * key_match + 0.3 * person_match
            scored[fact.fact_id] = (relevance, fact)
    ranked = sorted(
        scored.values(),
        key=lambda item: (
            not (item[1].subject == "self" and item[1].fact_key in slots),
            not (
                item[1].subject_person_id is not None
                and (not people or item[1].subject_person_id in people)
                and item[1].audience == current_audience
            ),
            -item[0],
            -item[1].recorded_world_time.timestamp(),
            item[1].fact_id,
        ),
    )
    return tuple(fact for _, fact in ranked[:12])


def _fact_subject_name(fact: BitemporalFact, profiles: Sequence[ScopedPersonProfile]) -> str:
    audience = fact.audience
    scene: TargetScene = "private" if audience.source_scene == SourceScene.PRIVATE else "group"
    members = frozenset(audience.audience_person_ids)
    profile = min(
        (
            profile
            for profile in profiles
            if profile.audience.is_general or is_visible_to(profile.audience, scene, members)
        ),
        key=lambda profile: (profile.audience != audience, profile.audience.scope_key),
        default=None,
    )
    return profile.display_name if profile is not None else fact.subject


def _render_recalled_facts(
    facts: Sequence[BitemporalFact],
    profiles: Sequence[ScopedPersonProfile],
    current_audience: AudiencePolicy,
) -> Iterator[tuple[str, AudiencePolicy]]:
    profiles_by_person: defaultdict[UUID, list[ScopedPersonProfile]] = defaultdict(list)
    name_owners: defaultdict[str, set[UUID]] = defaultdict(set)
    source_owners: defaultdict[tuple[str, str], set[UUID]] = defaultdict(set)

    def source_label(audience: AudiencePolicy) -> str:
        scene = _FACT_SOURCE_LABELS[audience.source_scene]
        return f"当前{scene}" if audience == current_audience else scene

    for profile in profiles:
        profiles_by_person[profile.person_id].append(profile)
        key = normalize_term(profile.display_name)
        name_owners[key].add(profile.person_id)
        source_owners[key, source_label(profile.audience)].add(profile.person_id)

    named_facts: list[tuple[BitemporalFact, str]] = []
    for fact in facts:
        person_id = fact.subject_person_id
        name = fact.subject
        if person_id is not None:
            name = _fact_subject_name(fact, profiles_by_person[person_id])
            key = normalize_term(name)
            name_owners[key].add(person_id)
            source_owners[key, source_label(fact.audience)].add(person_id)
        named_facts.append((fact, name))

    for fact, name in named_facts:
        person_id = fact.subject_person_id
        key = normalize_term(name)
        if person_id is not None and len(name_owners[key]) > 1:
            label = source_label(fact.audience)
            if len(source_owners[key, label]) > 1:
                label = f"{label}，人物 {person_id}"
            name = f"{name}（{label}）"
        yield (
            f"{name} · {_FACT_LABELS.get(fact.fact_key, fact.fact_key)}：{fact.value}",
            fact.audience,
        )


def _episode_with_max_similarity(
    episode: Episode, embeddings: Sequence[Sequence[float]]
) -> Episode:
    if episode.embedding is None:
        return episode
    similarity = max(cosine_similarity(vector, episode.embedding) for vector in embeddings)
    # With the unit query (1, 0), this unit vector gives the best cosine score to the
    # existing fusion ranker, which keeps one shared budget for each retrieval route.
    return replace(episode, embedding=(similarity, sqrt(1 - similarity**2)))


async def retrieve_context(
    tx: ChatTransaction,
    conversation_id: UUID,
    scene: TargetScene,
    members: frozenset[UUID],
    query_text: str,
    tokenizer: ChineseTokenizer,
    *,
    blank_fact_slots: tuple[BlankFactSlot, ...] | None = None,
    embedding: Sequence[float] | None = None,
    extra_embeddings: Sequence[Sequence[float]] = (),
    fingerprint: str | None = None,
    exact_scan_limit: int = 5000,
    counter: TokenCounter | None = None,
) -> MemoryContext:
    terms = await read_terms(tx)
    profile_rows = await (
        await tx.conn.execute(
            """
            SELECT person_id, visibility_scope, source_scene, audience_person_ids, p.display_name,
                aliases, profile_summary, people.status = 'active'
            FROM public.person_scoped_profiles p
            JOIN public.people USING (character_id, person_id)
            WHERE p.character_id = %s
            """,
            (tx.character_id,),
        )
    ).fetchall()
    scoped_profiles = tuple(
        (
            ScopedPersonProfile(row[0], policy_from_row(*row[1:4]), row[4], tuple(row[5]), row[6]),
            row[7],
        )
        for row in profile_rows
    )
    profiles = tuple(profile for profile, active in scoped_profiles if active)
    # Candidate IDs can anchor facts already recorded in this audience without
    # adding candidate profiles to the tokenizer or impressions.
    tokenizer.replace_base_dictionary(terms=terms, profiles=profiles)
    tokens = tokenizer.tokenize_for_conversation(
        query_text, conversation_id, scene, members, terms=terms, profiles=profiles
    )
    normalized = normalize_term(query_text)
    visible_profiles = tuple(
        (profile, active)
        for profile, active in scoped_profiles
        if is_visible_to(profile.audience, scene, members)
    )
    mentioned_profiles = tuple(
        (profile, active)
        for profile, active in visible_profiles
        if any(
            contains_normalized_term(normalize_term(name), normalized)
            for name in (profile.display_name, *profile.aliases)
        )
    )
    people = frozenset(profile.person_id for profile, active in mentioned_profiles if active)
    hints = parse_time_hints(query_text, tx.now)
    params = (tx.character_id, tx.now, sorted(members), sorted(members), scene)
    candidates: dict[UUID, Episode] = {}
    embeddings = (
        (embedding, *extra_embeddings) if embedding is not None else tuple(extra_embeddings)
    )
    vectors = tuple(map(vector_literal, embeddings))
    if vectors:
        await _check_fingerprint(tx, fingerprint, write=False)
    for vector in vectors:
        for row in await _vector_candidates(tx, params, vector, exact_scan_limit):
            candidates[row[0]] = _episode(row)

    columns = _EPISODE_COLUMNS if vectors else _EPISODE_WITHOUT_VECTOR

    async def collect(
        where: LiteralString, order: LiteralString, args: tuple[object, ...], limit: int
    ) -> None:
        rows = await (
            await tx.conn.execute(
                f"""
                SELECT {columns} FROM public.memory_episodes
                WHERE character_id = %s AND occurred_at <= %s AND {_VISIBLE} AND ({where})
                ORDER BY {order} occurred_at DESC, episode_id LIMIT %s
                """,
                (*params, *args, limit),
            )
        ).fetchall()
        for row in rows:
            candidates[row[0]] = _episode(row)

    if tokens:
        await collect(
            "search_tokens && %s::text[]",
            "(SELECT count(*) FROM unnest(search_tokens) AS token WHERE token = ANY(%s::text[])) DESC,",
            (sorted(tokens), sorted(tokens)),
            30,
        )
    if people:
        await collect(
            "person_ids && %s::uuid[]",
            "(SELECT count(*) FROM unnest(person_ids) AS person WHERE person = ANY(%s::uuid[])) DESC,",
            (sorted(people), sorted(people)),
            20,
        )
    for hint in hints:
        await collect("occurred_at >= %s AND occurred_at < %s", "", (hint.start, hint.end), 20)
    scoring_candidates: Iterable[Episode] = candidates.values()
    scoring_embedding = tuple(embeddings[0]) if embeddings else None
    if len(embeddings) > 1:
        scoring_candidates = (
            _episode_with_max_similarity(episode, embeddings) for episode in candidates.values()
        )
        scoring_embedding = (1.0, 0.0)
    ranked = retrieve_episodes(
        scoring_candidates,
        RetrievalQuery(query_text, scoring_embedding, people, tokens, hints),
        now=tx.now,
        target_scene=scene,
        current_members=members,
    )
    notes = await (
        await tx.conn.execute(
            """
            SELECT text, visibility_scope, source_scene, audience_person_ids
            FROM public.memory_self_notes WHERE character_id = %s
            ORDER BY created_world_time DESC LIMIT 10
            """,
            (tx.character_id,),
        )
    ).fetchall()
    impression_rows = await (
        await tx.conn.execute(
            """
            SELECT person_id, public_summary, private_summary FROM public.person_impressions
            WHERE character_id = %s AND person_id = ANY(%s::uuid[])
            """,
            (tx.character_id, sorted(members | people)),
        )
    ).fetchall()
    impressions = [
        ImpressionSummary(row[1], AudiencePolicy(VisibilityScope.PUBLIC, SourceScene.PUBLIC))
        for row in impression_rows
        if row[1]
    ]
    impressions.extend(
        ImpressionSummary(
            row[2], AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (row[0],))
        )
        for row in impression_rows
        if row[2]
    )
    impressions.extend(
        ImpressionSummary(f"{profile.display_name}：{profile.profile_summary}", profile.audience)
        for profile in profiles
        if profile.profile_summary and (profile.person_id in members or profile.person_id in people)
    )
    slots = blank_fact_slots
    if slots is None:
        slots = recognize_blank_fact_slots(
            query_text, character_names=(tx.config.character_pack.voice.display_name,)
        )
    fact_people = frozenset(profile.person_id for profile, _ in mentioned_profiles)
    facts = await _recall_facts(tx, scene, members, tokens, fact_people, vectors, slots)
    return assemble_memory_context(
        (
            replace(
                item,
                episode=replace(
                    candidates[item.episode.episode_id],
                    text=f"{item.episode.text} [episode_id={item.episode.episode_id}]",
                ),
            )
            for item in ranked
        ),
        now=tx.now,
        target_scene=scene,
        current_members=members,
        terms=select_prompt_terms(
            terms, scene, members, now=tx.now, settings=tx.config.runtime.memory_evolution
        ),
        notes=(SelfNarrative(row[0], policy_from_row(*row[1:])) for row in notes),
        impressions=impressions,
        facts=_render_recalled_facts(
            facts, [profile for profile, _ in visible_profiles], room_audience(scene, members)
        ),
        counter=counter,
    )
