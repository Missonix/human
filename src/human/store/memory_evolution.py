"""Persist source evidence and apply the frozen word and person projections."""

from collections import defaultdict
from collections.abc import Collection, Sequence
from datetime import datetime, timedelta
from typing import Literal
from urllib.parse import unquote, urlsplit
from uuid import UUID

from psycopg import AsyncConnection
from psycopg.rows import TupleRow

from human.core.events import EventType
from human.core.ids import new_id
from human.memory.evolution import (
    InboundObservation,
    PersonCandidate,
    candidate_person_bucket,
    evolve_terms,
    promote_people,
    resolve_inbound_sessions,
)
from human.memory.models import (
    AudiencePolicy,
    DigestOutput,
    PersonMention,
    ScopedPersonProfile,
    TermExposure,
    VisibilityScope,
)
from human.memory.privacy import PUBLIC_AUDIENCE
from human.memory.tokenizer import contains_normalized_term, normalize_term
from human.store.chat import ChatTransaction
from human.store.memory import facts_at, policy_from_row, policy_values, read_terms
from human.store.social import ensure_relationship
from human.world.feeds import rsshub_source_key

type _Connection = AsyncConnection[TupleRow]


async def _observations(
    tx: ChatTransaction, conversation_ids: Collection[UUID] | None = None
) -> tuple[InboundObservation, ...]:
    rows = await (
        await tx.conn.execute(
            """
            SELECT conversation_id, message_id, sent_world_time,
                   visibility_scope, source_scene, audience_person_ids
            FROM public.messages WHERE character_id = %s AND direction = 'inbound'
              AND sent_world_time <= %s
              AND (%s::uuid[] IS NULL OR conversation_id = ANY(%s::uuid[]))
            """,
            (
                tx.character_id,
                tx.now,
                None if conversation_ids is None else list(conversation_ids),
                None if conversation_ids is None else list(conversation_ids),
            ),
        )
    ).fetchall()
    return tuple(
        InboundObservation(row[0], row[1], row[2], policy_from_row(*row[3:])) for row in rows
    )


async def _save_exposure(
    conn: _Connection,
    character_id: UUID,
    term: str,
    policy: AudiencePolicy,
    source_kind: Literal["inbound_message", "public_source"],
    source_origin_key: str,
    source_item_id: str,
    session_key: str,
    excerpt_text: str,
    occurred_at: datetime,
    *,
    term_kind: Literal["word", "emoji"],
    meaning: str | None,
    character_fit: bool,
) -> None:
    normalized = normalize_term(term)
    if (
        not source_origin_key
        or not source_item_id
        or not contains_normalized_term(normalized, normalize_term(excerpt_text))
    ):
        return
    await conn.execute(
        """
        INSERT INTO public.learned_terms (
            character_id,term_id,term,normalized_term,scope_key,visibility_scope,source_scene,
            audience_person_ids,origin,status,term_kind,meaning,character_fit
        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,'learned','heard',%s,%s,%s)
        ON CONFLICT (character_id,normalized_term,scope_key) DO NOTHING
        """,
        (
            character_id,
            new_id(),
            term,
            normalized,
            policy.scope_key,
            *policy_values(policy),
            term_kind,
            meaning,
            character_fit,
        ),
    )
    await conn.execute(
        """
        WITH exposure AS (
            INSERT INTO public.term_exposures (
                character_id,term_id,source_kind,source_origin_key,source_item_id,session_key,
                excerpt_text,observed_world_time,is_public_source
            )
            SELECT character_id,term_id,%s,%s,%s,%s,%s,%s,%s
            FROM public.learned_terms
            WHERE character_id = %s AND normalized_term = %s AND scope_key = %s
              AND origin = 'learned'
            ON CONFLICT DO NOTHING
            RETURNING term_id,observed_world_time
        )
        UPDATE public.learned_terms t SET
            last_seen_world_time = GREATEST(t.last_seen_world_time, e.observed_world_time),
            character_fit = t.character_fit AND %s
        FROM exposure e WHERE t.character_id = %s AND t.term_id = e.term_id
        """,
        (
            source_kind,
            source_origin_key,
            source_item_id,
            session_key,
            excerpt_text,
            occurred_at,
            source_kind == "public_source",
            character_id,
            normalized,
            policy.scope_key,
            character_fit,
            character_id,
        ),
    )


async def record_public_term(
    conn: _Connection,
    character_id: UUID,
    *,
    term: str,
    source_origin_key: str,
    item_uid: str,
    excerpt_text: str,
    occurred_at: datetime,
    term_kind: Literal["word", "emoji"] = "word",
    meaning: str | None = None,
    character_fit: bool = True,
) -> None:
    """Record only from a verified public excerpt, independent of any private bucket."""
    origin, item = source_origin_key.strip(), item_uid.strip()
    await _save_exposure(
        conn,
        character_id,
        term,
        PUBLIC_AUDIENCE,
        "public_source",
        origin,
        item,
        origin,
        excerpt_text,
        occurred_at,
        term_kind=term_kind,
        meaning=meaning,
        character_fit=character_fit,
    )


async def _candidate_id(tx: ChatTransaction, name: str, policy: AudiencePolicy) -> UUID:
    normalized, scope = candidate_person_bucket(name, policy)
    row = await (
        await tx.conn.execute(
            """
            SELECT person_id FROM public.person_scoped_profiles
            WHERE character_id = %s AND normalized_display_name = %s AND scope_key = %s
            """,
            (tx.character_id, normalized, scope),
        )
    ).fetchone()
    if row is not None:
        person_id: UUID = row[0]
        return person_id
    person_id = new_id()
    await tx.conn.execute(
        """
        INSERT INTO public.people (character_id, person_id, display_name, entity_kind, origin, status)
        VALUES (%s,%s,%s,'npc','mentioned','candidate')
        """,
        (tx.character_id, person_id, name),
    )
    await tx.conn.execute(
        """
        INSERT INTO public.person_scoped_profiles (
            character_id,person_id,scope_key,visibility_scope,source_scene,
            audience_person_ids,display_name,normalized_display_name
        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
        """,
        (tx.character_id, person_id, scope, *policy_values(policy), name, normalized),
    )
    return person_id


async def apply_digest_evolution(
    tx: ChatTransaction,
    conversation_id: UUID,
    policy: AudiencePolicy,
    output: DigestOutput,
    allowed_ids: Collection[UUID],
) -> dict[str, UUID]:
    if policy.visibility_scope != VisibilityScope.AUDIENCE or not allowed_ids:
        return {}
    rows = await (
        await tx.conn.execute(
            """
            SELECT message_id, content FROM public.messages
            WHERE character_id = %s AND conversation_id = %s AND direction = 'inbound'
              AND message_id = ANY(%s::uuid[])
            """,
            (tx.character_id, conversation_id, list(allowed_ids)),
        )
    ).fetchall()
    content: dict[UUID, str] = dict(rows)
    observations = await _observations(tx, (conversation_id,))
    sessions = resolve_inbound_sessions(
        observations, as_of=tx.now, settings=tx.config.runtime.memory_evolution
    )
    trusted = {
        message_id: membership
        for message_id, membership in sessions.items()
        if message_id in content and membership.observation.audience == policy
    }

    for draft in output.terms:
        for mid in set(draft.source_message_ids) & trusted.keys():
            membership = trusted[mid]
            await _save_exposure(
                tx.conn,
                tx.character_id,
                draft.term,
                policy,
                "inbound_message",
                str(conversation_id),
                str(mid),
                membership.session_key,
                content[mid],
                membership.observation.observed_world_time,
                term_kind=draft.term_kind,
                meaning=draft.meaning,
                character_fit=draft.character_fit,
            )

    mentioned: dict[str, UUID] = {}
    for mention in output.person_mentions:
        normalized = normalize_term(mention.display_name)
        sources = [
            mid
            for mid in set(mention.source_message_ids) & trusted.keys()
            if contains_normalized_term(normalized, normalize_term(content[mid]))
        ]
        if not sources:
            continue
        person_id = await _candidate_id(tx, mention.display_name, policy)
        mentioned[normalized] = person_id
        for mid in sources:
            membership = trusted[mid]
            await tx.conn.execute(
                """
                INSERT INTO public.person_mentions (
                    character_id,person_id,scope_key,source_message_id,session_key,observed_world_time
                ) VALUES (%s,%s,%s,%s,%s,%s)
                ON CONFLICT DO NOTHING
                """,
                (
                    tx.character_id,
                    person_id,
                    policy.scope_key,
                    mid,
                    membership.session_key,
                    membership.observation.observed_world_time,
                ),
            )
    if mentioned:
        # A late inbound can connect previously independent rounds.
        evidence = await (
            await tx.conn.execute(
                """
                SELECT person_id,source_message_id,observed_world_time,session_key
                FROM public.person_mentions
                WHERE character_id = %s AND person_id = ANY(%s::uuid[]) AND scope_key = %s
                """,
                (tx.character_id, sorted(set(mentioned.values())), policy.scope_key),
            )
        ).fetchall()
        by_person: defaultdict[UUID, list[tuple[datetime, str]]] = defaultdict(list)
        for person_id, mid, at, key in evidence:
            by_person[person_id].append((at, sessions[mid].session_key if mid in sessions else key))
        for person_id, own in by_person.items():
            await tx.conn.execute(
                """
                UPDATE public.person_scoped_profiles SET
                    mention_count = %s,mention_sessions = %s,last_mentioned_world_time = %s
                WHERE character_id = %s AND person_id = %s AND scope_key = %s
                """,
                (
                    len(own),
                    len({key for _, key in own}),
                    max(at for at, _ in own),
                    tx.character_id,
                    person_id,
                    policy.scope_key,
                ),
            )
    return mentioned


async def _recent_events(tx: ChatTransaction, event: EventType) -> tuple[datetime, ...]:
    rows = await (
        await tx.conn.execute(
            """
            SELECT world_time FROM public.domain_events
            WHERE character_id = %s AND event_type = %s
              AND world_time > %s AND world_time <= %s
            """,
            (tx.character_id, event, tx.now - timedelta(days=7), tx.now),
        )
    ).fetchall()
    return tuple(row[0] for row in rows)


async def _update_terms(tx: ChatTransaction, observations: Sequence[InboundObservation]) -> None:
    terms = tuple(term for term in await read_terms(tx) if term.origin == "learned")
    if not terms:
        return
    policies = {term.term_id: term.audience for term in terms}
    rows = await (
        await tx.conn.execute(
            """
            SELECT term_id, source_kind, source_origin_key, source_item_id, session_key,
                   excerpt_text, observed_world_time, is_public_source
            FROM public.term_exposures WHERE character_id = %s
            """,
            (tx.character_id,),
        )
    ).fetchall()
    exposures = []
    current_source = rsshub_source_key(tx.config.runtime.rsshub_route)
    route = current_source.removeprefix("rsshub:")
    for term_id, kind, origin, item, session, excerpt, observed, public in rows:
        policy = policies.get(term_id)
        if policy is None:
            continue
        if kind == "public_source" and origin.startswith(("http://", "https://")):
            # Legacy RSSHub evidence does not record the mirror's mount path separately.
            # Recover only a verifiable configured route and keep the original row for audit.
            path = "/".join(part for part in unquote(urlsplit(origin).path).split("/") if part)
            if path != route and not path.endswith("/" + route):
                continue
            origin = current_source
        exposures.append(
            TermExposure(term_id, policy, kind, origin, item, session, excerpt, observed, public)
        )
    fit = await (
        await tx.conn.execute(
            """
            SELECT term_id FROM public.learned_terms
            WHERE character_id = %s AND origin = 'learned' AND character_fit
            """,
            (tx.character_id,),
        )
    ).fetchall()
    for change in evolve_terms(
        terms,
        exposures,
        role_fit_term_ids={row[0] for row in fit},
        recent_adoptions=await _recent_events(tx, EventType.TERM_ADOPTED),
        now=tx.now,
        inbound_observations=observations,
        settings=tx.config.runtime.memory_evolution,
    ):
        term = change.term
        await tx.conn.execute(
            """
            UPDATE public.learned_terms SET status = %s, example_text = %s,
                last_seen_world_time = %s, adopted_at = %s, faded_at = %s
            WHERE character_id = %s AND term_id = %s
            """,
            (
                term.status,
                term.example_text,
                term.last_seen_world_time,
                term.adopted_at,
                term.faded_at,
                tx.character_id,
                term.term_id,
            ),
        )
        if change.event is not None:
            await tx.event(change.event, term_id=str(term.term_id))


async def _update_people(tx: ChatTransaction, observations: Sequence[InboundObservation]) -> None:
    rows = await (
        await tx.conn.execute(
            """
            SELECT p.person_id,p.visibility_scope,p.source_scene,p.audience_person_ids,
                   p.display_name,p.aliases,p.profile_summary,p.mention_count,p.mention_sessions,
                   p.last_mentioned_world_time
            FROM public.person_scoped_profiles p JOIN public.people e USING (character_id,person_id)
            WHERE p.character_id = %s AND e.origin = 'mentioned' AND e.status = 'candidate'
            """,
            (tx.character_id,),
        )
    ).fetchall()
    profiles = {
        row[0]: ScopedPersonProfile(
            row[0], policy_from_row(*row[1:4]), row[4], tuple(row[5]), *row[6:]
        )
        for row in rows
    }
    if not profiles:
        return
    rows = await (
        await tx.conn.execute(
            """
            SELECT person_id,source_message_id,session_key,observed_world_time
            FROM public.person_mentions WHERE character_id = %s AND person_id = ANY(%s::uuid[])
            """,
            (tx.character_id, list(profiles)),
        )
    ).fetchall()
    mentions = [PersonMention(row[0], profiles[row[0]].audience, *row[1:]) for row in rows]
    for change in promote_people(
        (PersonCandidate(profile) for profile in profiles.values()),
        mentions,
        await facts_at(tx, tx.now, tx.now),
        recent_promotions=await _recent_events(tx, EventType.PERSON_PROMOTED),
        now=tx.now,
        inbound_observations=observations,
        settings=tx.config.runtime.memory_evolution,
    ):
        profile = change.candidate.profile
        await tx.conn.execute(
            """
            UPDATE public.person_scoped_profiles
            SET mention_count = %s, mention_sessions = %s, last_mentioned_world_time = %s,
                promoted_at = COALESCE(promoted_at, %s)
            WHERE character_id = %s AND person_id = %s AND scope_key = %s
            """,
            (
                profile.mention_count,
                profile.mention_sessions,
                profile.last_mentioned_world_time,
                tx.now if change.event is not None else None,
                tx.character_id,
                profile.person_id,
                profile.audience.scope_key,
            ),
        )
        if change.event is not None:
            await ensure_relationship(
                tx.conn, tx.character_id, profile.person_id, tx.now, config=tx.config.runtime.social
            )
            await tx.conn.execute(
                "UPDATE public.people SET status = 'active' WHERE character_id = %s AND person_id = %s",
                (tx.character_id, profile.person_id),
            )
            await tx.event(change.event, person_id=str(profile.person_id))


async def apply_bedtime_evolution(tx: ChatTransaction) -> None:
    observations = await _observations(tx)
    await _update_terms(tx, observations)
    await _update_people(tx, observations)
