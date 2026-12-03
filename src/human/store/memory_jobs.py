"""Durable memory work and its single-writer application."""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from functools import cache
from typing import Any, cast
from uuid import UUID

from psycopg import AsyncConnection
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from human.core.clock import TZ
from human.core.errors import ConfigError
from human.core.ids import new_id
from human.memory.models import (
    AudiencePolicy,
    BitemporalFact,
    ConsolidateOutput,
    DigestOutput,
    Episode,
    EpisodeDraft,
    FactDraft,
    MemoryJob,
    SourceScene,
    TargetScene,
)
from human.memory.privacy import (
    PUBLIC_AUDIENCE,
    UNKNOWN_AUDIENCE,
    can_supply_memory,
    group_by_audience,
    intersect_audiences,
    is_visible_to,
    require_self_narrative,
)
from human.memory.promises_logic import (
    DIGEST_MAX_MESSAGES,
    DigestMessage,
    digest_due,
    freeze_digest_batch,
)
from human.memory.tokenizer import ChineseTokenizer, normalize_term
from human.promises.store import apply_digest_commitments
from human.store.chat import ChatTransaction, reference_context
from human.store.memory import (
    backfill_embedding,
    consolidate_strength,
    insert_episode,
    policy_from_row,
    policy_values,
    revise_fact_timeline,
)
from human.store.memory_evolution import apply_bedtime_evolution, apply_digest_evolution
from human.store.social import apply_message_signal

type _Connection = AsyncConnection[TupleRow]

_COOLDOWN = timedelta(hours=6)
_MAX_ATTEMPTS = 5
_ACTIVE_JOB = "status IN ('queued', 'running', 'done')"
_BLOCKED_ROOM = """
    SELECT 1 FROM public.conversations c JOIN public.relationships r
      ON r.character_id = c.character_id AND r.person_id = c.peer_person_id
    WHERE c.character_id = %s AND c.conversation_id = %s
      AND c.kind = 'private' AND r.stage = 'blocked'
"""
_SENDER_REFERENCES = frozenset(
    ("对方", "用户", "发言人", "发送者", "发送人", "发信人", "sender", "speaker", "user")
)


@cache
def _baseline_tokenizer() -> ChineseTokenizer:
    # Stored tokens keep the stable, uncustomized lexemes. Scoped dictionaries
    # are applied only while querying a permitted conversation.
    return ChineseTokenizer()


@dataclass(frozen=True, slots=True)
class MemoryWork:
    job: MemoryJob
    payload: dict[str, Any]
    fixed_system_prefix: str


@dataclass(frozen=True, slots=True)
class _DigestMessage:
    seq: int
    message_id: UUID
    direction: str
    text: str
    sent_world_time: datetime
    sender_person_id: UUID | None
    audience: AudiencePolicy

    def prompt(self) -> dict[str, object]:
        return {
            "message_id": str(self.message_id),
            "direction": self.direction,
            "text": self.text,
            "sent_world_time": self.sent_world_time.astimezone(TZ).isoformat(),
            "sender_person_id": (
                str(self.sender_person_id) if self.sender_person_id is not None else None
            ),
        }


def audience_payload(policy: AudiencePolicy) -> dict[str, object]:
    return {
        "visibility_scope": policy.visibility_scope,
        "source_scene": policy.source_scene,
        "audience_person_ids": [str(person_id) for person_id in policy.audience_person_ids],
    }


def payload_audience(payload: Mapping[str, Any]) -> AudiencePolicy:
    return policy_from_row(
        payload["visibility_scope"],
        payload["source_scene"],
        [UUID(item) for item in payload["audience_person_ids"]],
    )


async def _queue_job(
    conn: _Connection,
    character_id: UUID,
    kind: str,
    dedupe_key: str,
    payload: dict[str, object],
    now: datetime,
    conversation_id: UUID | None = None,
) -> bool:
    inserted = await conn.execute(
        """
        INSERT INTO public.memory_jobs
            (job_id, character_id, kind, conversation_id, dedupe_key, status,
             due_world_time, created_world_time, payload)
        VALUES (%s, %s, %s, %s, %s, 'queued', %s, %s, %s)
        ON CONFLICT DO NOTHING
        """,
        (new_id(), character_id, kind, conversation_id, dedupe_key, now, now, Jsonb(payload)),
    )
    return inserted.rowcount == 1


async def refresh_digest_alarm(tx: ChatTransaction, conversation_id: UUID) -> None:
    """Recalculate an idle alarm from receipt times, including a late outbound confirmation."""
    await _refresh_digest_alarm(tx.conn, tx.character_id, conversation_id, tx.now)


async def _refresh_digest_alarm(
    conn: _Connection, character_id: UUID, conversation_id: UUID, now: datetime
) -> None:
    if await _delete_blocked_digest_alarm(conn, character_id, conversation_id):
        return
    await conn.execute(
        """
        INSERT INTO public.conversation_digest_cursors (character_id, conversation_id)
        VALUES (%s, %s) ON CONFLICT DO NOTHING
        """,
        (character_id, conversation_id),
    )
    row = await (
        await conn.execute(
            """
            UPDATE public.conversation_digest_cursors c
            SET pending_count = m.count, first_pending_world_time = m.first_at,
                last_pending_world_time = m.last_at
            FROM (
                SELECT count(*) AS count, min(received_world_time) AS first_at,
                       max(received_world_time) AS last_at, min(ingest_seq) AS first_seq
                FROM public.messages
                WHERE character_id = %s AND conversation_id = %s
                  AND ingest_seq > (
                      SELECT last_digested_ingest_seq FROM public.conversation_digest_cursors
                      WHERE character_id = %s AND conversation_id = %s
                  )
            ) m
            WHERE c.character_id = %s AND c.conversation_id = %s
            RETURNING c.pending_count, c.first_pending_world_time, c.last_pending_world_time,
                      c.last_digest_world_time, c.retry_after_world_time,
                      m.first_seq <= c.force_through_ingest_seq
            """,
            (character_id, conversation_id) * 3,
        )
    ).fetchone()
    assert row is not None
    count, first, last, last_digest, retry_after, forced = row
    if count == 0:
        await conn.execute(
            """
            DELETE FROM public.memory_alarms WHERE character_id = %s AND conversation_id = %s
            """,
            (character_id, conversation_id),
        )
        return
    due = (
        now
        if forced
        else digest_due(
            now=now,
            pending_count=count,
            first_pending_world_time=first,
            last_pending_world_time=last,
            last_digest_world_time=last_digest,
        )
    )
    assert due is not None
    if retry_after is not None:
        due = max(due, retry_after)
    await conn.execute(
        """
        INSERT INTO public.memory_alarms (character_id, conversation_id, due_world_time)
        VALUES (%s, %s, %s)
        ON CONFLICT (character_id, conversation_id) DO UPDATE
        SET due_world_time = EXCLUDED.due_world_time
        """,
        (character_id, conversation_id, due),
    )


async def _delete_blocked_digest_alarm(
    conn: _Connection, character_id: UUID, conversation_id: UUID
) -> bool:
    params = (character_id, conversation_id)
    if await (await conn.execute(_BLOCKED_ROOM, params)).fetchone() is None:
        return False
    await conn.execute(
        "DELETE FROM public.memory_alarms WHERE character_id = %s AND conversation_id = %s",
        params,
    )
    return True


def _has_result_vectors(kind: str, result: Mapping[str, Any]) -> bool:
    if kind == "embed_backfill":
        return result.get("embedding") is not None
    if kind == "digest":
        return result.get("vectors") is not None or result.get("fact_vectors") is not None
    return any(product.get("vectors") is not None for product in result.get("products", ()))


async def _requeue_unmatched_vectors(
    tx: ChatTransaction,
    job_id: UUID,
    kind: str,
    result: Mapping[str, Any],
    fingerprint: str | None,
) -> bool:
    if not _has_result_vectors(kind, result):
        return False
    row = await (
        await tx.conn.execute(
            "SELECT embedding_fingerprint FROM public.character_state WHERE character_id = %s",
            (tx.character_id,),
        )
    ).fetchone()
    assert row is not None
    (pinned,) = row
    saved = result.get("fingerprint")
    if fingerprint and saved == fingerprint and (pinned is None or pinned == fingerprint):
        return False
    if pinned is not None:
        raise ConfigError(
            f"嵌入指纹不匹配，已存 {pinned!r}，当前 {fingerprint!r}，作业结果 {saved!r}。"
        )
    await tx.conn.execute(
        """
        UPDATE public.memory_jobs SET status = 'queued', result = NULL,
            attempt_count = 0, due_world_time = %s, applied_world_time = NULL, last_error = NULL
        WHERE character_id = %s AND job_id = %s AND status = 'done'
        """,
        (tx.now, tx.character_id, job_id),
    )
    return True


async def recover_memory_jobs(
    tx: ChatTransaction, *, embedding_fingerprint: str | None = None
) -> None:
    """Retry interrupted workers; retain saved results and batch boundaries."""
    episodes = await (
        await tx.conn.execute(
            """
            SELECT episode_id, text FROM public.memory_episodes
            WHERE character_id = %s AND source_effect_key LIKE 'block:%%'
              AND cardinality(search_tokens) = 0 AND text <> ''
            """,
            (tx.character_id,),
        )
    ).fetchall()
    if episodes:
        tokenizer = _baseline_tokenizer()
        async with tx.conn.cursor() as cursor:
            await cursor.executemany(
                """
                UPDATE public.memory_episodes SET search_tokens = %s
                WHERE character_id = %s AND episode_id = %s AND cardinality(search_tokens) = 0
                """,
                [
                    (sorted(tokens), tx.character_id, episode_id)
                    for episode_id, text in episodes
                    if (tokens := tokenizer.tokenize(text))
                ],
            )
    await tx.conn.execute(
        """
        UPDATE public.memory_jobs SET status = 'queued', attempt_count = GREATEST(attempt_count - 1, 0)
        WHERE character_id = %s AND status = 'running'
        """,
        (tx.character_id,),
    )
    finished = await (
        await tx.conn.execute(
            """
            SELECT job_id,kind,result FROM public.memory_jobs
            WHERE character_id = %s AND status = 'done'
            """,
            (tx.character_id,),
        )
    ).fetchall()
    for job_id, kind, result in finished:
        await _requeue_unmatched_vectors(tx, job_id, kind, result, embedding_fingerprint)
    await _queue_next_consolidation(tx.conn, tx.character_id, tx.now)
    rows = await (
        await tx.conn.execute(
            "SELECT conversation_id FROM public.conversations WHERE character_id = %s",
            (tx.character_id,),
        )
    ).fetchall()
    for (conversation_id,) in rows:
        await refresh_digest_alarm(tx, conversation_id)


_ALARM_DUE = f"""
    SELECT a.conversation_id, a.due_world_time FROM public.memory_alarms a
    WHERE a.character_id = %s
      AND NOT EXISTS (
          SELECT 1 FROM public.memory_jobs
          WHERE character_id = a.character_id AND conversation_id = a.conversation_id
            AND kind = 'digest' AND {_ACTIVE_JOB}
      )
"""


async def next_memory_due(tx: ChatTransaction, *, enable_backfill: bool = True) -> datetime | None:
    row = await (
        await tx.conn.execute(
            f"""
            SELECT least(
                (SELECT min(due_world_time) FROM ({_ALARM_DUE}) AS alarms),
                (SELECT min(due_world_time) FROM public.memory_jobs
                 WHERE character_id = %s AND status IN ('queued', 'done')
                   AND (status = 'done' OR %s OR kind <> 'embed_backfill'))
            )
            """,
            (tx.character_id, tx.character_id, enable_backfill),
        )
    ).fetchone()
    assert row is not None
    return cast(datetime | None, row[0])


async def _digest_messages(
    tx: ChatTransaction, conversation_id: UUID, expected: int
) -> list[_DigestMessage]:
    rows = await (
        await tx.conn.execute(
            """
            SELECT ingest_seq, message_id, direction, content, sent_world_time, sender_person_id,
                   visibility_scope, source_scene, audience_person_ids
            FROM public.messages
            WHERE character_id = %s AND conversation_id = %s AND ingest_seq > %s
            ORDER BY ingest_seq LIMIT %s
            """,
            (tx.character_id, conversation_id, expected, DIGEST_MAX_MESSAGES),
        )
    ).fetchall()
    references = await reference_context(tx.conn, tx.character_id, [row[1] for row in rows])
    messages: list[_DigestMessage] = []
    for seq, mid, direction, text, at, sender, scope, source, ids in rows:
        effective = references.audience_for(mid) or UNKNOWN_AUDIENCE
        # A membership change cuts the batch even when references narrow both sides alike.
        if rows[0][6:] != (scope, source, ids):
            break
        if can_supply_memory(effective):
            text = references.render(text, mid)
        else:
            text = ""
        messages.append(_DigestMessage(seq, mid, direction, text, at, sender, effective))
    return messages


async def _digest_commitment_handles(
    tx: ChatTransaction, conversation_id: UUID, policy: AudiencePolicy
) -> dict[str, dict[str, object]]:
    if policy.source_scene != SourceScene.PRIVATE:
        return {}
    rows = await (
        await tx.conn.execute(
            """
            SELECT promise_id, run_seq, topic, due_world_time, status, kind
            FROM public.promises
            WHERE character_id = %s AND conversation_id = %s AND person_id = %s
              AND status IN ('pending', 'asking', 'awaiting')
            ORDER BY due_world_time, promise_id
            """,
            (tx.character_id, conversation_id, policy.audience_person_ids[0]),
        )
    ).fetchall()
    return {
        f"A{index}": {
            "promise_id": str(pid),
            "run_seq": run,
            "topic": topic,
            "due": due.isoformat(),
            "status": status,
            "kind": kind,
        }
        for index, (pid, run, topic, due, status, kind) in enumerate(rows, 1)
    }


async def _queue_digest(tx: ChatTransaction, conversation_id: UUID) -> None:
    if await _delete_blocked_digest_alarm(tx.conn, tx.character_id, conversation_id):
        return
    row = await (
        await tx.conn.execute(
            """
            SELECT last_digested_ingest_seq FROM public.conversation_digest_cursors
            WHERE character_id = %s AND conversation_id = %s FOR UPDATE
            """,
            (tx.character_id, conversation_id),
        )
    ).fetchone()
    assert row is not None
    expected = row[0]
    # Retry the exact frozen batch, even if new input would extend its former upper bound.
    retried = await tx.conn.execute(
        """
        UPDATE public.memory_jobs
        SET status = 'queued', due_world_time = %s, attempt_count = 0, applied_world_time = NULL
        WHERE job_id = (
            SELECT job_id FROM public.memory_jobs
            WHERE character_id = %s AND conversation_id = %s AND kind = 'digest'
              AND status = 'failed' AND payload->>'expected_prev_seq' = %s
            ORDER BY finished_world_time DESC LIMIT 1
        )
        """,
        (tx.now, tx.character_id, conversation_id, str(expected)),
    )
    if retried.rowcount:
        return
    messages = await _digest_messages(tx, conversation_id, expected)
    batch = freeze_digest_batch(
        conversation_id,
        expected,
        (DigestMessage(conversation_id, row.seq, row.audience) for row in messages),
    )
    if batch is None:
        await refresh_digest_alarm(tx, conversation_id)
        return
    policy = batch.audience
    await _queue_job(
        tx.conn,
        tx.character_id,
        "digest",
        batch.dedupe_key,
        {
            "expected_prev_seq": batch.expected_prev_seq,
            "to_ingest_seq": batch.to_ingest_seq,
            "messages": [row.prompt() for row in messages[: len(batch.message_seqs)]]
            if batch.can_supply
            else [],
            "audience": audience_payload(policy),
            "commitment_handles": await _digest_commitment_handles(tx, conversation_id, policy),
        },
        tx.now,
        conversation_id,
    )


async def claim_memory_job(
    tx: ChatTransaction, *, enable_backfill: bool = True
) -> MemoryWork | None:
    alarm = await (
        await tx.conn.execute(
            f"""
            SELECT conversation_id FROM ({_ALARM_DUE}) AS alarms
            WHERE due_world_time <= %s ORDER BY due_world_time, conversation_id LIMIT 1
            """,
            (tx.character_id, tx.now),
        )
    ).fetchone()
    if alarm is not None:
        await _queue_digest(tx, alarm[0])
    row = await (
        await tx.conn.execute(
            """
            UPDATE public.memory_jobs SET status = 'running', attempt_count = attempt_count + 1
            WHERE job_id = (
                SELECT job_id FROM public.memory_jobs
                WHERE character_id = %s AND status = 'queued' AND due_world_time <= %s
                  AND (%s OR kind <> 'embed_backfill')
                ORDER BY kind = 'embed_backfill', due_world_time, kind = 'consolidate', job_id
                LIMIT 1 FOR UPDATE
            )
            RETURNING job_id, kind, dedupe_key, due_world_time, conversation_id, status,
                      attempt_count, finished_world_time, applied_world_time, payload
            """,
            (tx.character_id, tx.now, enable_backfill),
        )
    ).fetchone()
    if row is None:
        return None
    return MemoryWork(
        MemoryJob(*row[:-1]), row[-1], tx.config.character_pack.voice.fixed_system_prefix
    )


async def finish_memory_job(
    tx: ChatTransaction,
    work: MemoryWork,
    result: dict[str, object] | None,
    *,
    error: str | None = None,
) -> None:
    """Worker result publication. Cursor, products and effects are committed by Life."""
    job = work.job
    failed = result is None and job.attempt_count >= _MAX_ATTEMPTS
    if result is None:
        status = "failed" if failed else "queued"
        due = tx.now + timedelta(minutes=2 ** (job.attempt_count - 1))
    else:
        status = "done"
        due = job.due_world_time
    await tx.conn.execute(
        """
        UPDATE public.memory_jobs SET status = %s, due_world_time = %s,
            result = %s, finished_world_time = %s, last_error = %s
        WHERE character_id = %s AND job_id = %s AND status = 'running' AND attempt_count = %s
        """,
        (
            status,
            due,
            Jsonb(result) if result is not None else None,
            tx.now,
            error,
            tx.character_id,
            job.job_id,
            job.attempt_count,
        ),
    )


async def queue_sleep_consolidation(
    conn: _Connection, character_id: UUID, now: datetime, wake_day: date, triggered_at: datetime
) -> None:
    """Request the tail digest and remember this sleep even if prior work is active."""
    key = f"consolidate:{wake_day}"
    inserted = await conn.execute(
        """
        INSERT INTO public.pending_consolidations (character_id,wake_day,triggered_at)
        SELECT %s,%s,%s
        WHERE NOT EXISTS (
            SELECT 1 FROM public.memory_jobs WHERE character_id = %s AND dedupe_key = %s
        )
        ON CONFLICT DO NOTHING
        """,
        (character_id, wake_day, triggered_at, character_id, key),
    )
    if inserted.rowcount == 0:
        return
    # Replay can dispatch a historical sleep alarm after newer messages have arrived.
    rows = await (
        await conn.execute(
            """
            UPDATE public.conversation_digest_cursors c
            SET force_through_ingest_seq = GREATEST(c.force_through_ingest_seq, m.last_seq)
            FROM (
                SELECT conversation_id, max(ingest_seq) AS last_seq FROM public.messages
                WHERE character_id = %s AND received_world_time <= %s
                GROUP BY conversation_id
            ) m
            WHERE c.character_id = %s AND c.conversation_id = m.conversation_id
              AND c.last_digested_ingest_seq < m.last_seq
            RETURNING c.conversation_id
            """,
            (character_id, triggered_at, character_id),
        )
    ).fetchall()
    for (conversation_id,) in rows:
        await _refresh_digest_alarm(conn, character_id, conversation_id, now)
    await _queue_next_consolidation(conn, character_id, now)


async def _queue_next_consolidation(conn: _Connection, character_id: UUID, now: datetime) -> None:
    pending = await (
        await conn.execute(
            f"""
            SELECT wake_day,triggered_at FROM public.pending_consolidations
            WHERE character_id = %s AND NOT EXISTS (
                SELECT 1 FROM public.memory_jobs WHERE character_id = %s
                  AND kind = 'consolidate' AND {_ACTIVE_JOB}
            )
            ORDER BY triggered_at,wake_day LIMIT 1 FOR UPDATE
            """,
            (character_id, character_id),
        )
    ).fetchone()
    if pending is None:
        return
    wake_day, triggered_at = pending
    sources = await (
        await conn.execute(
            """
            SELECT episode_id, text, occurred_at, person_ids,
                   visibility_scope, source_scene, audience_person_ids
            FROM public.memory_episodes
            WHERE character_id = %s AND occurred_at <= %s AND consolidated_at IS NULL
            ORDER BY occurred_at, episode_id
            """,
            (character_id, triggered_at),
        )
    ).fetchall()
    buckets = group_by_audience(sources, lambda row: policy_from_row(*row[4:7]))
    queued = await _queue_job(
        conn,
        character_id,
        "consolidate",
        f"consolidate:{wake_day}",
        {
            "wake_day": wake_day.isoformat(),
            "triggered_at": triggered_at.astimezone(TZ).isoformat(),
            "episode_ids": [str(row[0]) for row in sources],
            "buckets": [
                {
                    "audience": audience_payload(policy),
                    "episodes": [
                        {
                            "episode_id": str(eid),
                            "text": body,
                            "occurred_at": at.astimezone(TZ).isoformat(),
                            "person_ids": [str(person_id) for person_id in people],
                        }
                        for eid, body, at, people, *_ in episodes
                    ],
                }
                for policy, episodes in buckets.items()
            ],
        },
        now,
    )
    if queued:
        await conn.execute(
            "DELETE FROM public.pending_consolidations WHERE character_id = %s AND wake_day = %s",
            (character_id, wake_day),
        )


async def _queue_episode_embedding(
    conn: _Connection,
    character_id: UUID,
    episode_id: UUID,
    text: str,
    now: datetime,
    *,
    revision: UUID | None = None,
) -> None:
    key = f"embedding:{episode_id}" if revision is None else f"embedding:{episode_id}:{revision}"
    await _queue_job(
        conn,
        character_id,
        "embed_backfill",
        key,
        {"episode_id": str(episode_id), "text": text},
        now,
    )


async def record_episode_source(
    conn: _Connection,
    character_id: UUID,
    *,
    effect_key: str,
    text: str,
    occurred_at: datetime,
    audience: AudiencePolicy,
    now: datetime,
    source_origin_key: str | None = None,
    item_uid: str | None = None,
    excerpt_text: str | None = None,
    replace_text: bool = False,
) -> None:
    """Record a completed world effect and queue its vector in the same transaction."""
    if not can_supply_memory(audience):
        if replace_text:
            await conn.execute(
                """
                UPDATE public.memory_episodes
                SET text = %s, search_tokens = '{}', person_ids = '{}',
                    visibility_scope = %s, source_scene = %s, audience_person_ids = %s,
                    embedding = NULL, consolidated_at = NULL, is_public_source = false
                WHERE character_id = %s AND source_effect_key = %s
                """,
                (text, *policy_values(audience), character_id, effect_key),
            )
        return
    episode_id = new_id()
    saved = await (
        await conn.execute(
            """
            INSERT INTO public.memory_episodes AS episode (
                character_id,episode_id,text,occurred_at,base_at,source_effect_key,search_tokens,
                visibility_scope,source_scene,audience_person_ids,person_ids,
                source_origin_key,item_uid,excerpt_text,is_public_source
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (character_id,source_effect_key) DO UPDATE SET
                text = EXCLUDED.text, search_tokens = EXCLUDED.search_tokens,
                visibility_scope = EXCLUDED.visibility_scope, source_scene = EXCLUDED.source_scene,
                audience_person_ids = EXCLUDED.audience_person_ids, person_ids = EXCLUDED.person_ids,
                embedding = NULL, consolidated_at = NULL
            WHERE %s AND (episode.text, episode.visibility_scope, episode.source_scene,
                episode.audience_person_ids) IS DISTINCT FROM
                (EXCLUDED.text, EXCLUDED.visibility_scope, EXCLUDED.source_scene,
                EXCLUDED.audience_person_ids)
            RETURNING episode_id
            """,
            (
                character_id,
                episode_id,
                text,
                occurred_at,
                occurred_at,
                effect_key,
                sorted(_baseline_tokenizer().tokenize(text)),
                *policy_values(audience),
                list(audience.audience_person_ids),
                source_origin_key,
                item_uid,
                excerpt_text,
                audience == PUBLIC_AUDIENCE
                and bool(source_origin_key and item_uid and excerpt_text),
                replace_text,
            ),
        )
    ).fetchone()
    if saved is not None:
        (saved_id,) = saved
        await _queue_episode_embedding(
            conn,
            character_id,
            saved_id,
            text,
            now,
            revision=episode_id if saved_id != episode_id else None,
        )


async def _insert_drafts(
    tx: ChatTransaction,
    key: str,
    drafts: Sequence[EpisodeDraft],
    policy: AudiencePolicy,
    person_ids: set[UUID],
    vectors: Sequence[Sequence[float]] | None,
    fingerprint: str | None,
    *,
    consolidated: bool = False,
) -> None:
    tokenizer = _baseline_tokenizer()
    for index, draft in enumerate(drafts):
        episode_id = new_id()
        inserted = await insert_episode(
            tx,
            Episode(
                episode_id,
                draft.text,
                min(draft.occurred_at, tx.now),
                policy,
                draft.importance,
                draft.emotion_intensity,
                tokenizer.tokenize(draft.text),
                (frozenset(draft.person_ids) & person_ids)
                if draft.person_ids
                else frozenset(person_ids),
                embedding=tuple(vectors[index]) if vectors is not None else None,
                source_effect_key=f"{key}:episode:{index}",
            ),
            fingerprint=fingerprint,
        )
        if inserted and vectors is None:
            await _queue_episode_embedding(tx.conn, tx.character_id, episode_id, draft.text, tx.now)
        if consolidated and inserted:
            # A newly generated reflection is already consolidated and must not generate
            # another reflection by becoming its own input on every subsequent night.
            await tx.conn.execute(
                """
                UPDATE public.memory_episodes SET consolidated_at = %s
                WHERE character_id = %s AND episode_id = %s
                """,
                (tx.now, tx.character_id, episode_id),
            )


async def _apply_digest(
    tx: ChatTransaction,
    conversation_id: UUID,
    key: str,
    payload: dict[str, Any],
    result: dict[str, Any],
) -> None:
    row = await (
        await tx.conn.execute(
            """
            SELECT last_digested_ingest_seq FROM public.conversation_digest_cursors
            WHERE character_id = %s AND conversation_id = %s FOR UPDATE
            """,
            (tx.character_id, conversation_id),
        )
    ).fetchone()
    if row is None or row[0] != payload["expected_prev_seq"]:
        raise ValueError("Digest 冻结的前序水位与当前会话水位不一致。")

    policy = payload_audience(payload["audience"])
    if not can_supply_memory(policy):
        if not result.get("discarded"):
            raise ValueError("来源不明的 Digest 不得应用模型产物。")
        from human.store.events import append_event

        await append_event(
            tx.conn,
            character_id=tx.character_id,
            event_type="memory.digest_source_rejected",
            world_time=tx.now,
            actor="life",
            payload={"conversation_id": str(conversation_id), "through": payload["to_ingest_seq"]},
        )
    else:
        await _apply_digest_products(tx, conversation_id, key, payload, result, policy)

    through = payload["to_ingest_seq"]
    await tx.conn.execute(
        """
        UPDATE public.conversation_digest_cursors
        SET last_digested_ingest_seq = %s, last_digest_world_time = %s,
            blocked_at_seq = NULL, retry_after_world_time = NULL,
            force_through_ingest_seq = CASE WHEN force_through_ingest_seq > %s
                                           THEN force_through_ingest_seq END
        WHERE character_id = %s AND conversation_id = %s
        """,
        (through, tx.now, through, tx.character_id, conversation_id),
    )
    await refresh_digest_alarm(tx, conversation_id)


async def _apply_digest_products(
    tx: ChatTransaction,
    conversation_id: UUID,
    key: str,
    payload: dict[str, Any],
    result: dict[str, Any],
    policy: AudiencePolicy,
) -> None:
    output = DigestOutput.model_validate(result["output"])
    messages = payload["messages"]
    inbound_ids = {UUID(row["message_id"]) for row in messages if row["direction"] == "inbound"}
    senders = {
        UUID(row["sender_person_id"]) for row in messages if row.get("sender_person_id") is not None
    }
    mentioned = await apply_digest_evolution(tx, conversation_id, policy, output, inbound_ids)
    people = senders | set(mentioned.values())
    await _insert_drafts(
        tx, key, output.episodes, policy, people, result["vectors"], result["fingerprint"]
    )

    if output.facts:
        await _apply_digest_facts(
            tx,
            policy,
            output.facts,
            result.get("fact_vectors"),
            result["fingerprint"],
            senders,
            mentioned,
        )
    if (output.commitments or output.commitment_updates) and (
        await (await tx.conn.execute(_BLOCKED_ROOM, (tx.character_id, conversation_id))).fetchone()
        is None
    ):
        await apply_digest_commitments(
            tx,
            conversation_id,
            output.commitments,
            output.commitment_updates,
            {UUID(row["message_id"]) for row in messages},
            {
                handle: (UUID(row["promise_id"]), row["run_seq"])
                for handle, row in payload["commitment_handles"].items()
            },
        )
    for signal in output.relationship_signals:
        await apply_message_signal(
            tx,
            conversation_id,
            signal.source_id,
            signal.kind,
            inbound_ids,
            reason=signal.reason,
            busy_until=signal.busy_until,
            busy_mode=signal.busy_mode,
        )


async def _apply_digest_facts(
    tx: ChatTransaction,
    policy: AudiencePolicy,
    facts: Sequence[FactDraft],
    vectors: Sequence[Sequence[float]] | None,
    fingerprint: str | None,
    senders: set[UUID],
    mentioned: Mapping[str, UUID],
) -> None:
    rows = await (
        await tx.conn.execute(
            """
            SELECT person_id, display_name, aliases, visibility_scope, source_scene,
                audience_person_ids
            FROM public.person_scoped_profiles WHERE character_id = %s
            """,
            (tx.character_id,),
        )
    ).fetchall()
    same_bucket: defaultdict[str, set[UUID]] = defaultdict(set)
    wider: defaultdict[str, set[UUID]] = defaultdict(set)
    mentioned_ids = set(mentioned.values())
    mentioned_names: defaultdict[str, set[UUID]] = defaultdict(set)
    visible_ids = set(senders)
    sender_candidates = senders
    if (
        not senders
        and policy.source_scene == SourceScene.PRIVATE
        and len(policy.audience_person_ids) == 1
    ):
        sender_candidates = {policy.audience_person_ids[0]}
    members = frozenset(policy.audience_person_ids)
    scene: TargetScene = "private" if policy.source_scene == SourceScene.PRIVATE else "group"
    for profile_id, display_name, aliases, *audience in rows:
        profile_policy = policy_from_row(*audience)
        if profile_policy != policy and not (
            policy.source_scene in (SourceScene.PRIVATE, SourceScene.GROUP)
            and is_visible_to(profile_policy, scene, members)
        ):
            continue
        visible_ids.add(profile_id)
        names = same_bucket if profile_policy == policy else wider
        for name in (display_name, *aliases, str(profile_id)):
            key = normalize_term(name)
            names[key].add(profile_id)
            if profile_id in mentioned_ids:
                mentioned_names[key].add(profile_id)

    type Version = tuple[BitemporalFact, Sequence[float] | None]
    timelines: defaultdict[tuple[str, str, UUID | None], dict[datetime, Version]] = defaultdict(
        dict
    )
    for index, draft in enumerate(facts):
        subject = normalize_term(draft.subject)
        if not subject:
            continue
        person_id: UUID | None = None
        if subject != "self":
            if draft.subject_person_id in visible_ids:
                person_id = draft.subject_person_id
            elif subject in mentioned:
                person_id = mentioned[subject]
            else:
                candidates = (
                    sender_candidates
                    if subject in _SENDER_REFERENCES
                    else mentioned_names.get(subject)
                    or same_bucket.get(subject)
                    or wider.get(subject)
                )
                if candidates is not None and len(candidates) == 1:
                    (person_id,) = candidates
            if person_id is not None:
                subject = str(person_id)
        timelines[(subject, draft.fact_key, person_id)][draft.valid_from] = (
            BitemporalFact(
                new_id(),
                subject,
                draft.fact_key,
                draft.value,
                policy,
                draft.valid_from,
                tx.now,
                subject_person_id=person_id,
            ),
            vectors[index] if vectors is not None else None,
        )
    for timeline in timelines.values():
        starts = sorted(timeline)
        replacements = [
            (replace(timeline[start][0], valid_until=end), timeline[start][1])
            for start, end in zip(starts, [*starts[1:], None], strict=True)
        ]
        await revise_fact_timeline(tx, replacements, fingerprint=fingerprint)


async def _save_impressions(
    tx: ChatTransaction,
    output: ConsolidateOutput,
    policy: AudiencePolicy,
    people: set[UUID],
    observed_at: datetime,
) -> None:
    private = policy.source_scene == SourceScene.PRIVATE and len(policy.audience_person_ids) == 1
    public = policy == PUBLIC_AUDIENCE
    if not (private or public):
        return
    for draft in output.impressions:
        if draft.person_id not in people or (
            private and draft.person_id not in policy.audience_person_ids
        ):
            continue
        await tx.conn.execute(
            """
            INSERT INTO public.person_impressions (
                character_id,person_id,public_summary,private_summary,updated_world_time
            ) VALUES (%s,%s,%s,%s,%s)
            ON CONFLICT (character_id,person_id) DO UPDATE
            SET public_summary = COALESCE(EXCLUDED.public_summary,person_impressions.public_summary),
                private_summary = COALESCE(EXCLUDED.private_summary,person_impressions.private_summary),
                updated_world_time = EXCLUDED.updated_world_time
            WHERE person_impressions.updated_world_time <= EXCLUDED.updated_world_time
            """,
            (
                tx.character_id,
                draft.person_id,
                draft.text if public else None,
                draft.text if private else None,
                observed_at,
            ),
        )


async def _apply_consolidation(
    tx: ChatTransaction,
    key: str,
    payload: dict[str, Any],
    result: dict[str, Any],
) -> None:
    triggered_at = datetime.fromisoformat(payload["triggered_at"])
    rows = await (
        await tx.conn.execute(
            """
            SELECT episode_id,text,visibility_scope,source_scene,audience_person_ids
            FROM public.memory_episodes
            WHERE character_id = %s AND episode_id = ANY(%s::uuid[]) AND consolidated_at IS NULL
            """,
            (tx.character_id, [UUID(item) for item in payload["episode_ids"]]),
        )
    ).fetchall()
    current = {str(eid): (body, policy_from_row(*audience)) for eid, body, *audience in rows}
    consumed: list[UUID] = []
    tomorrow_notes = []
    for index, (bucket, product) in enumerate(
        zip(payload["buckets"], result["products"], strict=True)
    ):
        policy = payload_audience(bucket["audience"])
        audience = intersect_audiences([policy] * len(bucket["episodes"]))
        if audience is None or any(
            current.get(row["episode_id"]) != (row["text"], policy) for row in bucket["episodes"]
        ):
            # A corrected episode invalidates its whole model input bucket.
            continue
        consumed.extend(UUID(row["episode_id"]) for row in bucket["episodes"])
        output = ConsolidateOutput.model_validate(product["output"])
        people = {UUID(person) for row in bucket["episodes"] for person in row["person_ids"]}
        await _insert_drafts(
            tx,
            f"{key}:{index}",
            output.episodes,
            audience,
            people,
            product["vectors"],
            result["fingerprint"],
            consolidated=True,
        )
        await _save_impressions(tx, output, audience, people, triggered_at)
        if not audience.is_general:
            continue
        note_policy = require_self_narrative((audience,))
        for note_index, note in enumerate(output.self_notes):
            await tx.conn.execute(
                """
                INSERT INTO public.memory_self_notes (
                    character_id,note_id,text,created_world_time,source_effect_key,
                    visibility_scope,source_scene,audience_person_ids
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (character_id,source_effect_key) DO NOTHING
                """,
                (
                    tx.character_id,
                    new_id(),
                    note,
                    tx.now,
                    f"{key}:{index}:note:{note_index}",
                    *policy_values(note_policy),
                ),
            )
        if output.tomorrow_notes:
            tomorrow_notes.append(output.tomorrow_notes)
    await consolidate_strength(tx, consumed, triggered_at)
    if tomorrow_notes:
        await tx.conn.execute(
            """
            INSERT INTO public.world_days (character_id,wake_date,consolidate_notes)
            VALUES (%s,%s,%s)
            ON CONFLICT (character_id,wake_date) DO UPDATE
            SET consolidate_notes = EXCLUDED.consolidate_notes
            """,
            (tx.character_id, date.fromisoformat(payload["wake_day"]), "\n".join(tomorrow_notes)),
        )
    await apply_bedtime_evolution(tx)


async def apply_memory_job(
    tx: ChatTransaction,
    *,
    before_apply: Callable[[], None] | None = None,
    embedding_fingerprint: str | None = None,
) -> bool:
    row = await (
        await tx.conn.execute(
            """
            SELECT job_id,kind,conversation_id,dedupe_key,payload,result,status,attempt_count
            FROM public.memory_jobs
            WHERE character_id = %s
              AND ((status = 'done' AND due_world_time <= %s)
                   OR (status = 'failed' AND applied_world_time IS NULL))
            ORDER BY finished_world_time,job_id LIMIT 1 FOR UPDATE
            """,
            (tx.character_id, tx.now),
        )
    ).fetchone()
    if row is None:
        return False
    job_id, kind, conversation_id, key, payload, result, status, attempts = row
    if status == "done" and await _requeue_unmatched_vectors(
        tx, job_id, kind, result, embedding_fingerprint
    ):
        return True
    if status == "done" and kind == "digest" and (result.get("output") or {}).get("facts"):
        # Rapid simulated batches may finish in the same clock instant. Let them
        # publish at successive instants so two knowledge intervals never overlap.
        same_instant = await (
            await tx.conn.execute(
                """
                SELECT 1 FROM public.memory_facts
                WHERE character_id = %s AND recorded_world_time >= %s LIMIT 1
                """,
                (tx.character_id, tx.now),
            )
        ).fetchone()
        if same_instant is not None:
            await tx.conn.execute(
                """
                UPDATE public.memory_jobs SET due_world_time = %s
                WHERE character_id = %s AND job_id = %s
                """,
                (tx.now + timedelta(microseconds=1), tx.character_id, job_id),
            )
            return False
    if before_apply is not None:
        before_apply()
    if status == "done":
        try:
            async with tx.conn.transaction():
                if kind == "digest":
                    await _apply_digest(tx, conversation_id, key, payload, result)
                elif kind == "consolidate":
                    await _apply_consolidation(tx, key, payload, result)
                else:
                    await _apply_episode_embedding(tx, payload, result)
        except ValueError as error:
            status = "failed" if attempts >= _MAX_ATTEMPTS else "queued"
            retry_at = tx.now + timedelta(minutes=2 ** (attempts - 1))
            await tx.conn.execute(
                """
                UPDATE public.memory_jobs SET status = %s, result = NULL,
                    due_world_time = %s, last_error = %s
                WHERE character_id = %s AND job_id = %s
                """,
                (status, retry_at, type(error).__name__, tx.character_id, job_id),
            )
            if status == "queued":
                return True
    if status == "failed" and conversation_id is not None:
        retry_after = tx.now + _COOLDOWN
        await tx.conn.execute(
            """
            UPDATE public.conversation_digest_cursors
            SET blocked_at_seq = %s,retry_after_world_time = %s
            WHERE character_id = %s AND conversation_id = %s
            """,
            (payload["expected_prev_seq"], retry_after, tx.character_id, conversation_id),
        )
        await refresh_digest_alarm(tx, conversation_id)
    await tx.conn.execute(
        """
        UPDATE public.memory_jobs SET status = %s,applied_world_time = %s
        WHERE character_id = %s AND job_id = %s
        """,
        ("failed" if status == "failed" else "applied", tx.now, tx.character_id, job_id),
    )
    if kind == "consolidate":
        await _queue_next_consolidation(tx.conn, tx.character_id, tx.now)
    return True


async def _apply_episode_embedding(
    tx: ChatTransaction, payload: Mapping[str, Any], result: Mapping[str, Any]
) -> None:
    episode_id = UUID(payload["episode_id"])
    current = await (
        await tx.conn.execute(
            """
            SELECT text,visibility_scope,source_scene,audience_person_ids
            FROM public.memory_episodes WHERE character_id = %s AND episode_id = %s
            """,
            (tx.character_id, episode_id),
        )
    ).fetchone()
    if (
        current is not None
        and current[0] == payload["text"]
        and can_supply_memory(policy_from_row(*current[1:]))
    ):
        await backfill_embedding(tx, episode_id, result["embedding"], result["fingerprint"])
