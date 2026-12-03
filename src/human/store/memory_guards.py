"""Transactional adapters for the memory consistency rules."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from functools import cache
from re import compile as compile_pattern
from re import finditer, search
from typing import Any, Literal
from uuid import UUID, uuid5

from pydantic import BaseModel

from human.core.events import EventType
from human.expression.chat import split_messages
from human.memory.consistency import (
    BlankFactConflict,
    BlankFactDetail,
    BlankFactSlot,
    DisclosureProgress,
    InboundDisclosureTrigger,
    StagedDisclosureViolation,
    StructuredFactClaim,
    UnboundFactClaim,
    authorize_disclosure,
    check_disclosure_reply,
    check_key_facts,
    recognize_blank_fact_slots,
    record_disclosure_delivery,
    validate_blank_fact_batch,
)
from human.memory.models import BitemporalFact, TargetScene
from human.memory.privacy import SELF_AUDIENCE, is_visible_to
from human.memory.tokenizer import ChineseTokenizer, normalize_term
from human.mind.chat import ChatOutput, KeyFactClaim, quote_inline
from human.store import memory
from human.store.chat import ChatTransaction, Room, Thought, current_members
from human.store.world import self_facts_at, self_facts_at_delivery

RESTRICTED_SOURCES_VERSION = 2


class _DisclosureReservation(BaseModel):
    topic: str
    person_id: UUID
    stage: Literal[1, 2]


def _snapshot_ids(snapshot: dict[str, object], key: str) -> list[UUID]:
    raw = snapshot.get(key)
    return [UUID(value) for value in raw if isinstance(value, str)] if isinstance(raw, list) else []


def _background_key(text: str) -> str:
    return "".join(character for character in normalize_term(text) if character.isalnum())


_GENERIC_BACKGROUND_WORDS = frozenset(
    "小学 中学 学校 校区 校名 实验 附属 小时候 童年 朋友 同学 同桌 名字 最好 零食 小吃 喜欢 记得".split()
)
_SCHOOL_MODIFIERS = compile_pattern(
    r"[东南西北]校区|小学|中学|初中|高中|学校|实验|附属|附小|分校|校区|第[一二三四五六七八九十百\d]+"
)


@cache
def _background_tokenizer() -> ChineseTokenizer:
    return ChineseTokenizer()


def _mentions_private_background(slot: BlankFactSlot, value: str, source: str) -> bool:
    candidate = _background_key(value)
    restricted = _background_key(source)
    if not candidate or not restricted:
        return False
    if candidate in restricted:
        return True
    if slot == "elementary_school":
        name = _SCHOOL_MODIFIERS.sub("", candidate)
        if (
            len(name) >= 2
            and name not in _GENERIC_BACKGROUND_WORDS
            and (name in restricted or name in _SCHOOL_MODIFIERS.sub("", restricted))
        ):
            return True
    if (
        len(restricted) >= 2
        and restricted not in _GENERIC_BACKGROUND_WORDS
        and restricted in candidate
    ):
        return True
    # An unfamiliar name can be split into single characters by the lexicon.
    # Preserve overlap in its contiguous core, excluding generic slot vocabulary.
    cores = (match[1] for match in finditer(r"(?=([\u3400-\u9fff]{3}))", candidate))
    if any(
        core in restricted
        and all(word not in core and core not in word for word in _GENERIC_BACKGROUND_WORDS)
        for core in cores
    ):
        return True
    tokenizer = _background_tokenizer()
    return any(
        len(word) >= 2 and word not in _GENERIC_BACKGROUND_WORDS and word in candidate
        for token in tokenizer.tokenize(source)
        if (word := _background_key(token))
    )


async def inbound_triggers(
    tx: ChatTransaction, conversation_id: UUID, ids: Sequence[UUID]
) -> tuple[InboundDisclosureTrigger, ...]:
    if not ids:
        return ()
    rows = await (
        await tx.conn.execute(
            """
            SELECT message_id, conversation_id, sender_person_id, content, sent_world_time,
                trusted_channel_seq FROM public.messages
            WHERE character_id = %s AND conversation_id = %s AND message_id = ANY(%s::uuid[])
                AND direction = 'inbound' AND sender_person_id IS NOT NULL
            ORDER BY ingest_seq
            """,
            (tx.character_id, conversation_id, list(ids)),
        )
    ).fetchall()
    return tuple(InboundDisclosureTrigger(*row) for row in rows)


def blank_slots_for_triggers(
    tx: ChatTransaction, triggers: Sequence[InboundDisclosureTrigger]
) -> tuple[BlankFactSlot, ...]:
    return recognize_blank_fact_slots(
        "\n".join(row.text for row in triggers),
        character_names=(tx.config.character_pack.voice.display_name,),
    )


async def _disclosure_progress(
    tx: ChatTransaction, conversation_id: UUID, person_id: UUID, topic_key: str
) -> DisclosureProgress:
    row = await (
        await tx.conn.execute(
            """
            SELECT current_stage, stage_delivered_world_time, stage_delivered_channel_seq
            FROM public.staged_disclosures WHERE character_id = %s AND conversation_id = %s
            AND topic_key = %s
            """,
            (tx.character_id, conversation_id, topic_key),
        )
    ).fetchone()
    return DisclosureProgress(conversation_id, person_id, *(row or ()))


async def disclosure_prompt(
    tx: ChatTransaction, room: Room, triggers: Sequence[InboundDisclosureTrigger]
) -> str:
    if room.peer_person_id is None or not triggers:
        return ""
    lines: list[str] = []
    ids = frozenset(row.message_id for row in triggers)
    for key, topic in tx.config.character_pack.disclosures.items():
        if not any(
            word.casefold() in row.text.casefold()
            for row in triggers
            for word in (
                *topic.topic_keywords,
                *topic.follow_up_keywords,
                *topic.standalone_follow_ups,
            )
        ):
            continue
        progress = await _disclosure_progress(tx, room.id, room.peer_person_id, key)
        stage = topic.stages[0]
        try:
            authorize_disclosure(
                topic,
                progress,
                2,
                trigger_inbound_message_ids=ids,
                inbound_messages=triggers,
                at=tx.now,
            )
        except StagedDisclosureViolation:
            pass
        else:
            stage = topic.stages[1]
        lines.append("如果本轮要回应这个话题，可以说 " + quote_inline(stage.statement))
    return "\n".join(lines)


async def _validate_disclosures(
    tx: ChatTransaction,
    conversation_id: UUID,
    messages: Mapping[str, str],
    triggers: Sequence[InboundDisclosureTrigger],
) -> dict[str, list[dict[str, object]]]:
    result: dict[str, list[dict[str, object]]] = {}
    room = await tx.room(conversation_id)
    persons = {row.sender_person_id for row in triggers}
    if room.peer_person_id is not None:
        persons.add(room.peer_person_id)
    if not persons:
        # In a group with no private correspondent, still check explicit account disclosures.
        persons.add(tx.character_id)
    for key, topic in tx.config.character_pack.disclosures.items():
        for person in sorted(persons):
            progress = (
                await _disclosure_progress(tx, conversation_id, person, key)
                if room.kind == "private"
                else DisclosureProgress(conversation_id, person)
            )
            for message_key, body in messages.items():
                stage = check_disclosure_reply(
                    topic,
                    progress,
                    body,
                    trigger_inbound_message_ids=frozenset(row.message_id for row in triggers),
                    inbound_messages=triggers,
                    at=tx.now,
                )
                if stage and room.kind == "private":
                    result.setdefault(message_key, []).append(
                        {"topic": key, "person_id": str(person), "stage": stage}
                    )
    return result


async def _validate_blank_facts(
    tx: ChatTransaction,
    thought: Thought,
    output: ChatOutput,
    triggers: Sequence[InboundDisclosureTrigger],
) -> None:
    slots = blank_slots_for_triggers(tx, triggers)
    details = tuple(
        BlankFactDetail(detail.message_key, detail.fact_slot, detail.fact_value)
        for detail in output.new_details
        if detail.fact_slot is not None and detail.fact_value is not None
    )
    if not slots and not details:
        return
    rows = await (
        await tx.conn.execute(
            """
            SELECT payload ->> 'fact_slot', payload ->> 'fact_value'
            FROM public.reservations WHERE character_id = %s AND kind = 'blank_fact'
            AND status = 'reserved'
            """,
            (tx.character_id,),
        )
    ).fetchall()
    reserved: dict[BlankFactSlot, set[str]] = {slot: set() for slot in slots}
    for key, value in rows:
        if key in reserved:
            reserved[key].add(value)
    committed = {
        slot: str(fact.value)
        for fact in await memory.facts_at(tx, tx.now, tx.now)
        for slot in slots
        if fact.subject == "self" and fact.audience == SELF_AUDIENCE and fact.fact_key == slot
    }
    legacy_rows = await (
        await tx.conn.execute(
            "SELECT text FROM public.self_facts WHERE character_id = %s", (tx.character_id,)
        )
    ).fetchall()
    patterns = {
        "childhood_best_friend": r"(?:小学|小时候|童年)(?:时|的时候)?(?:最好的|最要好的)(?:朋友|同学)(?:叫|是|的名字是)\s*([^，。！？；、\n]+)",
        "elementary_school": r"(?:我)?小学(?:读的是|上的是|在|叫|是)\s*([^，。！？；、\n]+)",
        "favorite_childhood_snack": r"(?:小时候|小学)最(?:喜欢|爱)吃\s*([^，。！？；、\n]+)",
    }
    legacy: dict[BlankFactSlot, str] = {}
    for slot in slots:
        for (text,) in legacy_rows:
            if match := search(patterns[slot], text):
                value = match[1].strip()
                if slot in legacy:
                    reserved[slot].add(value)
                else:
                    legacy[slot] = value
    names = await (
        await tx.conn.execute(
            """
            SELECT display_name FROM public.people WHERE character_id = %s AND origin <> 'seed'
            UNION
            SELECT display_name FROM public.person_scoped_profiles
                WHERE character_id = %s AND visibility_scope = 'audience'
            UNION
            SELECT unnest(aliases) FROM public.person_scoped_profiles
                WHERE character_id = %s AND visibility_scope = 'audience'
            """,
            (tx.character_id, tx.character_id, tx.character_id),
        )
    ).fetchall()
    # An answer supported by a private source cannot become a shared self fact.
    input_snapshot = thought.input_snapshot or {}
    frozen = input_snapshot.get("restricted_sources")
    version = input_snapshot.get("restricted_sources_version")
    # Version 1 is complete for M4, which never showed relationship imprints or mood reasons.
    complete = version == RESTRICTED_SOURCES_VERSION or (
        version == 1 and input_snapshot.get("prompt_version") != "m5-chat"
    )
    if (not complete or not isinstance(frozen, list)) and any(
        detail.fact_value != committed.get(detail.fact_slot) for detail in details
    ):
        raise BlankFactConflict("空白背景新增值缺少完整的来源快照")
    restricted_text = [
        source["text"]
        for source in (frozen if isinstance(frozen, list) else ())
        if isinstance(source, dict) and isinstance(source.get("text"), str)
    ]
    restricted_text.extend(row.text for row in triggers)
    tainted = {
        detail.fact_value
        for detail in details
        if detail.fact_value != committed.get(detail.fact_slot)
        and any(
            _mentions_private_background(detail.fact_slot, detail.fact_value, text)
            for text in restricted_text
        )
    }
    validate_blank_fact_batch(
        slots,
        {msg.key: msg.text for msg in output.messages},
        details,
        private_entities=tainted,
        known_contact_names=(row[0] for row in names),
        committed=committed,
        legacy=legacy,
        reserved=reserved,
    )


async def key_fact_violations(
    tx: ChatTransaction,
    scene: TargetScene,
    members: frozenset[UUID],
    messages: Mapping[str, str],
    claims: Sequence[KeyFactClaim] = (),
    *,
    delivery: bool = False,
) -> tuple[str, ...]:
    seed = (
        await self_facts_at_delivery(tx.conn, tx.character_id, tx.config.character_pack, tx.now)
        if delivery
        else await self_facts_at(tx.conn, tx.character_id, tx.now)
    )
    facts = tuple(
        fact
        for fact in await memory.facts_at(tx, tx.now, tx.now)
        if is_visible_to(fact.audience, scene, members)
    )
    return tuple(
        sorted(
            {
                issue.fact_key
                for key, text in messages.items()
                for issue in check_key_facts(
                    text,
                    seed.values(),
                    as_of_world_time=tx.now,
                    visible_memory_history=facts,
                    structured_claims=(
                        StructuredFactClaim(claim.fact_key, claim.value, claim.spoken_value)
                        for claim in claims
                        if claim.message_key == key
                    ),
                )
            }
        )
    )


async def validate_reply(
    tx: ChatTransaction, thought: Thought, output: ChatOutput, *, outbox_id: UUID | None = None
) -> str | None:
    """Validate the same frozen trigger and message batch at both decision boundaries."""
    snapshot = thought.input_snapshot or {}
    triggers = await inbound_triggers(
        tx, thought.conversation_id, _snapshot_ids(snapshot, "trigger_inbound_message_ids")
    )
    selected = None
    if outbox_id is not None:
        selected = await (
            await tx.conn.execute(
                "SELECT source_message_key, content FROM public.outbox WHERE outbox_id = %s",
                (outbox_id,),
            )
        ).fetchone()
    messages = (
        {selected[0]: selected[1]} if selected else {msg.key: msg.text for msg in output.messages}
    )
    room = await tx.room(thought.conversation_id)
    members = await current_members(tx, room.id)
    thought_ref = str(thought.id) if outbox_id is None else None
    outbox_ref = str(outbox_id) if outbox_id is not None else None
    try:
        violations = await key_fact_violations(tx, room.kind, members, messages, output.fact_claims)
    except UnboundFactClaim:
        return "UnboundFactClaim"
    except ValueError:
        await tx.event(EventType.KEY_FACT_CONFLICT, thought_id=thought_ref, outbox_id=outbox_ref)
        return "KeyFactConflict"
    if violations:
        await tx.event(
            EventType.KEY_FACT_CONFLICT,
            fact_keys=list(violations),
            thought_id=thought_ref,
            outbox_id=outbox_ref,
        )
        return "KeyFactConflict"
    try:
        await _validate_disclosures(tx, thought.conversation_id, messages, triggers)
        if outbox_id is None:
            await _validate_disclosures(
                tx,
                thought.conversation_id,
                {str(index): part.text for index, part in enumerate(split_messages(output))},
                triggers,
            )
        await _validate_blank_facts(tx, thought, output, triggers)
    except StagedDisclosureViolation:
        await tx.event(EventType.STAGED_DISCLOSURE_BLOCKED, thought_id=str(thought.id))
        return "StagedDisclosureViolation"
    except BlankFactConflict:
        await tx.event(EventType.BLANK_FACT_CONFLICT, thought_id=str(thought.id))
        return "BlankFactConflict"
    return None


async def reserve_disclosure_parts(
    tx: ChatTransaction, thought: Thought, parts: Mapping[UUID, str]
) -> list[tuple[UUID, str, dict[str, object]]]:
    triggers = await inbound_triggers(
        tx,
        thought.conversation_id,
        _snapshot_ids(thought.input_snapshot or {}, "trigger_inbound_message_ids"),
    )
    result = await _validate_disclosures(
        tx, thought.conversation_id, {str(key): text for key, text in parts.items()}, triggers
    )
    return [
        (UUID(key), "staged_disclosure", payload)
        for key, rows in result.items()
        for payload in rows
    ]


async def confirm_guards(
    tx: ChatTransaction,
    conversation_id: UUID,
    outbox_id: UUID,
    delivered_at: datetime,
    channel_seq: int | None,
) -> None:
    rows = await (
        await tx.conn.execute(
            """
            UPDATE public.reservations SET status = 'committed'
            WHERE character_id = %s AND outbox_id = %s AND status = 'reserved'
                AND kind IN ('staged_disclosure', 'blank_fact')
            RETURNING reservation_id, kind, payload
            """,
            (tx.character_id, outbox_id),
        )
    ).fetchall()
    for reservation_id, kind, payload in rows:
        if kind == "blank_fact":
            await _confirm_blank_fact(tx, reservation_id, payload, delivered_at)
        else:
            item = _DisclosureReservation.model_validate(payload)
            old = await _disclosure_progress(tx, conversation_id, item.person_id, item.topic)
            new = record_disclosure_delivery(
                old,
                item.stage,
                delivered_world_time=delivered_at,
                trusted_channel_seq=channel_seq,
            )
            if new == old:
                continue
            await tx.conn.execute(
                """
                INSERT INTO public.staged_disclosures (
                    character_id, conversation_id, topic_key, current_stage,
                    stage_delivered_world_time, stage_delivered_channel_seq
                ) VALUES (%s,%s,%s,%s,%s,%s)
                ON CONFLICT (character_id, conversation_id, topic_key) DO UPDATE
                SET current_stage = EXCLUDED.current_stage,
                    stage_delivered_world_time = EXCLUDED.stage_delivered_world_time,
                    stage_delivered_channel_seq = EXCLUDED.stage_delivered_channel_seq
                """,
                (
                    tx.character_id,
                    conversation_id,
                    item.topic,
                    new.current_stage,
                    new.stage_delivered_world_time,
                    new.stage_delivered_channel_seq,
                ),
            )


async def _confirm_blank_fact(
    tx: ChatTransaction, reservation_id: UUID, payload: dict[str, Any], delivered_at: datetime
) -> None:
    key = payload["fact_slot"]
    if any(
        fact.subject == "self" and fact.fact_key == key and fact.audience == SELF_AUDIENCE
        for fact in await memory.facts_at(tx, tx.now, tx.now)
    ):
        return
    await memory.revise_fact(
        tx,
        BitemporalFact(
            uuid5(reservation_id, key),
            "self",
            key,
            payload["fact_value"],
            SELF_AUDIENCE,
            delivered_at,
            tx.now,
        ),
    )
