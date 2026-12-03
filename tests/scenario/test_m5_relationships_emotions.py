from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import timedelta
from re import search
from typing import TypeVar
from uuid import UUID

import pytest
from test_chat_flow import Scenario
from test_promises import _THURSDAY, _context, _promise, _receive, _register, _response, _scenario

from human.channels.cli_sim import SendStep
from human.config import Config, DurationRange
from human.core.rng import Rng
from human.llm.provider import FakeProvider, FakeStep, Request, Response
from human.memory.consistency import BlankFactSlot
from human.memory.models import RelationshipSignalDraft
from human.memory.privacy import SELF_AUDIENCE
from human.mind.chat import (
    CareDraft,
    ChatOutput,
    CommitmentUpdate,
    MessageDraft,
    NewDetail,
    PromiseDraft,
)
from human.runtime.social_jobs import scan_proactive
from human.social import ProactiveCandidate, ProactiveSource, SignalKind
from human.store import social, world
from human.store.chat import (
    ChatTransaction,
    _next_read_time,
    queue_proactive_thought,
    room_audience,
)
from human.store.chat_outbox import _RECONCILE_LOOKUP_LIMIT, begin_send, recover_outbox
from human.store.memory_jobs import record_episode_source
from human.world.director import WorldEvent, WorldRelationshipSignal

pytestmark = pytest.mark.asyncio
_T = TypeVar("_T")


def _quiet_social(config: Config) -> Config:
    settings = config.runtime.social
    settings = settings.model_copy(
        update={
            "proactive": settings.proactive.model_copy(
                update={"per_person_daily_limit": 0, "global_daily_limit": 0}
            )
        }
    )
    return config.model_copy(
        update={"runtime": config.runtime.model_copy(update={"social": settings})}
    )


async def _modify(chat: Scenario, operation: Callable[[ChatTransaction], Awaitable[_T]]) -> _T:
    async def execute() -> _T:
        async with chat.runtime.store.transaction(chat.clock, "场景测试准备状态") as tx:
            return await operation(tx)

    result = await chat._probe(execute())
    chat.runtime.wake()
    return result


async def _occupy_slot(chat: Scenario) -> None:
    async def occupy(tx: ChatTransaction) -> None:
        await tx.conn.execute(
            """
            UPDATE public.relationships r SET affection = 82, high_affection_since = %s
            FROM public.people p WHERE p.character_id = r.character_id
              AND p.person_id = r.person_id AND p.npc_key = 'qiqi'
            """,
            (tx.now - timedelta(days=8),),
        )
        event = WorldEvent(
            effect_key="scenario:qiqi:mutual-spark",
            at=tx.now,
            source="calendar",
            summary="琪琪和海怡确认了彼此的心意",
            npc_key="qiqi",
            relationship_signal=WorldRelationshipSignal(
                kind=SignalKind.MUTUAL_SPARK,
                romantic_intent="accept_ambiguous",
            ),
        )
        await world.record_world_events(
            tx.conn, tx.character_id, (event,), publish=True, social_config=tx.config.runtime.social
        )

    await _modify(chat, occupy)
    assert await chat.select(
        "SELECT npc_key FROM public.relationships JOIN public.people USING (character_id, person_id) "
        "WHERE stage = 'romantic_ambiguous'"
    ) == [("qiqi",)]


def _chat_output(*texts: str, romantic: bool = False, warning: int | None = None) -> Response:
    return Response(
        ChatOutput(
            reply="now" if texts else "seen_no_reply",
            inner_thought="看这次怎么回",
            messages=[MessageDraft(key=f"m{i}", text=text) for i, text in enumerate(texts)],
            romantic_tone=romantic,
            dissatisfaction_message_key=None if warning is None else f"m{warning}",
        ).model_dump_json(),
        "stop",
    )


@pytest.mark.parametrize(
    "occupy_during_send", [False, True], ids=["thought-done", "delivery-window"]
)
async def test_exclusivity_replans_and_never_delivers_romantic_line(
    sandbox_database: Config, occupy_during_send: bool
) -> None:
    romantic = "其实我也很想和你在一起"
    reserved = "我觉得我们还是保持一点距离吧"
    first = _chat_output(romantic, romantic=True)
    followups = [first, first] if occupy_during_send else [_chat_output(reserved)]
    async with _scenario(
        _quiet_social(sandbox_database),
        first,
        *followups,
        send_steps=[SendStep(delay=timedelta(seconds=8))] if occupy_during_send else [],
    ) as chat:
        if not occupy_during_send:
            await _occupy_slot(chat)
        chat.inbound("我好喜欢你", 1, peer="乙")
        if occupy_during_send:
            await chat.advance(7)
            assert await chat.select("SELECT status FROM public.outbox WHERE is_romantic") == [
                ("sending",)
            ]
            await _occupy_slot(chat)
        await chat.advance(30)
        assert await _receive(chat, "乙") == ([] if occupy_during_send else [reserved])
        assert await chat.select(
            "SELECT exclusivity_retries FROM public.thoughts ORDER BY thought_seq"
        ) == ([(0,), (1,), (2,)] if occupy_during_send else [(0,), (1,)])
        assert await chat.select(
            "SELECT payload->>'gate' FROM public.domain_events "
            "WHERE event_type='life.romantic_exclusivity_blocked' ORDER BY seq"
        ) == (
            [("channel",), ("thought_done",), ("thought_done",)]
            if occupy_during_send
            else [("thought_done",)]
        )


class _SlowOffense(FakeProvider):
    def has_script(self, route: str | None, purpose: str | None) -> bool:
        return route == "offense_check" or super().has_script(route, purpose)

    async def complete(self, request: Request) -> Response:
        if request.route == "offense_check":
            self.requests.append(request)
            await self._clock.sleep_until(self._clock.now() + timedelta(minutes=10))
            raise AssertionError("冒犯复核应在假模型完成前超时")
        return await super().complete(request)


async def test_offense_timeout_is_room_local_and_releases_waiting_thought(sandbox_database: Config):
    settings = sandbox_database.runtime.social
    settings = settings.model_copy(
        update={"offense": settings.offense.model_copy(update={"timeout_seconds": 90.0})}
    )
    config = sandbox_database.model_copy(
        update={"runtime": sandbox_database.runtime.model_copy(update={"social": settings})}
    )
    line = "我朋友跟我说，你这个废物"
    async with _scenario(
        config,
        provider_factory=lambda clock: _SlowOffense(
            clock,
            (
                _promise(),
                _promise(),
                _response("面试还顺利吗", asks={"P1": 0}),
                _response("在看"),
                _response("刚刚路过那家花店"),
                _response("怎么了", "你的面试还顺利吗", asks={"P1": 1}),
            ),
        ),
    ) as chat:
        await _register(chat)
        chat.inbound("周四下午面试", 1, peer="甲")
        await chat.advance(15)
        await _modify(chat, _hold_proactive_scans)
        await chat.clock.advance_to(_THURSDAY - timedelta(seconds=15))
        chat.inbound(line, 2, peer="甲")
        await chat.advance(20)
        chat.inbound("有人在吗", 1, peer="乙")
        await chat.advance(25)
        assert await chat.select(
            "SELECT status FROM public.social_jobs JOIN public.messages USING (character_id, message_id) "
            "WHERE content = %s",
            (line,),
        ) == [("running",)]
        promises = """
            SELECT c.channel_conversation_key, p.status
            FROM public.promises p JOIN public.conversations c USING (character_id, conversation_id)
        """
        assert dict(await chat.select(promises)) == {"小周": "fulfilled", "甲": "pending"}
        assert await chat.select(
            """
            SELECT t.status, t.read_watermark_seq FROM public.thoughts t
            JOIN public.conversations c USING (character_id, conversation_id)
            WHERE c.channel_conversation_key='甲' AND t.trigger_kind='promise'
            """
        ) == [("queued", 2)]
        assert await _receive(chat, "乙") == ["在看"]
        assert await _receive(chat, "甲") == ["周四我问你"]

        peer_b = await _set_stage(chat, "乙", "friend", 36)
        await _modify(
            chat, lambda tx: _queue_test_impulse(tx, peer_b, "room-local", "顺路看见花店")
        )
        await chat.advance(8)
        assert await _receive(chat, "乙") == ["在看", "刚刚路过那家花店"]
        assert dict(await chat.select(promises))["甲"] == "pending"

        await chat.advance(180)
        assert await chat.select(
            """
            SELECT j.status, v.source, v.category, j.attempt_count FROM public.social_jobs j
            JOIN public.message_offense_verdicts v USING (character_id, message_id)
            JOIN public.messages m USING (character_id, message_id) WHERE m.content = %s
            """,
            (line,),
        ) == [("applied", "fallback", "none", 2)]
        assert dict(await chat.select(promises))["甲"] == "fulfilled"
        assert await _receive(chat, "甲") == ["周四我问你", "怎么了", "你的面试还顺利吗"]


async def test_direct_block_unfriend_cancel_and_execute(sandbox_database: Config) -> None:
    async with _scenario(_quiet_social(sandbox_database)) as chat:
        for peer in ("甲", "乙"):
            chat.inbound("你这个废物", 1, peer=peer)
        await chat.advance(10)
        rows = await chat.select(
            """
            SELECT c.channel_conversation_key, r.person_id, r.stage, r.pending_unfriend_at
            FROM public.relationships r JOIN public.conversations c
              ON c.character_id=r.character_id AND c.peer_person_id=r.person_id
            ORDER BY c.channel_conversation_key
            """
        )
        assert {peer: stage for peer, _, stage, _ in rows} == {"甲": "blocked", "乙": "blocked"}
        peers = {peer: person_id for peer, person_id, _, _ in rows}
        assert await _modify(chat, lambda tx: social.cancel_pending_unfriend(tx, peers["甲"]))
        await chat.clock.advance_to(max(due for _, _, _, due in rows) + timedelta(seconds=1))
        assert await chat.select(
            "SELECT kind, channel_conversation_key FROM public.cli_sim_deliveries ORDER BY sim_seq"
        ) == [("unfriend", "乙")]
        assert await chat.select(
            "SELECT status FROM public.social_alarms WHERE kind='execute_unfriend' ORDER BY status"
        ) == [("cancelled",), ("done",)]
        chat.inbound("我道歉", 2, peer="乙")
        await chat.advance(10)
        assert await chat.select("SELECT count(*) FROM public.messages") == [(3,)]
        assert await chat.select("SELECT count(*) FROM public.social_jobs") == [(2,)]
        assert await chat.select("SELECT count(*) FROM public.thoughts") == [(0,)]


async def _set_stage(
    chat: Scenario, peer: str, stage: str, affection: float, *, trust: float = 70
) -> UUID:
    async def update(tx: ChatTransaction) -> UUID:
        row = await (
            await tx.conn.execute(
                """
                UPDATE public.relationships r
                SET stage=%s, affection=%s, familiarity=80, trust=%s, baseline_contact_hours=24
                FROM public.conversations c
                WHERE c.character_id=r.character_id AND c.peer_person_id=r.person_id
                    AND c.channel_conversation_key=%s
                RETURNING r.person_id
                """,
                (stage, affection, trust, peer),
            )
        ).fetchone()
        assert row is not None
        await tx.conn.execute(
            "UPDATE public.people SET relationship_tier=%s WHERE character_id=%s AND person_id=%s",
            (
                stage if stage in ("acquaintance", "friend", "close_friend") else "stranger",
                tx.character_id,
                row[0],
            ),
        )
        return row[0]

    return await _modify(chat, update)


class _DelayedChat(FakeProvider):
    async def complete(self, request: Request) -> Response:
        if request.route == "chat" and "还有一句想说" in _context(request):
            self.requests.append(request)
            await self._clock.sleep_until(self._clock.now() + timedelta(seconds=20))
            return _chat_output("这是在途思考的回复")
        return await super().complete(request)


async def test_warning_requires_receipt_and_block_preserves_reconcile(sandbox_database: Config):
    config = _quiet_social(sandbox_database)
    config = config.model_copy(
        update={"runtime": config.runtime.model_copy(update={"reconcile_seconds": 120})}
    )
    first_warning = "刚才的话我听了很不舒服"
    delivered_warning = "你这样说让我很难受"
    uncertain = "十四号晚上我问你复诊结果"
    uncertain_promise = Response(
        ChatOutput(
            reply="now",
            inner_thought="记住这件事",
            messages=[MessageDraft(key="m1", text=uncertain)],
            promises=[PromiseDraft(message_key="m1", topic="复诊", when_text="14日晚上")],
        ).model_dump_json(),
        "stop",
    )
    async with _scenario(
        config,
        provider_factory=lambda clock: _DelayedChat(
            clock,
            (
                _chat_output(),
                _chat_output("我想说一句", first_warning, warning=1),
                _chat_output(delivered_warning, warning=0),
                uncertain_promise,
            ),
        ),
        send_steps=[SendStep(outcome="failed"), SendStep(), SendStep(outcome="uncertain")],
    ) as chat:
        chat.inbound("晚上好", 1)
        await chat.advance(10)
        person_id = await _set_stage(chat, "小周", "disgusted", -50)
        status_sql = (
            "SELECT stage, dissatisfaction_warned_at FROM public.relationships WHERE person_id=%s"
        )

        chat.inbound("你这个废物", 2)
        await chat.advance(15)
        assert await chat.select(status_sql, (person_id,)) == [("disgusted", None)]
        assert await chat.select(
            "SELECT status FROM public.outbox WHERE content=%s AND expresses_dissatisfaction",
            (first_warning,),
        ) in ([("cancelled",)], [("failed",)])

        chat.inbound("你这个废物", 3)
        await chat.advance(15)
        [(stage, warned)] = await chat.select(status_sql, (person_id,))
        assert stage == "disgusted"
        assert await chat.select(
            "SELECT delivered_world_time FROM public.cli_sim_deliveries WHERE content=%s",
            (delivered_warning,),
        ) == [(warned,)]
        assert warned is not None

        chat.inbound("还在吗", 4)
        await chat.advance(8)
        outbox = "SELECT status FROM public.outbox WHERE content=%s"
        assert await chat.select(outbox, (uncertain,)) == [("unverified",)]
        chat.inbound("还有一句想说", 5)
        await chat.advance(3)
        assert await chat.select("SELECT count(*) FROM public.thoughts WHERE status='running'") == [
            (1,)
        ]

        async def keep_pending(tx: ChatTransaction) -> None:
            # Hold ordinary pending work past the block instant while a real send awaits reconciliation.
            await tx.conn.execute(
                """
                INSERT INTO public.outbox (
                    outbox_id, character_id, batch_id, seq_in_batch, source_message_key,
                    conversation_id, channel, content, typing_seconds, planned_world_time,
                    status, decision_id
                )
                SELECT gen_random_uuid(), character_id, batch_id, 9, 'held', conversation_id,
                       channel, '还没发出的分条', 1, %s, 'planned', decision_id
                FROM public.outbox WHERE content=%s
                """,
                (tx.now + timedelta(seconds=60), uncertain),
            )
            [(room_id,)] = await (
                await tx.conn.execute(
                    "SELECT conversation_id FROM public.conversations WHERE peer_person_id=%s",
                    (person_id,),
                )
            ).fetchall()
            await tx.schedule(room_id, "read_receipt", "999", tx.now + timedelta(seconds=60))

        await _modify(chat, keep_pending)
        chat.inbound("你这个废物", 6)
        await chat.advance(1)
        assert (await chat.select(status_sql, (person_id,)))[0][0] == "blocked"
        assert await chat.select(
            """
            SELECT j.status, v.category, v.source, v.reason
            FROM public.social_jobs j
            JOIN public.message_offense_verdicts v USING (character_id, message_id)
            JOIN public.messages m USING (character_id, message_id)
            WHERE m.direction = 'inbound' AND m.channel_seq = 6
            """
        ) == [("applied", "severe_abuse", "rule", "rule_direct_abuse")]
        in_flight = """
            SELECT status FROM public.thoughts WHERE trigger_kind = 'read' AND read_watermark_seq = 5
        """
        assert await chat.select(in_flight) == [("running",)]
        assert await chat.select(
            "SELECT kind FROM public.mailbox WHERE status='pending' ORDER BY kind"
        ) == [("reconcile",)]
        assert await chat.select(
            "SELECT status FROM public.outbox WHERE content='还没发出的分条'"
        ) == [("cancelled",)]
        await chat.advance(30)
        assert await chat.select(in_flight) == [("discarded",)]
        assert "这是在途思考的回复" not in await _receive(chat)
        chat.inbound("我又来了", 7)
        await chat.advance(120)
        assert await chat.select(outbox, (uncertain,)) == [("sent",)]
        assert await chat.select("SELECT kind, status FROM public.promises") == [
            ("promise", "cancelled")
        ]
        assert await chat.select("SELECT max(up_to_seq) FROM public.cli_sim_deliveries") == [(5,)]
        assert await chat.select(
            """
            SELECT count(*) FROM public.social_jobs j
            JOIN public.messages m USING (character_id, message_id) WHERE m.content='我又来了'
            """
        ) == [(0,)]


def _source(request: Request, text: str) -> UUID:
    match = search(r'(?m)^本轮入站来源 ([0-9a-f-]+) "([^"]+)"$', _context(request))
    assert match is not None and match[2] == text
    return UUID(match[1])


class _ReconciliationChat(FakeProvider):
    async def complete(self, request: Request) -> Response:
        if request.route != "chat":
            return await super().complete(request)
        self.requests.append(request)
        context = _context(request)
        source_line = search(r'(?m)^本轮入站来源 [0-9a-f-]+ "([^"]+)"$', context)
        assert source_line is not None, context
        text = source_line[1]
        source_id = _source(request, text)
        cares: list[CareDraft] = []
        signals: list[RelationshipSignalDraft] = []
        changes: list[CommitmentUpdate] = []
        if text == "12月14日要复诊":
            cares.append(CareDraft(source_message_id=source_id, topic="复诊", when_text="14日晚上"))
        elif text == "复诊改到15日晚上":
            assert '[A1] 关心 "复诊"' in context
            changes.append(
                CommitmentUpdate(
                    handle="A1",
                    source_message_id=source_id,
                    action="reschedule",
                    when_text="15日晚上",
                )
            )
        else:
            kind = SignalKind.APOLOGY if text == "冷落你了，对不起" else SignalKind.EMPATHY_SUPPORT
            signals.append(RelationshipSignalDraft(source_id=source_id, kind=kind, reason=text))
        return Response(
            ChatOutput(
                reply="seen_no_reply",
                inner_thought="先记下来",
                cares=cares,
                relationship_signals=signals,
                commitment_updates=changes,
            ).model_dump_json(),
            "stop",
        )


async def test_daily_neglect_cancels_care_and_reconciliation_takes_days(sandbox_database: Config):
    async with _scenario(
        _quiet_social(sandbox_database), provider_factory=_ReconciliationChat
    ) as chat:
        chat.inbound("12月14日要复诊", 1)
        await chat.advance(10)
        chat.inbound("复诊改到15日晚上", 2)
        await chat.advance(10)
        peer = await _set_stage(chat, "小周", "close_friend", 61)
        assert await chat.select("SELECT kind, status, run_seq FROM public.promises") == [
            ("care", "pending", 2)
        ]
        await chat.clock.advance_to(chat.clock.now() + timedelta(days=7, seconds=5))
        stage_sql = "SELECT stage FROM public.relationships WHERE person_id=%s"
        assert await chat.select(stage_sql, (peer,)) == [("cold",)]
        assert await chat.select("SELECT kind, status FROM public.promises") == [
            ("care", "skipped")
        ]

        chat.inbound("冷落你了，对不起", 3)
        await chat.advance(10)
        assert await chat.select(stage_sql, (peer,)) == [("cold",)]
        for seq in range(4, 8):
            await chat.clock.advance_to(chat.clock.now() + timedelta(days=1))
            chat.inbound(f"第{seq}天，赶报告辛苦了，记得歇会儿", seq)
            await chat.advance(10)
        assert (await chat.select(stage_sql, (peer,)))[0][0] in ("friend", "close_friend")
        audit = "\n".join(await _modify(chat, lambda tx: social.explain_relationship(tx, peer)))
        assert all(
            word in audit for word in ("neglect", "affection_decay", "apology", "empathy_support")
        )


async def _set_mood(
    tx: ChatTransaction,
    score: float,
    *,
    audience_person: UUID | None = None,
    reason: str | None = None,
) -> None:
    await tx.conn.execute(
        """
        INSERT INTO public.character_mood_states (
            character_id,updated_at,valence,calmness,energy,
            visibility_scope,source_scene,audience_person_ids,reason
        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """,
        (
            tx.character_id,
            tx.now,
            score,
            score,
            score,
            "self" if audience_person is None else "audience",
            "self" if audience_person is None else "private",
            None if audience_person is None else [audience_person],
            reason,
        ),
    )


async def _set_phone(tx: ChatTransaction, availability: str) -> None:
    await tx.conn.execute(
        """
        UPDATE public.schedule_blocks
        SET data=jsonb_set(data, '{phone_availability}', to_jsonb(%s::text))
        WHERE character_id=%s AND start_at<=%s AND %s<end_at
          AND superseded_at IS NULL AND NOT provisional
        """,
        (availability, tx.character_id, tx.now, tx.now),
    )


async def _hold_proactive_scans(tx: ChatTransaction) -> None:
    await tx.conn.execute(
        """
        UPDATE public.social_alarms SET due_world_time=%s
        WHERE character_id=%s AND kind='proactive_scan' AND status='pending'
        """,
        (tx.now + timedelta(days=7), tx.character_id),
    )


async def _queue_test_impulse(tx: ChatTransaction, person_id: UUID, key: str, cue: str) -> UUID:
    [(room_id,)] = await (
        await tx.conn.execute(
            "SELECT conversation_id FROM public.conversations "
            "WHERE character_id=%s AND peer_person_id=%s",
            (tx.character_id, person_id),
        )
    ).fetchall()
    candidate = ProactiveCandidate(
        person_id, ProactiveSource.SHARE_SELF_EVENT, key, cue, SELF_AUDIENCE
    )
    impulse = await social.queue_impulse(tx, room_id, person_id, candidate)
    assert impulse is not None
    await queue_proactive_thought(tx, room_id, impulse)
    return impulse


async def test_mood_changes_glance_prompt_and_actual_split_with_audience_safety(
    sandbox_database: Config,
) -> None:
    lines = ("刚有点空", "看看手机", "回寝室了", "刚才的话让我不舒服")
    response = _chat_output(*lines, warning=3)
    async with _scenario(
        _quiet_social(sandbox_database), _chat_output(), response, response
    ) as chat:
        chat.inbound("晚上好", 1, peer="甲")
        await chat.advance(10)
        [(peer_a,)] = await chat.select("SELECT peer_person_id FROM public.conversations")
        secret = "甲的体检结果还没通知家里"

        async def pace(tx: ChatTransaction) -> None:
            await _set_phone(tx, "free")
            runtime = tx.config.runtime.model_copy(
                update={"free_glance_seconds": DurationRange(minimum=60, maximum=60)}
            )
            probe = replace(tx, config=tx.config.model_copy(update={"runtime": runtime}))
            await _set_mood(tx, 0.9)
            bright = await _next_read_time(probe, tx.now, Rng(17).stream("read-glance"))
            await _set_mood(tx, -0.9, audience_person=peer_a, reason=secret)
            low = await _next_read_time(probe, tx.now, Rng(17).stream("read-glance"))
            assert bright is not None and low is not None and low > bright

        await _modify(chat, pace)
        chat.inbound("你现在有空吗", 1, peer="乙")
        await chat.advance(25)
        assert await _receive(chat, "乙") == [lines[-1]]
        low = _context(chat.provider.requests[-1])
        assert "通常回 1 条" in low and secret not in low

        await _modify(chat, lambda tx: _set_mood(tx, 0.9))
        chat.inbound("那我们聊会儿", 2, peer="乙")
        await chat.advance(25)
        assert await _receive(chat, "乙") == [lines[-1], *lines]
        assert "通常回 2 到 4 条" in _context(chat.provider.requests[-1])


async def test_private_mood_and_imprint_cannot_seed_shared_blank_facts(
    sandbox_database: Config,
) -> None:
    name, school = "林珂", "云浦小学"
    private_imprint = f"甲说小学最好的朋友叫{name}"
    private_reason = f"甲说她小学读的是{school}"

    def proposed_fact(slot: BlankFactSlot, value: str, text: str) -> Response:
        return Response(
            ChatOutput(
                reply="now",
                inner_thought="试着回答",
                messages=[MessageDraft(key="m1", text=text)],
                new_details=[
                    NewDetail(message_key="m1", text=text, fact_slot=slot, fact_value=value)
                ],
            ).model_dump_json(),
            "stop",
        )

    async with _scenario(
        _quiet_social(sandbox_database),
        _chat_output(),
        proposed_fact("childhood_best_friend", name, f"我小学最好的朋友叫{name}"),
        proposed_fact("elementary_school", school, f"我小学读的是{school}"),
        _chat_output(),
    ) as chat:
        chat.inbound("晚上好", 1, peer="甲")
        await chat.advance(10)
        [(peer_a,)] = await chat.select("SELECT peer_person_id FROM public.conversations")

        async def seed_private_social(tx: ChatTransaction) -> None:
            await _set_mood(tx, 0.7, audience_person=peer_a, reason=private_reason)
            await tx.conn.execute(
                """
                INSERT INTO public.relationship_imprints (
                    imprint_id, character_id, person_id, text, created_at, expires_at,
                    visibility_scope, source_scene, audience_person_ids
                ) VALUES (gen_random_uuid(),%s,%s,%s,%s,%s,'audience','private',%s)
                """,
                (
                    tx.character_id,
                    peer_a,
                    private_imprint,
                    tx.now,
                    tx.now + timedelta(hours=1),
                    [peer_a],
                ),
            )

        await _modify(chat, seed_private_social)
        chat.inbound("你小学最好的朋友叫什么？", 2, peer="甲")
        await chat.advance(15)
        chat.inbound("你在哪所小学读书？", 3, peer="甲")
        await chat.advance(15)
        for request in chat.provider.requests[-2:]:
            context = _context(request)
            assert private_imprint in context and private_reason in context
        snapshots = await chat.select(
            """
            SELECT t.input_snapshot->'restricted_sources'
            FROM public.thoughts t JOIN public.conversations c USING (character_id, conversation_id)
            WHERE c.peer_person_id=%s AND t.trigger_kind='read' AND t.read_watermark_seq IN (2,3)
            ORDER BY t.read_watermark_seq
            """,
            (peer_a,),
        )
        assert len(snapshots) == 2
        for (sources,) in snapshots:
            for text in (private_imprint, private_reason):
                assert {
                    "text": text,
                    "visibility_scope": "audience",
                    "source_scene": "private",
                    "audience_person_ids": [str(peer_a)],
                } in sources
        assert await chat.select(
            "SELECT count(*) FROM public.domain_events WHERE event_type='life.blank_fact_conflict'"
        ) == [(2,)]
        assert await _receive(chat, "甲") == []

        chat.inbound("来了，聊会儿", 1, peer="乙")
        await chat.advance(15)
        other_context = _context(chat.provider.requests[-1])
        assert name not in other_context and school not in other_context
        assert (
            await chat.select(
                """
            SELECT fact_key FROM public.memory_facts WHERE visibility_scope='self'
              AND fact_key IN ('childhood_best_friend','elementary_school')
            """
            )
            == []
        )


async def test_proactive_scan_and_first_send_track_audience_and_rounds(sandbox_database: Config):
    private_text = "只有甲知道的体检复诊安排"
    public_text = "今天散步经过花店"
    part_one, part_two = "看到门口摆着好多花", "想问你喜欢哪种"
    runtime = sandbox_database.runtime
    settings = runtime.social.model_copy(
        update={
            "proactive": runtime.social.proactive.model_copy(update={"per_person_daily_limit": 2})
        }
    )
    config = sandbox_database.model_copy(
        update={"runtime": runtime.model_copy(update={"social": settings})}
    )
    async with _scenario(
        config,
        _chat_output(),
        _promise(),
        _response("面试还顺利吗", asks={"P1": 0}),
        _chat_output(part_one, part_two),
        _chat_output(),
        FakeStep(_chat_output("这次不该发出"), delay_seconds=5),
    ) as chat:
        chat.inbound("打个招呼", 1, peer="甲")
        await chat.advance(10)
        chat.inbound("周四下午面试", 1, peer="乙")
        await chat.advance(10)
        [(peer_a,)] = await chat.select(
            "SELECT peer_person_id FROM public.conversations WHERE channel_conversation_key='甲'"
        )
        peer_b = await _set_stage(chat, "乙", "friend", 36)
        [(room_b,)] = await chat.select(
            "SELECT conversation_id FROM public.conversations WHERE peer_person_id=%s", (peer_b,)
        )

        async def scan(tx: ChatTransaction) -> None:
            await scan_proactive(
                tx, await world.active_schedule_block(tx.conn, tx.character_id, tx.now)
            )

        async def candidates(tx: ChatTransaction) -> None:
            await _set_phone(tx, "free")
            await _set_mood(tx, 0.9)
            for key, text, audience in (
                (
                    "block:000-m5-secret",
                    private_text,
                    room_audience("private", frozenset({peer_a})),
                ),
                ("block:000-m5-public", public_text, SELF_AUDIENCE),
            ):
                await record_episode_source(
                    tx.conn,
                    tx.character_id,
                    effect_key=key,
                    text=text,
                    occurred_at=tx.now,
                    audience=audience,
                    now=tx.now,
                )
            await tx.conn.execute(
                "UPDATE public.promises SET due_world_time=%s WHERE person_id=%s", (tx.now, peer_b)
            )
            await tx.conn.execute(
                "UPDATE public.mailbox SET due_world_time=%s WHERE kind='promise_due' AND conversation_id=%s",
                (tx.now, room_b),
            )
            await scan(tx)
            assert await (
                await tx.conn.execute("SELECT count(*) FROM public.proactive_impulses")
            ).fetchone() == (0,)

        await _modify(chat, candidates)
        await chat.advance(20)
        assert await chat.select("SELECT status FROM public.promises") == [("fulfilled",)]
        delivered = ["周四我问你", "面试还顺利吗"]
        assert await _receive(chat, "乙") == delivered

        await _modify(chat, scan)
        await chat.advance(20)
        assert await _receive(chat, "乙") == [*delivered, part_one, part_two]
        assert await chat.select(
            "SELECT status, person_id, source_id FROM public.proactive_impulses"
        ) == [("sent", peer_b, "block:000-m5-public")]
        assert await chat.select(
            "SELECT proactive_today_count, consecutive_unanswered FROM public.relationships WHERE person_id=%s",
            (peer_b,),
        ) == [(1, 1)]
        context = _context(chat.provider.requests[-1])
        assert public_text in context and private_text not in context

        async def queue(tx: ChatTransaction, source_id: str) -> None:
            candidate = ProactiveCandidate(
                peer_b, ProactiveSource.SHARE_SELF_EVENT, source_id, public_text, SELF_AUDIENCE
            )
            impulse = await social.queue_impulse(tx, room_b, peer_b, candidate)
            assert impulse is not None
            await queue_proactive_thought(tx, room_b, impulse)

        await _modify(chat, lambda tx: queue(tx, "m5:abandoned"))
        await chat.advance(10)
        assert await chat.select(
            "SELECT status FROM public.proactive_impulses WHERE source_id='m5:abandoned'"
        ) == [("abandoned",)]

        await _modify(chat, lambda tx: queue(tx, "m5:expired"))
        await chat.advance(1)
        await _modify(chat, lambda tx: _set_phone(tx, "brief"))
        await chat.advance(25)
        assert await chat.select(
            "SELECT status FROM public.proactive_impulses WHERE source_id='m5:expired'"
        ) == [("expired",)]
        assert await _receive(chat, "乙") == [*delivered, part_one, part_two]
        assert await chat.select(
            "SELECT proactive_today_count, consecutive_unanswered FROM public.relationships WHERE person_id=%s",
            (peer_b,),
        ) == [(1, 1)]


async def test_recovered_proactive_no_delivery_releases_quota_and_peer_slot(
    sandbox_database: Config,
) -> None:
    runtime = sandbox_database.runtime
    settings = runtime.social.model_copy(
        update={"proactive": runtime.social.proactive.model_copy(update={"global_daily_limit": 1})}
    )
    config = sandbox_database.model_copy(
        update={"runtime": runtime.model_copy(update={"social": settings})}
    )
    async with _scenario(
        config,
        _chat_output(),
        _chat_output(),
        _chat_output("想问问你这几天过得怎么样"),
        _chat_output("刚好有空，和你打个招呼"),
    ) as chat:
        for peer in ("甲", "乙"):
            chat.inbound("打个招呼", 1, peer=peer)
            await chat.advance(10)
        await _modify(chat, _hold_proactive_scans)
        peer_a = await _set_stage(chat, "甲", "friend", 36)
        peer_b = await _set_stage(chat, "乙", "friend", 36)
        await _modify(chat, lambda tx: _set_phone(tx, "free"))
        impulse = await _modify(
            chat, lambda tx: _queue_test_impulse(tx, peer_a, "before-crash", "想和甲聊两句")
        )
        await chat.advance(1)
        [(entry_id,)] = await chat.select(
            "SELECT outbox_id FROM public.outbox WHERE proactive_impulse_id=%s AND status='planned'",
            (impulse,),
        )

        async def simulate_crash_recovery(tx: ChatTransaction) -> None:
            # Commit the first-send transition, as a crash would, with no CliSim delivery.
            assert await begin_send(tx, entry_id) is not None
            assert entry_id in await recover_outbox(tx)
            assert await social.proactive_counts(tx, peer_a) == (1, 1)
            await tx.conn.execute(
                """
                UPDATE public.mailbox SET reconcile_attempts=%s, due_world_time=%s
                WHERE character_id=%s AND kind='reconcile' AND ref=%s
                """,
                (
                    _RECONCILE_LOOKUP_LIMIT - 2,
                    tx.now + timedelta(seconds=3),
                    tx.character_id,
                    str(entry_id),
                ),
            )

        status = """
            SELECT o.status, i.status, m.reconcile_attempts, m.status
            FROM public.outbox o
            JOIN public.proactive_impulses i ON i.impulse_id=o.proactive_impulse_id
            JOIN public.mailbox m ON m.character_id=o.character_id
              AND m.kind='reconcile' AND m.ref=o.outbox_id::text
            WHERE o.outbox_id=%s
        """
        await _modify(chat, simulate_crash_recovery)
        await chat.advance(5)
        assert await chat.select(status, (entry_id,)) == [
            ("unverified", "queued", _RECONCILE_LOOKUP_LIMIT - 1, "pending")
        ]
        assert await _modify(chat, lambda tx: social.proactive_counts(tx, peer_b)) == (0, 1)
        next_day = chat.clock.now() + timedelta(days=1)

        async def set_last_lookup(tx: ChatTransaction) -> None:
            await tx.conn.execute(
                "UPDATE public.mailbox SET due_world_time=%s WHERE kind='reconcile' AND ref=%s",
                (next_day + timedelta(seconds=30), str(entry_id)),
            )

        await _modify(chat, set_last_lookup)
        await chat.clock.advance_to(next_day)
        assert await _modify(chat, lambda tx: social.proactive_counts(tx, peer_b)) == (0, 0)
        await _modify(chat, lambda tx: _set_phone(tx, "free"))
        await _modify(
            chat, lambda tx: _queue_test_impulse(tx, peer_b, "next-day", "今天想和乙聊两句")
        )
        await chat.advance(15)
        assert await _receive(chat, "乙") == ["刚好有空，和你打个招呼"]
        assert await chat.select(status, (entry_id,)) == [
            ("unverified", "queued", _RECONCILE_LOOKUP_LIMIT - 1, "pending")
        ]

        await chat.advance(20)
        assert await chat.select(status, (entry_id,)) == [
            ("failed", "expired", _RECONCILE_LOOKUP_LIMIT, "done")
        ]
        assert await _receive(chat, "甲") == []

        async def queue_again(tx: ChatTransaction) -> UUID | None:
            [(room_id,)] = await (
                await tx.conn.execute(
                    "SELECT conversation_id FROM public.conversations WHERE peer_person_id=%s",
                    (peer_a,),
                )
            ).fetchall()
            candidate = ProactiveCandidate(
                peer_a, ProactiveSource.SHARE_SELF_EVENT, "after-recovery", "问候", SELF_AUDIENCE
            )
            return await social.queue_impulse(tx, room_id, peer_a, candidate)

        assert await _modify(chat, queue_again) is not None
