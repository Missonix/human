"""Real database scenarios for memory recall, consistency, and evolution."""

from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from json import dumps, loads
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from conftest import DatabaseFactory
from psycopg.rows import TupleRow

from human.channels.base import Receipt
from human.channels.cli_sim import CliSim, SendStep
from human.config import Config, DurationRange
from human.core.clock import TZ, Clock, ClockEvent, RealClock, SimClock
from human.llm.embedder import Embedder, FakeEmbedder, RecordedEmbedder
from human.llm.provider import FakeProvider, Request, Response
from human.memory.models import AudiencePolicy, Episode, SourceScene, VisibilityScope
from human.memory.privacy import SELF_AUDIENCE
from human.memory.tokenizer import ChineseTokenizer, normalize_term
from human.runtime.life import Life, ModeChange, start_runtime, switch_mode
from human.store import memory, world
from human.store.chat import (
    ChatStore,
    ChatTransaction,
    Inbound,
    Mode,
    add_group_member,
    channel_person,
    create_group,
    read_character,
)
from human.store.chat_outbox import confirm_sent
from human.store.db import connect
from human.store.memory_evolution import record_public_term
from human.store.memory_jobs import record_episode_source

pytestmark = pytest.mark.asyncio
_EVO_START = datetime(2026, 12, 4, 10, tzinfo=TZ)
_EVO_TERM = "我勒个骚刚"
_EVO_MENTION = "口琴店老王"


class _EvolutionProvider(FakeProvider):
    def __init__(
        self,
        clock: Clock,
        terms: Sequence[str],
        names: Sequence[str],
    ) -> None:
        super().__init__(clock)
        self.terms = terms
        self.names = names
        self.next_chat_body: str | None = None

    def has_script(self, route: str | None, purpose: str | None) -> bool:
        return (route, purpose) in (("digest", "digest"), ("consolidate", "consolidate"))

    async def complete(self, request: Request) -> Response:
        self.requests.append(request)
        if request.purpose == "digest":
            content = request.messages[1]["content"]
            assert isinstance(content, str)
            messages = [row for row in loads(content)["messages"] if row["direction"] == "inbound"]

            def source_ids(term: str) -> list[str]:
                return [row["message_id"] for row in messages if term in row["text"]]

            output = {
                "terms": [
                    {"term": term, "source_message_ids": ids, "character_fit": True}
                    for term in self.terms
                    if (ids := source_ids(term))
                ],
                "person_mentions": [
                    {"display_name": name, "source_message_ids": ids}
                    for name in self.names
                    if (ids := source_ids(name))
                ],
            }
        elif request.purpose == "consolidate":
            output = {"episodes": []}
        elif self.next_chat_body is not None:
            output = {
                "reply": "now",
                "inner_thought": "回一句",
                "messages": [
                    {"key": "m1", "text": self.next_chat_body},
                ],
            }
            self.next_chat_body = None
        else:
            output = {"reply": "seen_no_reply", "inner_thought": "先看看"}
        return Response(dumps(output, ensure_ascii=False), "stop")


@dataclass
class _EvolutionScene:
    life: Life
    clock: SimClock
    provider: _EvolutionProvider
    config: Config

    async def rows(self, query: str, *params: object) -> list[TupleRow]:
        async with connect(self.config) as conn:
            return await (await conn.execute(query, params)).fetchall()

    async def mutate[T](self, mutation: Callable[[ChatTransaction], Awaitable[T]]) -> T:
        async def apply() -> T:
            async with self.life.store.transaction(self.clock, "演化场景的来源入账") as tx:
                return await mutation(tx)

        task = self.clock.spawn(apply(), name="m4-evolution-input")
        await self.clock.advance(timedelta())
        return task.result()

    async def group(self, key: str, *names: str) -> tuple[UUID, dict[str, UUID]]:
        async def add(tx: ChatTransaction) -> tuple[UUID, dict[str, UUID]]:
            room = await create_group(tx, key, key)
            people = {name: await channel_person(tx, name, name) for name in names}
            for person in people.values():
                await add_group_member(tx, room, person, tx.now)
            return room, people

        return await self.mutate(add)

    def prompts(self, purpose: str) -> list[str]:
        return [
            dumps(req.messages, ensure_ascii=False)
            for req in self.provider.requests
            if req.purpose == purpose
        ]

    async def input(self, inbound: Inbound, *, reply: str | None = None) -> str:
        before = len(self.prompts("chat"))
        self.provider.next_chat_body = reply
        self.life.submit(inbound)
        for _ in range(15):
            await self.clock.advance(timedelta(minutes=2))
            if len(self.prompts("chat")) > before:
                return self.prompts("chat")[-1]
        pytest.fail("等待真实聊天请求超时")

    async def sleep(self, *, wake: bool = True) -> tuple[datetime, datetime]:
        [(bedtime, wake_time)] = await self.rows(
            """
            SELECT start_at,end_at FROM public.schedule_blocks WHERE data->>'kind'='sleep'
            AND start_at > %s AND NOT provisional AND superseded_at IS NULL
            ORDER BY start_at LIMIT 1
            """,
            self.clock.now(),
        )
        await self.clock.advance_to((wake_time if wake else bedtime) + timedelta(minutes=1))
        return bedtime, wake_time


@asynccontextmanager
async def _evolution_scene(
    database_factory: DatabaseFactory,
    *,
    terms: Sequence[str] = (_EVO_TERM,),
    names: Sequence[str] = (_EVO_MENTION,),
    send_steps: Sequence[SendStep] = (),
    provider_type: type[_EvolutionProvider] = _EvolutionProvider,
) -> AsyncIterator[_EvolutionScene]:
    config = (await database_factory(as_of=_EVO_START)).config
    zero = DurationRange(minimum=0, maximum=0)
    config = config.model_copy(
        update={
            "runtime": config.runtime.model_copy(
                update={
                    "free_glance_seconds": zero,
                    "class_glance_seconds": zero,
                    "read_quiet_seconds": 0,
                    "thinking_seconds": zero,
                    "typing_jitter_seconds": 0,
                    "reconcile_seconds": 30 * 60,
                }
            )
        }
    )
    providers: list[_EvolutionProvider] = []

    def provider_factory(clock: Clock) -> FakeProvider:
        provider = provider_type(clock, terms, names)
        providers.append(provider)
        return provider

    await switch_mode(config, "normal")
    life = await start_runtime(
        config,
        provider_factory=provider_factory,
        channel_factory=lambda clock: CliSim(config, clock, send_steps=send_steps),
    )
    try:
        assert isinstance(life.clock, SimClock)
        yield _EvolutionScene(life, life.clock, providers[0], config)
    finally:
        await life.stop()


async def test_term_rounds_and_public_source_cooldown_remain_independent(
    database_factory: DatabaseFactory,
) -> None:
    steps = [SendStep(outcome="uncertain"), SendStep()]
    async with _evolution_scene(database_factory, send_steps=steps) as scene:
        for _ in range(31):
            scene.life.submit(Inbound("甲", f"{_EVO_TERM}，{_EVO_MENTION}又来修琴了"))
        await scene.clock.advance(timedelta(minutes=12))
        assert len(scene.prompts("digest")) == 2
        assert await scene.rows(
            """
            SELECT count(*),count(DISTINCT session_key) FROM public.term_exposures
            JOIN public.learned_terms USING (character_id,term_id) WHERE term = %s
            """,
            _EVO_TERM,
        ) == [(31, 1)]
        assert await scene.rows(
            """
            SELECT status,mention_count,mention_sessions FROM public.people
            JOIN public.person_scoped_profiles USING (character_id,person_id)
            WHERE normalized_display_name IS NOT NULL
            """
        ) == [("candidate", 31, 1)]

        async def public_evidence(
            tx: ChatTransaction, observations: Sequence[tuple[str, str, str]]
        ) -> None:
            for origin, uid, excerpt in observations:
                await record_public_term(
                    tx.conn,
                    tx.character_id,
                    term=_EVO_TERM,
                    source_origin_key=origin,
                    item_uid=uid,
                    excerpt_text=excerpt,
                    occurred_at=tx.now,
                )

        async def one_source(tx: ChatTransaction) -> None:
            await public_evidence(
                tx,
                (
                    ("rss-public:论坛甲", "item1", f"论坛甲公开说{_EVO_TERM}"),
                    ("rss-public:论坛甲", "item1", f"论坛甲重抓{_EVO_TERM}"),
                    ("rss-public:论坛甲", "item2", f"论坛甲另帖也说{_EVO_TERM}"),
                ),
            )

        await scene.mutate(one_source)
        await scene.sleep()
        assert await scene.rows(
            "SELECT status FROM public.learned_terms WHERE term = %s", _EVO_TERM
        ) == [("heard",), ("heard",)]

        scene.life.submit(Inbound("甲", f"{_EVO_TERM}，{_EVO_MENTION}今天又出现"))
        await scene.clock.advance(timedelta(minutes=12))
        await scene.sleep()
        assert await scene.rows(
            "SELECT source_scene,status FROM public.learned_terms WHERE term = %s ORDER BY source_scene",
            _EVO_TERM,
        ) == [("private", "adopted"), ("public", "heard")]
        assert await scene.rows(
            """
            SELECT status,mention_count,mention_sessions FROM public.people
            JOIN public.person_scoped_profiles USING (character_id,person_id)
            WHERE normalized_display_name IS NOT NULL
            """
        ) == [("active", 32, 2)]

        peer_b = await scene.input(Inbound("乙", "还没醒吗"))
        assert _EVO_TERM not in peer_b and _EVO_MENTION not in peer_b
        _, members = await scene.group("m4-兴趣群", "甲", "乙")
        group = await scene.input(
            Inbound(
                "甲的群昵称",
                "该去买早餐了",
                "m4-兴趣群",
                conversation_kind="group",
                sender_person_id=members["甲"],
            )
        )
        assert _EVO_TERM not in group and _EVO_MENTION not in group

        # Use the private form shortly before sleep so a next-day check remains in cooldown.
        [(bedtime,)] = await scene.rows(
            """
            SELECT start_at FROM public.schedule_blocks
            WHERE data->>'kind'='sleep' AND start_at>%s AND NOT provisional
              AND superseded_at IS NULL ORDER BY start_at LIMIT 1
            """,
            scene.clock.now(),
        )
        await scene.clock.advance_to(bedtime - timedelta(hours=2))
        one = await scene.input(Inbound("甲", "你怎么说来着"), reply=_EVO_TERM)
        assert "近期顺口词" in one and _EVO_TERM in one
        assert await scene.rows("SELECT status FROM public.outbox") == [("unverified",)]
        two = await scene.input(Inbound("甲", "再说一遍嘛"), reply=_EVO_TERM)
        assert "近期顺口词" in two
        [(new_sent,)] = await scene.rows(
            "SELECT sent_world_time FROM public.outbox WHERE status='sent'"
        )
        await scene.clock.advance_to(new_sent + timedelta(minutes=31))
        term_usage = (
            "SELECT source_scene,use_count,last_used_world_time "
            "FROM public.learned_terms WHERE term=%s ORDER BY source_scene"
        )
        expected_usage = [("private", 2, new_sent), ("public", 0, None)]
        assert await scene.rows(term_usage, _EVO_TERM) == expected_usage
        [(old_outbox, old_receipt, old_sent)] = await scene.rows(
            "SELECT outbox_id,channel_receipt,sent_world_time FROM public.outbox ORDER BY sent_world_time LIMIT 1"
        )
        assert old_sent < new_sent

        async def replay(tx: ChatTransaction) -> None:
            await confirm_sent(tx, old_outbox, Receipt(old_receipt, old_sent))

        await scene.mutate(replay)
        assert await scene.rows(term_usage, _EVO_TERM) == expected_usage
        assert await scene.rows("SELECT count(*) FROM public.outbox_used_terms WHERE applied") == [
            (2,)
        ]

        async def second_source(tx: ChatTransaction) -> None:
            await public_evidence(tx, (("rss-public:论坛乙", "item2", f"论坛乙公开说{_EVO_TERM}"),))

        await scene.mutate(second_source)
        assert await scene.rows(
            """
            SELECT count(*),count(DISTINCT source_origin_key) FROM public.term_exposures
            WHERE is_public_source
            """
        ) == [(3, 2)]
        await scene.sleep()

        [(public_count, public_last, public_example)] = await scene.rows(
            """
            SELECT use_count,last_used_world_time,example_text FROM public.learned_terms
            WHERE term=%s AND source_scene='public' AND status='adopted'
            """,
            _EVO_TERM,
        )
        assert public_count == 0 and public_last is None
        assert "公开说" in public_example and _EVO_MENTION not in public_example
        peer_a = await scene.input(Inbound("甲", "你早上忙完了吗"))
        peer_b = await scene.input(Inbound("乙", "我刚醒，你呢"))
        assert "近期顺口词" not in peer_a
        assert "近期顺口词" in peer_b and _EVO_TERM in peer_b
        assert _EVO_MENTION not in peer_b


async def test_fade_counts_only_new_rounds_and_reactivation_obeys_weekly_caps(
    database_factory: DatabaseFactory,
) -> None:
    fade = "哈喽摸鱼铃"
    alternatives = ("先坐摸鱼凳", "再喝飞鸟茶", "最后抖毯子")
    async with _evolution_scene(database_factory, terms=(fade, *alternatives), names=()) as scene:
        basis = scene.clock.now() - timedelta(days=31)
        for offset in (0, 1, 50):
            scene.life.submit(
                Inbound(
                    "甲",
                    f"今天说{fade}",
                    sent_world_time=basis + timedelta(minutes=offset),
                )
            )
        await scene.clock.advance(timedelta(minutes=12))
        await scene.sleep()
        assert await scene.rows("SELECT status FROM public.learned_terms WHERE term=%s", fade) == [
            ("adopted",)
        ]
        await scene.sleep()
        [(status, faded_at)] = await scene.rows(
            "SELECT status,faded_at FROM public.learned_terms WHERE term=%s", fade
        )
        assert status == "faded"

        # Even a late-persisted, well-separated historical exposure occurred before faded_at.
        scene.life.submit(Inbound("甲", f"又说{fade}", sent_world_time=basis + timedelta(days=1)))
        scene.life.submit(Inbound("甲", fade + "，" + "，".join(alternatives)))
        await scene.clock.advance(timedelta(minutes=12))
        await scene.sleep()
        assert await scene.rows("SELECT status FROM public.learned_terms WHERE term=%s", fade) == [
            ("faded",)
        ]
        for _ in range(2):
            scene.life.submit(Inbound("甲", fade + "，" + "，".join(alternatives)))
        await scene.clock.advance(timedelta(minutes=12))
        await scene.sleep()
        assert await scene.rows(
            """
            SELECT count(*) FROM public.term_exposures e JOIN public.learned_terms
              USING (character_id,term_id) WHERE term=%s AND observed_world_time > %s
            """,
            fade,
            faded_at,
        ) == [(3,)]
        assert await scene.rows(
            """
            SELECT count(*) FILTER (WHERE status='adopted'),count(*) FILTER (WHERE status='heard')
            FROM public.learned_terms WHERE origin='learned'
            """
        ) == [(2, 2)]
        assert await scene.rows(
            "SELECT count(*) FROM public.domain_events WHERE event_type='memory.term_adopted'"
        ) == [(3,)]


async def test_group_dictionary_keeps_legacy_lexemes_then_expires_for_new_member(
    database_factory: DatabaseFactory,
) -> None:
    term = "魔法奇遇晚餐边"
    episode_text = f"那次{term}的晚饭订在港口旁的十九号桌"
    marker = "港口旁的十九号桌"
    async with _evolution_scene(database_factory, terms=(term,), names=()) as scene:
        group, people = await scene.group("m4-旧传闻", "甲", "乙")
        policy = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.GROUP, tuple(people.values()))

        async def old_episode(tx: ChatTransaction) -> None:
            await record_episode_source(
                tx.conn,
                tx.character_id,
                effect_key="legacy-token-bucket",
                text=episode_text,
                occurred_at=tx.now,
                audience=policy,
                now=tx.now,
            )

        await scene.mutate(old_episode)
        [(old_tokens,)] = await scene.rows(
            "SELECT search_tokens FROM public.memory_episodes WHERE source_effect_key=%s",
            "legacy-token-bucket",
        )
        assert normalize_term(term) not in old_tokens
        assert set(old_tokens) & ChineseTokenizer().tokenize(term)

        def inbound(body: str) -> Inbound:
            return Inbound(
                "甲的群昵称",
                body,
                "m4-旧传闻",
                conversation_kind="group",
                sender_person_id=people["甲"],
            )

        for _ in range(2):
            scene.life.submit(inbound(term))
        await scene.clock.advance(timedelta(minutes=35))
        scene.life.submit(inbound(term))
        await scene.clock.advance(timedelta(minutes=12))
        await scene.sleep()
        assert await scene.rows(
            "SELECT status,source_scene FROM public.learned_terms WHERE term=%s",
            term,
        ) == [("adopted", "group")]
        first = await scene.input(inbound(term))
        assert marker in first and "近期顺口词" in first

        async def join(tx: ChatTransaction) -> None:
            newcomer = await channel_person(tx, "丙", "丙")
            await add_group_member(tx, group, newcomer, tx.now)

        await scene.mutate(join)
        second = await scene.input(inbound(term))
        assert marker not in second and "近期顺口词" not in second
        assert await scene.rows(
            """
            SELECT e.episode_id::text = ANY(ARRAY(
                SELECT jsonb_array_elements_text(t.input_snapshot->'memory_episode_ids')
            ))
            FROM public.memory_episodes e
            JOIN public.thoughts t ON t.character_id = e.character_id
            WHERE e.source_effect_key=%s AND t.conversation_id=%s AND t.input_snapshot IS NOT NULL
            ORDER BY t.thought_seq DESC LIMIT 2
            """,
            "legacy-token-bucket",
            group,
        ) == [(False,), (True,)]


_CONSISTENCY_AT = datetime(2026, 12, 3, 10, tzinfo=TZ)
_WECHAT_FIRST = "我不怎么玩微信，QQ就行"
_WECHAT_SECOND = "以前号被封了，新号卡在好友辅助验证，注册不了"
_BLANK_QUESTION = "你小学最好的朋友叫什么？"


def _chat_reply(*parts: str, **fields: object) -> Response:
    return Response(
        dumps(
            {
                "reply": "now" if parts else "seen_no_reply",
                "inner_thought": "想了一下",
                "messages": [{"key": f"m{i}", "text": part} for i, part in enumerate(parts, 1)],
                **fields,
            },
            ensure_ascii=False,
        ),
        "stop",
    )


def _blank_reply(name: str) -> Response:
    return _chat_reply(
        f"叫{name}",
        new_details=[
            {
                "message_key": "m1",
                "text": f"小学最好的朋友叫{name}",
                "fact_slot": "childhood_best_friend",
                "fact_value": name,
            }
        ],
    )


@asynccontextmanager
async def _guard_runtime(
    config: Config,
    script: Sequence[Response],
    *,
    embedder: Embedder | None = None,
    send_steps: Sequence[SendStep] = (),
    thinking_seconds: int = 0,
    quiet_seconds: int = 0,
    digest: Sequence[Response] = (),
    normal: bool = True,
) -> AsyncIterator[tuple[Life, SimClock, FakeProvider]]:
    zero = DurationRange(minimum=0, maximum=0)
    config = config.model_copy(
        update={
            "runtime": config.runtime.model_copy(
                update={
                    "free_glance_seconds": zero,
                    "class_glance_seconds": zero,
                    "read_quiet_seconds": quiet_seconds,
                    "thinking_seconds": DurationRange(
                        minimum=thinking_seconds, maximum=thinking_seconds
                    ),
                    "typing_jitter_seconds": 0,
                    "rethink_seconds": 180,
                }
            )
        }
    )
    mode: Mode = "normal" if normal else "paused"
    await switch_mode(config, mode)
    captured: list[FakeProvider] = []

    def provider_factory(clock: Clock) -> FakeProvider:
        provider = FakeProvider(
            clock,
            [*script, *([_chat_reply()] * 12)],
            by_request={("digest", "digest"): digest} if digest else None,
        )
        captured.append(provider)
        return provider

    life = await start_runtime(
        config,
        provider_factory=provider_factory,
        embedder=embedder,
        channel_factory=lambda clock: CliSim(config, clock, send_steps=send_steps),
    )
    assert isinstance(life.clock, SimClock)
    try:
        async with connect(config) as conn:
            state = await (
                await conn.execute(
                    "SELECT mode FROM public.character_state WHERE character_id = %s",
                    (life.store.character_id,),
                )
            ).fetchone()
            block = await world.active_schedule_block(
                conn, life.store.character_id, life.clock.now()
            )
        assert state == (mode,)
        assert block is not None and not block.provisional
        assert block.block.phone_availability != "unavailable"
        yield life, life.clock, captured[0]
    finally:
        await life.stop()


async def _guard_rows(config: Config, query: str, *params: object) -> list[TupleRow]:
    async with connect(config) as conn:
        return await (await conn.execute(query, params)).fetchall()


async def _actual_deliveries(config: Config) -> list[TupleRow]:
    return await _guard_rows(
        config,
        "SELECT channel_conversation_key, content FROM public.cli_sim_deliveries "
        "WHERE kind = 'message' ORDER BY sim_seq",
    )


def _chat_requests(provider: FakeProvider) -> list[str]:
    return [
        dumps(request.messages, ensure_ascii=False)
        for request in provider.requests
        if (request.route, request.purpose) == ("chat", "chat")
    ]


async def test_recorded_vectors_reach_model_beyond_thirty_transcript_messages(
    database_factory: DatabaseFactory,
) -> None:
    config = (await database_factory(as_of=_CONSISTENCY_AT)).config
    embedder = RecordedEmbedder(
        Path(__file__).parents[1] / "fixtures/embeddings/m4_bge_m3_vectors.json"
    )
    queries = ("你室友考研怎么样了", "你表哥宁波那家咖啡店开得还好吗")
    documents = (
        "我室友在考研，最近每天都在图书馆刷真题，宿舍里大家都轻手轻脚的",
        "上周聊到我表哥在宁波开了家精品手冲咖啡店，刚开业回头客还挺多",
    )
    ids = (uuid4(), uuid4())
    vectors = await embedder.embed_documents(documents)
    interference = await embedder.embed_queries(queries)
    character, _ = await read_character(config)
    clock = RealClock()
    try:
        async with ChatStore(config, character).transaction(clock, "准备已录制向量") as tx:
            for episode_id, text, vector in zip(ids, documents, vectors, strict=True):
                assert await memory.insert_episode(
                    tx,
                    Episode(
                        episode_id,
                        text,
                        _CONSISTENCY_AT - timedelta(days=11),
                        SELF_AUDIENCE,
                        embedding=tuple(vector),
                    ),
                    fingerprint=embedder.fingerprint,
                )
            private = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (uuid4(),))
            for index in range(56):
                assert await memory.insert_episode(
                    tx,
                    Episode(
                        uuid4(),
                        f"另一人私聊近邻{index}",
                        _CONSISTENCY_AT - timedelta(days=2),
                        private,
                        embedding=tuple(interference[index % 2]),
                    ),
                    fingerprint=embedder.fingerprint,
                )
    finally:
        await clock.close()

    async with _guard_runtime(
        config,
        [_chat_reply(), _chat_reply()],
        embedder=embedder,
        normal=False,
    ) as (life, sim, provider):
        # The burst arrives at one world instant. Ingest order breaks the transcript tie.
        life.submit(Inbound("小周", documents[1], channel_seq=1))
        life.submit(Inbound("小周", "已经掉出短期记录的独特填充", channel_seq=2))
        for seq in range(3, 32):
            life.submit(Inbound("小周", "完全无关的量子力学超导材料公式", channel_seq=seq))
        life.submit(Inbound("小周", queries[0], channel_seq=32))
        life.submit(Inbound("小周", queries[1], channel_seq=33))
        life.submit(ModeChange("normal"))
        await sim.advance(timedelta(seconds=15))
        life.submit(Inbound("小周", queries[1], channel_seq=34))
        await sim.advance(timedelta(seconds=15))

        requests = _chat_requests(provider)
        assert len(requests) == 2
        for eid, text in zip(ids, documents, strict=True):
            assert f"episode_id={eid}" in requests[0] and text in requests[0]
        assert f"episode_id={ids[1]}" in requests[1] and documents[1] in requests[1]
        for request in requests:
            assert "另一人私聊近邻" not in request
            assert "已经掉出短期记录的独特填充" not in request
        snapshots = await _guard_rows(
            config,
            "SELECT input_snapshot -> 'memory_episode_ids', input_snapshot -> 'message_ids' "
            "FROM public.thoughts WHERE status = 'done' ORDER BY thought_seq",
        )
        out_of_window = {
            message_id
            for (message_id,) in await _guard_rows(
                config, "SELECT message_id::text FROM public.messages WHERE channel_seq IN (1, 2)"
            )
        }
        assert len(out_of_window) == 2
        assert await _guard_rows(
            config,
            "SELECT count(DISTINCT sent_world_time) FROM public.messages WHERE channel_seq <= 33",
        ) == [(1,)]
        assert [len(message_ids) for _, message_ids in snapshots] == [30, 30]
        assert all(out_of_window.isdisjoint(message_ids) for _, message_ids in snapshots)
        assert {str(eid) for eid in ids} <= set(snapshots[0][0])
        assert str(ids[1]) in snapshots[1][0]
        assert await _actual_deliveries(config) == []

    async with _guard_runtime(config, [_chat_reply()], embedder=None) as (life, sim, provider):
        life.submit(Inbound("小周", queries[0], channel_seq=35))
        await sim.advance(timedelta(seconds=15))
        (request,) = _chat_requests(provider)
        assert f"episode_id={ids[0]}" not in request and documents[0] not in request


async def test_fact_only_digest_reaches_prompt_after_source_leaves_transcript(
    database_factory: DatabaseFactory,
) -> None:
    config = (await database_factory(as_of=_CONSISTENCY_AT)).config
    original = "我换工作了，在山塘书店做编辑。"
    fact = "山塘书店编辑"
    digest = Response(
        dumps(
            {
                "facts": [
                    {
                        "subject": "对方",
                        "fact_key": "job",
                        "value": fact,
                        "valid_from": _CONSISTENCY_AT.isoformat(),
                    }
                ]
            },
            ensure_ascii=False,
        ),
        "stop",
    )
    empty = Response('{"facts":[]}', "stop")
    async with _guard_runtime(config, [_chat_reply()] * 3, digest=(digest, empty, empty)) as (
        life,
        sim,
        provider,
    ):
        life.submit(Inbound("小周", original, channel_seq=1))
        await sim.advance(timedelta(minutes=10, seconds=2))
        assert await _guard_rows(
            config, "SELECT value FROM public.memory_facts WHERE fact_key = 'job'"
        ) == [(fact,)]
        assert await _guard_rows(
            config, "SELECT count(*) FROM public.memory_episodes WHERE text LIKE %s", "%山塘书店%"
        ) == [(0,)]
        for seq in range(2, 33):
            life.submit(Inbound("小周", f"闲聊{seq}", channel_seq=seq))
        question = "还记得我现在的工作吗？"
        life.submit(Inbound("小周", question, channel_seq=33))
        await sim.advance(timedelta(seconds=5))
        life.submit(Inbound("另一位", question, channel_seq=1))
        await sim.advance(timedelta(seconds=5))
        _, visible, hidden = _chat_requests(provider)
        assert original not in visible and "【记得的事实】" in visible and fact in visible
        assert fact not in hidden


@pytest.mark.parametrize(
    ("next_name", "other_scope", "new_mention", "extra_group"),
    [
        ("老王", "private", False, False),
        ("王师傅", "private", False, False),
        ("老王", "group", False, False),
        ("老王", "group", True, False),
        ("老王", "group", False, True),
    ],
    ids=["same-name", "alias", "group-exact-bucket", "group-new-mention", "multiple-groups"],
)
async def test_digest_facts_close_existing_scoped_person_timeline(
    database_factory: DatabaseFactory,
    next_name: str,
    other_scope: str,
    new_mention: bool,
    extra_group: bool,
) -> None:
    original = "老王在甲公司工作。"
    current = f"{next_name}换到乙公司了。"
    group_source = "另外有位老王在丙公司工作。"
    extra_source = "另一个群里的老王在丁公司工作。"
    employment = {
        original: ("老王", "甲公司"),
        current: (next_name, "乙公司"),
        group_source: ("老王", "丙公司"),
        extra_source: ("老王", "丁公司"),
    }

    class JobHistoryProvider(_EvolutionProvider):
        async def complete(self, request: Request) -> Response:
            reply = await super().complete(request)
            if request.purpose != "digest":
                return reply
            source = request.messages[1]["content"]
            assert isinstance(source, str) and reply.content is not None
            output = loads(reply.content)
            for message in loads(source)["messages"]:
                text = message["text"]
                if text not in employment:
                    continue
                subject, company = employment[text]
                output["facts"] = [
                    {
                        "subject": subject,
                        "fact_key": "job",
                        "value": company,
                        "valid_from": message["sent_world_time"],
                    }
                ]
                if text == current and not new_mention:
                    output["person_mentions"] = []
            return Response(dumps(output, ensure_ascii=False), "stop")

    async with _evolution_scene(
        database_factory, terms=(), names=("老王",), provider_type=JobHistoryProvider
    ) as scene:
        await scene.input(Inbound("甲", original))
        await scene.clock.advance(timedelta(minutes=10))
        [(person_id, status)] = await scene.rows(
            """
            SELECT person_id, status FROM public.people
            JOIN public.person_mentions USING (character_id, person_id)
            WHERE display_name = '老王'
            """
        )
        assert status == "candidate"
        assert await scene.rows(
            "SELECT subject_person_id, value FROM public.memory_facts WHERE fact_key = 'job'"
        ) == [(person_id, "甲公司")]

        other_source = group_source if other_scope == "group" else "我认识的老王刚来取琴。"
        if other_scope == "group":
            _, group_members = await scene.group("琴友群", "甲", "乙")
            other_inbound = Inbound(
                "乙",
                other_source,
                "琴友群",
                conversation_kind="group",
                sender_person_id=group_members["乙"],
            )
        else:
            other_inbound = Inbound("乙", other_source)
        await scene.input(other_inbound)
        await scene.clock.advance(timedelta(minutes=10))
        [(other_person,)] = await scene.rows(
            """
            SELECT pm.person_id FROM public.person_mentions pm
            JOIN public.messages m ON pm.character_id = m.character_id
                AND pm.source_message_id = m.message_id
            WHERE m.content = %s
            """,
            other_source,
        )
        assert other_person != person_id
        assert set(
            await scene.rows(
                "SELECT person_id, source_scene FROM public.person_scoped_profiles "
                "WHERE person_id = ANY(%s::uuid[])",
                [person_id, other_person],
            )
        ) == {(person_id, "private"), (other_person, other_scope)}
        if extra_group:
            _, extra_members = await scene.group("读书群", "甲", "丙")
            await scene.input(
                Inbound(
                    "丙",
                    extra_source,
                    "读书群",
                    conversation_kind="group",
                    sender_person_id=extra_members["丙"],
                )
            )
            await scene.clock.advance(timedelta(minutes=10))
            [(extra_person,)] = await scene.rows(
                "SELECT subject_person_id FROM public.memory_facts WHERE value = to_jsonb('丁公司'::text)"
            )
            assert extra_person not in (person_id, other_person)

        async def add_alias(tx: ChatTransaction) -> None:
            await tx.conn.execute(
                "UPDATE public.person_scoped_profiles SET aliases = ARRAY['王师傅'] "
                "WHERE character_id = %s AND person_id = ANY(%s::uuid[])",
                (tx.character_id, [person_id, other_person]),
            )

        if next_name != "老王":
            await scene.mutate(add_alias)

        changed_at = scene.clock.now()
        await scene.input(Inbound("甲", current, sent_world_time=changed_at))
        await scene.clock.advance(timedelta(minutes=10))
        assert await scene.rows(
            """
            SELECT subject_person_id, value, valid_until FROM public.memory_facts
            WHERE fact_key = 'job' AND superseded_world_time IS NULL AND source_scene = 'private'
            ORDER BY valid_from
            """,
        ) == [(person_id, "甲公司", changed_at), (person_id, "乙公司", None)]
        assert await scene.rows(
            "SELECT count(*) FROM public.person_mentions WHERE person_id = %s", person_id
        ) == [(2 if new_mention else 1,)]

        for index in range(31):
            scene.life.submit(Inbound("甲", f"闲聊{index}"))
        question = f"{next_name}后来怎么样了？"
        visible = await scene.input(Inbound("甲", question))
        assert all(
            source not in visible for source in (original, current, group_source, extra_source)
        )
        assert "【记得的事实】" in visible
        if other_scope == "group":
            current_fact = "老王（当前私聊） · 工作：乙公司"
            if extra_group:
                group_fact = f"老王（群聊，人物 {other_person}） · 工作：丙公司"
                assert f"老王（群聊，人物 {extra_person}） · 工作：丁公司" in visible
            else:
                group_fact = "老王（群聊） · 工作：丙公司"
            assert visible.index(current_fact) < visible.index(group_fact)
        else:
            assert "老王 · 工作：乙公司" in visible
        assert "甲公司" not in visible
        hidden = await scene.input(replace(other_inbound, content=question))
        assert "乙公司" not in hidden and "甲公司" not in hidden
        if other_scope == "group":
            assert "老王 · 工作：丙公司" in hidden and "丁公司" not in hidden


@pytest.mark.parametrize("followup", (False, True), ids=["single-question", "short-followup"])
async def test_confirmed_childhood_fact_reaches_prompt_without_transcript_or_vector(
    database_factory: DatabaseFactory,
    followup: bool,
) -> None:
    config = (await database_factory(as_of=_CONSISTENCY_AT)).config
    question = "你小时候最好的朋友叫什么？"
    async with _guard_runtime(config, [_blank_reply("阿沅")]) as (life, sim, provider):
        life.submit(Inbound("甲", _BLANK_QUESTION))
        await sim.advance(timedelta(seconds=15))
        assert await _actual_deliveries(config) == [("甲", "叫阿沅")]
        [(value, audience, without_embedding, tokens)] = await _guard_rows(
            config,
            """
            SELECT value, visibility_scope, embedding IS NULL, search_tokens
            FROM public.memory_facts WHERE subject = 'self' AND fact_key = 'childhood_best_friend'
            """,
        )
        assert (value, audience, without_embedding) == ("阿沅", "self", True)
        assert not ChineseTokenizer().tokenize(question).intersection(tokens)
        for seq in range(31):
            life.submit(Inbound("甲", f"闲聊{seq}"))
        life.submit(Inbound("甲", question))
        if followup:
            life.submit(Inbound("甲", "快说嘛"))
            assert not ChineseTokenizer().tokenize("快说嘛").intersection(tokens)
        await sim.advance(timedelta(seconds=5))
        assert await _guard_rows(
            config, "SELECT count(*) FROM public.memory_episodes WHERE text LIKE %s", "%阿沅%"
        ) == [(0,)]
        _, recalled = _chat_requests(provider)
        assert "叫阿沅" not in recalled and _BLANK_QUESTION not in recalled
        assert "【记得的事实】" in recalled and "小时候最好的朋友：阿沅" in recalled
        if followup:
            assert "快说嘛" in recalled
            assert await _guard_rows(
                config,
                """
                SELECT m.content FROM public.messages m JOIN public.thoughts t USING (character_id)
                WHERE t.thought_seq = (SELECT max(thought_seq) FROM public.thoughts)
                    AND (t.input_snapshot->'trigger_inbound_message_ids') ? m.message_id::text
                    AND m.content = ANY(%s::text[]) ORDER BY m.ingest_seq
                """,
                [question, "快说嘛"],
            ) == [(question,), ("快说嘛",)]


class _GatedQueryEmbedder(FakeEmbedder):
    gate: ClockEvent
    blocked = False

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        if texts == ["卡住这个查询"]:
            self.blocked = True
            await self.gate.wait()
        return await super().embed_queries(texts)


async def test_pending_embedding_does_not_block_mail_send_or_pause(
    database_factory: DatabaseFactory,
) -> None:
    config = (await database_factory(as_of=_CONSISTENCY_AT)).config
    embedder = _GatedQueryEmbedder()
    async with _guard_runtime(
        config,
        [_chat_reply("先发这条"), _chat_reply("收到新消息")],
        embedder=embedder,
        thinking_seconds=40,
    ) as (life, clock, provider):
        embedder.gate = clock.event()
        life.submit(Inbound("甲", "第一轮"))
        await clock.advance(timedelta(seconds=1))
        assert await _guard_rows(config, "SELECT status FROM public.outbox") == [("planned",)]
        life.submit(Inbound("乙", "卡住这个查询", channel_seq=1))
        await clock.advance(timedelta(seconds=1))
        assert embedder.blocked
        life.submit(Inbound("乙", "刚收到的后续", channel_seq=2))
        await clock.advance(timedelta(seconds=50))
        assert await _guard_rows(
            config, "SELECT count(*) FROM public.messages WHERE content = '刚收到的后续'"
        ) == [(1,)]
        assert await _actual_deliveries(config) == [("甲", "先发这条")]
        assert len(_chat_requests(provider)) == 1

        life.submit(ModeChange("paused"))
        await clock.advance(timedelta(seconds=1))
        assert await _guard_rows(config, "SELECT mode FROM public.character_state") == [("paused",)]
        life.submit(ModeChange("normal"))
        life.submit(Inbound("乙", "恢复后最新一条", channel_seq=3))
        await clock.advance(timedelta(seconds=1))
        embedder.gate.set()
        await clock.advance(timedelta(seconds=55))
        first, second = _chat_requests(provider)
        assert "第一轮" in first and "恢复后最新一条" in second
        assert await _actual_deliveries(config) == [("甲", "先发这条"), ("乙", "收到新消息")]


class _FailingEmbedder(FakeEmbedder):
    def __init__(self, query_error: type[Exception], document_error: type[Exception]) -> None:
        super().__init__()
        self.query_error = query_error
        self.document_error = document_error

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        raise self.query_error("query inference failed")

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raise self.document_error("document inference failed")


@pytest.mark.parametrize("native", [False, True], ids=["python", "onnx"])
async def test_embedding_inference_failures_fall_back_and_requeue_background_job(
    database_factory: DatabaseFactory,
    native: bool,
    native_onnx_error: type[Exception],
) -> None:
    config = (await database_factory(as_of=_CONSISTENCY_AT)).config
    character, _ = await read_character(config)
    async with connect(config) as conn:
        await record_episode_source(
            conn,
            character,
            effect_key="m4-retry-embedding",
            text="等补录的经历",
            occurred_at=_CONSISTENCY_AT,
            audience=SELF_AUDIENCE,
            now=_CONSISTENCY_AT,
        )
    embedder = _FailingEmbedder(
        native_onnx_error if native else RuntimeError,
        native_onnx_error if native else OSError,
    )
    async with _guard_runtime(config, [_chat_reply("还在正常回复")], embedder=embedder) as (
        life,
        clock,
        provider,
    ):
        life.submit(Inbound("小周", "还能回复吗"))
        await clock.advance(timedelta(seconds=15))
        assert await _actual_deliveries(config) == [("小周", "还在正常回复")]
        assert len(_chat_requests(provider)) == 1
        assert await _guard_rows(
            config,
            "SELECT count(*) FROM public.domain_events "
            "WHERE event_type = 'memory.embedding_query_failed'",
        ) == [(1,)]
        assert await _guard_rows(
            config,
            "SELECT status,attempt_count,last_error,due_world_time > %s FROM public.memory_jobs "
            "WHERE kind='embed_backfill' AND payload->>'text'='等补录的经历'",
            clock.now(),
        ) == [("queued", 1, "EmbeddingFailure", True)]


@pytest.mark.parametrize(
    ("at", "allowed", "rejected"),
    [
        (datetime(2026, 12, 12, 16, tzinfo=TZ), "我考过两次六级", "我考过三次六级"),
        (datetime(2026, 12, 12, 17, 25, tzinfo=TZ), "我考过三次六级", "我考过两次六级"),
    ],
)
async def test_exam_fact_is_checked_at_the_actual_send_boundary(
    database_factory: DatabaseFactory,
    at: datetime,
    allowed: str,
    rejected: str,
) -> None:
    start = at.replace(hour=14, minute=30)
    config = (await database_factory(as_of=start)).config
    async with _guard_runtime(
        config,
        [_chat_reply("我想一下"), _chat_reply("我记得的")],
        thinking_seconds=120,
    ) as (life, clock, provider):
        life.submit(Inbound("甲", "考过几次六级？"))
        life.submit(Inbound("乙", "六级考了几次？"))
        await clock.advance(timedelta(seconds=30))
        changed = await _guard_rows(
            config,
            """
            UPDATE public.outbox o SET planned_world_time = %s,
                content = CASE WHEN c.channel_conversation_key = '甲' THEN %s ELSE %s END
            FROM public.conversations c WHERE c.conversation_id = o.conversation_id
                AND o.status = 'planned' RETURNING o.outbox_id
            """,
            at,
            allowed,
            rejected,
        )
        assert len(changed) == 2
        await clock.advance_to(at + timedelta(seconds=1))
        assert await _actual_deliveries(config) == [("甲", allowed)]
        assert all("你考过两次六级" in req for req in _chat_requests(provider))
        assert await _guard_rows(
            config,
            "SELECT payload->'fact_keys' FROM public.domain_events "
            "WHERE event_type = 'life.key_fact_conflict'",
        ) == [(["cet6_attempts"],)]


@pytest.mark.parametrize(
    ("offset", "seq_delta", "newer"),
    [
        (-1, None, False),
        (1, None, True),
        (0, None, False),
        (0, 1, True),
    ],
)
async def test_staged_disclosure_binds_followup_to_delivery_even_with_late_receipt(
    database_factory: DatabaseFactory,
    offset: int,
    seq_delta: int | None,
    newer: bool,
) -> None:
    config = (await database_factory(as_of=_CONSISTENCY_AT)).config
    runtime: Life

    async def after_first_delivery(receipt: Receipt) -> None:
        # The phone accepted the first part; registration waits for the reconciliation receipt.
        when = receipt.delivered_world_time + timedelta(microseconds=offset)
        channel_seq = receipt.trusted_channel_seq
        trusted_seq = (
            channel_seq + seq_delta if channel_seq is not None and seq_delta is not None else None
        )
        runtime.submit(
            Inbound(
                "小周",
                "能不能加你的微信好友",
                channel_seq=2,
                sent_world_time=when,
                trusted_channel_seq=trusted_seq,
            )
        )

    async with _guard_runtime(
        config,
        [_chat_reply(_WECHAT_FIRST), _chat_reply(_WECHAT_SECOND)],
        quiet_seconds=90,
        send_steps=(SendStep(outcome="uncertain", after_delivery=after_first_delivery),),
    ) as (life, clock, provider):
        runtime = life
        life.submit(Inbound("小周", "可以加一下微信吗", channel_seq=1))
        await clock.advance(timedelta(minutes=2))
        assert await _actual_deliveries(config) == [("小周", _WECHAT_FIRST)]
        assert await _guard_rows(config, "SELECT status FROM public.outbox") == [("unverified",)]
        assert await _guard_rows(
            config, "SELECT content FROM public.messages WHERE channel_seq = 2"
        ) == [("能不能加你的微信好友",)]
        assert (
            await _guard_rows(config, "SELECT current_stage FROM public.staged_disclosures") == []
        )
        await clock.advance(timedelta(minutes=2))
        deliveries = [("小周", _WECHAT_FIRST)]
        if newer:
            deliveries.append(("小周", _WECHAT_SECOND))
        assert await _actual_deliveries(config) == deliveries
        assert await _guard_rows(
            config,
            "SELECT current_stage FROM public.staged_disclosures WHERE topic_key = 'wechat'",
        ) == [(2 if newer else 1,)]
        request = _chat_requests(provider)[1]
        assert (_WECHAT_SECOND in request) == newer
        assert "能不能加你的微信好友" in request


async def test_staged_disclosure_cannot_ride_a_second_part_or_unrelated_followup(
    database_factory: DatabaseFactory,
) -> None:
    config = (await database_factory(as_of=_CONSISTENCY_AT)).config
    async with _guard_runtime(
        config,
        [_chat_reply(_WECHAT_FIRST, _WECHAT_SECOND), _chat_reply(_WECHAT_FIRST, "改天聊")],
    ) as (life, clock, provider):
        life.submit(Inbound("小周", "加你的微信可以吗", channel_seq=1))
        await clock.advance(timedelta(seconds=15))
        assert await _actual_deliveries(config) == []
        assert (
            await _guard_rows(config, "SELECT current_stage FROM public.staged_disclosures") == []
        )
        life.submit(Inbound("小周", "可以加一下吗", channel_seq=2))
        # Freeze the second planned part while the first one is being confirmed.
        await clock.advance(timedelta())
        assert await _guard_rows(
            config,
            "UPDATE public.outbox SET typing_seconds = 60, "
            "planned_world_time = planned_world_time + interval '1 minute' "
            "WHERE seq_in_batch = 2 AND status = 'planned' RETURNING status",
        ) == [("planned",)]
        await clock.advance(timedelta(seconds=15))
        assert await _actual_deliveries(config) == [("小周", _WECHAT_FIRST)]
        life.submit(Inbound("小周", "晚安", channel_seq=3))
        await clock.advance(timedelta())
        assert await _guard_rows(
            config,
            "UPDATE public.outbox SET content = %s WHERE seq_in_batch = 2 AND status = 'planned' "
            "RETURNING status",
            _WECHAT_SECOND,
        ) == [("planned",)]
        await clock.advance(timedelta(seconds=90))
        assert await _actual_deliveries(config) == [("小周", _WECHAT_FIRST)]
        assert await _guard_rows(config, "SELECT current_stage FROM public.staged_disclosures") == [
            (1,)
        ]
        assert any("晚安" in request for request in _chat_requests(provider))
        assert await _guard_rows(
            config,
            "SELECT count(*) FROM public.domain_events WHERE event_type = 'life.staged_disclosure_blocked'",
        ) == [(2,)]


@pytest.mark.parametrize(
    "wrong",
    [
        _blank_reply("林宇"),
        _chat_reply("记不清楚了", "好像叫林宇"),
        _chat_reply("我记不清了，好像叫林宇"),
    ],
)
async def test_concurrent_blank_fact_cannot_escape_through_unbound_or_hedged_text(
    database_factory: DatabaseFactory,
    wrong: Response,
) -> None:
    config = (await database_factory(as_of=_CONSISTENCY_AT)).config
    async with _guard_runtime(
        config,
        [_blank_reply("陈晨"), wrong, _chat_reply("太久了真记不清了")],
        thinking_seconds=90,
    ) as (life, clock, provider):
        life.submit(Inbound("甲", _BLANK_QUESTION))
        await clock.advance(timedelta(seconds=1))
        life.submit(Inbound("乙", _BLANK_QUESTION))
        await clock.advance(timedelta(seconds=1))
        assert await _guard_rows(
            config,
            "SELECT payload->>'fact_value', status FROM public.reservations WHERE kind = 'blank_fact'",
        ) == [("陈晨", "reserved")]
        assert await _actual_deliveries(config) == []
        await clock.advance(timedelta(minutes=6))
        assert await _actual_deliveries(config) == [("甲", "叫陈晨"), ("乙", "太久了真记不清了")]
        assert await _guard_rows(
            config,
            "SELECT value,visibility_scope FROM public.memory_facts "
            "WHERE fact_key = 'childhood_best_friend'",
        ) == [("陈晨", "self")]
        requests = _chat_requests(provider)
        assert len(requests) == 3
        assert "陈晨" not in requests[1]
        assert "小时候最好的朋友：陈晨" in requests[-1]


async def test_blank_fact_respects_pre_m4_self_facts(database_factory: DatabaseFactory) -> None:
    config = (await database_factory(as_of=_CONSISTENCY_AT)).config
    legacy = _chat_reply(
        "我小学最好的朋友叫陈晨",
        new_details=[{"message_key": "m1", "text": "我小学最好的朋友叫陈晨"}],
    )
    async with _guard_runtime(config, [legacy, _blank_reply("林宇")]) as (life, clock, provider):
        life.submit(Inbound("甲", "随便聊聊小时候"))
        await clock.advance(timedelta(seconds=15))
        (legacy_fact,) = await _guard_rows(config, "SELECT text FROM public.self_facts")
        assert legacy_fact == ("我小学最好的朋友叫陈晨",)
        life.submit(Inbound("乙", _BLANK_QUESTION))
        await clock.advance(timedelta(seconds=15))
        assert await _actual_deliveries(config) == [("甲", "我小学最好的朋友叫陈晨")]
        assert "陈晨" not in _chat_requests(provider)[1]
        assert await _guard_rows(
            config,
            "SELECT count(*) FROM public.domain_events WHERE event_type = 'life.blank_fact_conflict'",
        ) == [(1,)]
