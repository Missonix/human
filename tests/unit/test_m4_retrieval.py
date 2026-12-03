from collections import deque
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import pytest

from human.core.clock import TZ
from human.llm.embedder import RecordedEmbedder
from human.memory.models import AudiencePolicy, Episode, LearnedTerm, SourceScene, VisibilityScope
from human.memory.privacy import SELF_AUDIENCE
from human.memory.retrieval import (
    RetrievalQuery,
    Utf8ByteBudgetCounter,
    assemble_memory_context,
    format_fuzzy_time,
    parse_time_hints,
    retrieve_episodes,
)
from human.memory.tokenizer import ChineseTokenizer
from human.mind.chat import ChatLine
from human.runtime.life import Life, ThoughtLookup

pytestmark = pytest.mark.unit

NOW = datetime(2026, 12, 2, 11, tzinfo=TZ)
A, B = UUID(int=1), UUID(int=2)
PRIVATE = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (A,))
FIXTURE = Path(__file__).parents[1] / "fixtures" / "embeddings" / "m4_bge_m3_vectors.json"

ROOMMATE = "我室友在考研，最近每天都在图书馆刷真题，宿舍里大家都轻手轻脚的"
COFFEE = "上周聊到我表哥在宁波开了家精品手冲咖啡店，刚开业回头客还挺多"
MALATANG = "昨天晚上去食堂二楼吃了麻辣烫，顺便喂了楼下那只大橘猫"
INTERVIEW = "周四下午小周要去面一家杭州设计公司的终面，我答应周四晚上问他面试结果"
FRIEND = "我小学最好的朋友叫陈晨，以前放学总一起去小卖部买辣条"
CHECKUP = "A 私聊拜托我周四陪他去浙一医院复诊拿体检报告"
JOB = "小林说他上周一换工作了，从原来的外包公司跳槽去了一家滨江互联网公司做前端"
PREVIOUS_JOB = "以前在原来的外包公司加班太狠，小林一直想跳槽"
RECORDED_DOCUMENTS = (
    ROOMMATE,
    COFFEE,
    JOB,
    MALATANG,
    INTERVIEW,
    "周五下午小周要去医院复诊看牙齿，顺口提了一句",
    "寒假打算一月十八号坐地铁回拱墅家里过年，再去外婆家撸年糕",
    CHECKUP,
    "昨天刷手机看到一个搞笑猫猫视频，笑死我了",
    "今天下午没课，在宿舍躺着刷小红书顺便赶完了毕设开题报告",
    "我和琪琪约好周末去操场散步喝奶茶",
    PREVIOUS_JOB,
    "A 私聊里常说我勒个骚刚，听多了感觉挺上头",
    "今天杭州气温八度还下雨，湿冷湿冷的贴了暖宝宝",
    FRIEND,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("texts", "expected_queries"),
    [
        (
            ("第一条", "第二条", "第三条", "第四条", "第五条", "第二条"),
            ["第三条", "第四条", "第五条", "第二条"],
        ),
        (("猫咪诊费多少", " ", "猫咪诊费多少"), ["猫咪诊费多少"]),
    ],
    ids=["recent-four", "one-distinct-text"],
)
async def test_life_uses_one_batch_for_the_recent_distinct_visible_trigger_texts(
    texts, expected_queries
):
    history = (
        ChatLine(NOW, "上一轮消息", 1),
        ChatLine(NOW, "角色的回复"),
        *(ChatLine(NOW, text, seq) for seq, text in enumerate(texts, start=2)),
    )
    message_ids = tuple(UUID(int=index + 10) for index in range(len(history)))
    turn = SimpleNamespace(
        history=history,
        message_ids=message_ids,
        trigger_inbound_message_ids=(*message_ids[1:], UUID(int=99)),
    )
    query_text = Life._query_text(turn)
    assert query_text == "\n".join(texts)
    query_texts = Life._query_texts(turn, query_text)
    embedder = SimpleNamespace(
        embed_queries=AsyncMock(return_value=[[1.0]] * len(expected_queries))
    )
    runtime = SimpleNamespace(embedder=embedder, _lookups=deque(), wake=Mock())
    await Life._lookup(runtime, ThoughtLookup(turn, query_text, query_texts))
    embedder.embed_queries.assert_awaited_once_with(expected_queries)

    turn.trigger_inbound_message_ids = ()
    assert Life._query_text(turn) == texts[-1]
    assert Life._query_texts(turn, texts[-1]) == (texts[-1],)


@pytest.mark.asyncio
async def test_real_recorded_chinese_fusion_ranks_the_visible_long_term_episode():
    tokenizer = ChineseTokenizer()
    embedder = RecordedEmbedder(FIXTURE)
    texts = RECORDED_DOCUMENTS
    document_vectors = await embedder.embed_documents(texts)
    episodes = [
        Episode(
            UUID(int=index + 10),
            text,
            NOW - timedelta(days=31),
            PRIVATE if text == CHECKUP else SELF_AUDIENCE,
            search_tokens=tokenizer.tokenize(text),
            embedding=tuple(vector),
        )
        for index, (text, vector) in enumerate(zip(texts, document_vectors, strict=True))
    ]
    # More than a full vector route of private near neighbors cannot crowd out a visible hit.
    neighbors = [
        replace(episodes[0], episode_id=UUID(int=index), audience=PRIVATE)
        for index in range(100, 152)
    ]
    queries = {
        "你室友考研怎么样了": (ROOMMATE,),
        "你表哥宁波那家咖啡店开得还好吗": (COFFEE,),
        "小林最近换工作了吗": (JOB, PREVIOUS_JOB),
        "昨天晚饭吃的什么": (MALATANG,),
        "周四面试结果问了吗": (INTERVIEW,),
        "你小学最好的朋友叫什么": (FRIEND,),
    }
    for query, vector in zip(queries, await embedder.embed_queries(tuple(queries)), strict=True):
        results = retrieve_episodes(
            episodes + neighbors,
            RetrievalQuery(query, embedding=tuple(vector)),
            now=NOW,
            target_scene="private",
            current_members=frozenset({B}),
            tokenizer=tokenizer,
        )
        assert results[0].episode.text in queries[query]
        assert results[0].similarity > 0.6
        assert all(item.episode.audience == SELF_AUDIENCE for item in results)

    unrelated = "完全无关的量子力学超导材料公式"
    (vector,) = await embedder.embed_queries((unrelated,))
    # In A's private conversation all fifteen benchmark documents are visible.
    assert len(episodes) == 15
    assert (
        retrieve_episodes(
            episodes,
            RetrievalQuery(unrelated, embedding=tuple(vector)),
            now=NOW,
            target_scene="private",
            current_members=frozenset({A}),
            tokenizer=tokenizer,
        )
        == ()
    )


def test_keyword_person_and_time_routes_can_each_recall_and_zero_correlation_stays_empty():
    tokenizer = ChineseTokenizer()
    yesterday = NOW - timedelta(days=1)
    episodes = (
        Episode(
            UUID(int=11),
            "学校边有家咖啡馆",
            NOW,
            SELF_AUDIENCE,
            search_tokens=tokenizer.tokenize("学校边有家咖啡馆"),
        ),
        Episode(UUID(int=12), "见到班上同学", NOW, SELF_AUDIENCE, person_ids=frozenset({A})),
        Episode(UUID(int=13), "突然停电了", yesterday.replace(hour=21), SELF_AUDIENCE),
        Episode(UUID(int=14), "一个很重要的经历", NOW, SELF_AUDIENCE, importance=1.0),
    )

    weak_vector = (0.35, 1.0)

    def retrieve(query: RetrievalQuery):
        return retrieve_episodes(
            (replace(episode, embedding=(1.0, 0.0)) for episode in episodes),
            replace(query, embedding=weak_vector),
            now=NOW,
            target_scene="group",
            current_members=frozenset({A, B}),
            tokenizer=tokenizer,
        )

    (keyword,) = retrieve(RetrievalQuery("咖啡馆"))
    (person,) = retrieve(RetrievalQuery("", person_ids=frozenset({A})))
    (timed,) = retrieve(RetrievalQuery("昨晚"))
    assert keyword.episode.episode_id == episodes[0].episode_id and keyword.matched_keywords == 1
    assert person.episode.episode_id == episodes[1].episode_id and person.matched_people == 1
    assert timed.episode.episode_id == episodes[2].episode_id and timed.matches_time
    assert (keyword.relevance, person.relevance, timed.relevance) == (0.20, 0.10, 0.10)
    assert retrieve(RetrievalQuery("量子力学")) == ()


def test_semantic_floor_excludes_weak_vector_and_rescales_admitted_score():
    weak = Episode(UUID(int=41), "主题不同", NOW, SELF_AUDIENCE, embedding=(1.0, 3.0))
    strong = Episode(UUID(int=42), "主题相关", NOW, SELF_AUDIENCE, embedding=(4.0, 3.0))
    (hit,) = retrieve_episodes(
        (weak, strong),
        RetrievalQuery("", embedding=(1.0, 0.0)),
        now=NOW,
        target_scene="private",
        current_members=frozenset({A}),
        min_relevance=0.0,
    )
    assert hit.episode is strong
    assert hit.similarity == pytest.approx(0.8)
    assert hit.relevance == pytest.approx(0.60 * (0.8 - 0.45) / (1.0 - 0.45))


def test_fuzzy_time_uses_shanghai_days_and_periods():
    assert format_fuzzy_time(NOW - timedelta(minutes=5), NOW) == "刚刚"
    assert format_fuzzy_time(NOW - timedelta(hours=2), NOW) == "今天上午"
    assert format_fuzzy_time((NOW - timedelta(days=1)).replace(hour=21), NOW) == "昨天晚上"
    assert format_fuzzy_time(datetime(2026, 11, 26, 23, tzinfo=TZ), NOW) == "上周四晚上"
    assert format_fuzzy_time(NOW - timedelta(days=16), NOW) == "两周前"
    (hint,) = parse_time_hints("上周四晚上发生的事", NOW)
    assert hint.matches(datetime(2026, 11, 26, 23, tzinfo=TZ))
    assert not hint.matches(datetime(2026, 11, 26, 9, tzinfo=TZ))
    (yesterday_hint,) = parse_time_hints("昨天晚饭", NOW)
    assert yesterday_hint.matches(datetime(2026, 12, 1, 18, tzinfo=TZ))
    assert not yesterday_hint.matches(datetime(2026, 12, 1, 10, tzinfo=TZ))
    assert not yesterday_hint.matches(datetime(2026, 12, 2, 0, tzinfo=TZ))
    mixed_width, longer, written = parse_time_hints("1２天前、120天前和二十一天前", NOW)
    assert mixed_width.matches(NOW - timedelta(days=12))
    assert longer.matches(NOW - timedelta(days=120))
    assert written.matches(NOW - timedelta(days=21))


def test_full_memory_context_budget_counts_titles_newlines_rare_characters_and_emoji():
    signal = frozenset({"命中"})
    general = [
        Episode(
            UUID(int=20 + index),
            ("𠮷😼" * 92 + f"a3jN2Kx9z0-{index}") * repeats,
            NOW - timedelta(days=index),
            SELF_AUDIENCE,
            search_tokens=signal,
        )
        for index, repeats in enumerate((5, 1, 1, 1, 1))
    ]
    selected = retrieve_episodes(
        general,
        RetrievalQuery("", search_tokens=signal),
        now=NOW,
        target_scene="private",
        current_members=frozenset({A}),
    )
    private_term = LearnedTerm(UUID(int=30), "好耶", "好耶", PRIVATE, status="adopted")
    context = assemble_memory_context(
        selected,
        now=NOW,
        target_scene="private",
        current_members=frozenset({A}),
        terms=(private_term,),
    )
    size = Utf8ByteBudgetCounter().count(context.text)
    assert 2300 <= size <= 2400
    assert context.audience == PRIVATE
    assert context.term_ids == (private_term.term_id,)
    assert context.episode_ids == tuple(row.episode_id for row in general[1:4])
    assert "【近期顺口词】\n- 好耶\n\n【想起的经历】\n- " in context.text
    assert "𠮷😼" in context.text
    assert "2026-" not in context.text
    assert "a3jN2Kx9z0-4" not in context.text

    filtered = assemble_memory_context(
        selected,
        now=NOW,
        target_scene="group",
        current_members=frozenset({A}),
        terms=(private_term,),
    )
    assert "好耶" not in filtered.text and filtered.audience == SELF_AUDIENCE


def test_pluggable_counter_sees_complete_render_and_budget_is_inclusive():
    class LineCounter:
        def count(self, text: str) -> int:
            return len(text.splitlines())

    term = LearnedTerm(UUID(int=30), "好耶", "好耶", PRIVATE, status="adopted")
    kwargs = {
        "now": NOW,
        "target_scene": "private",
        "current_members": frozenset({A}),
        "terms": (term,),
        "counter": LineCounter(),
    }
    assert assemble_memory_context([], budget=1, **kwargs).text == ""
    assert assemble_memory_context([], budget=2, **kwargs).text == "【近期顺口词】\n- 好耶"
