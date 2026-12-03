from dataclasses import replace
from datetime import datetime
from uuid import UUID

import pytest

from human.core.clock import TZ
from human.memory.evolution import apply_term_delivery, bind_outbox_term_uses, select_prompt_terms
from human.memory.models import (
    AudiencePolicy,
    LearnedTerm,
    ScopedPersonProfile,
    SourceScene,
    VisibilityScope,
)
from human.memory.privacy import PUBLIC_AUDIENCE, SELF_AUDIENCE
from human.memory.tokenizer import ChineseTokenizer, normalize_term, slang_seed_terms
from human.persona import load_character

pytestmark = pytest.mark.unit

A = UUID(int=1)
B = UUID(int=2)
A_DM = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.PRIVATE, (A,))
A_GROUP = AudiencePolicy(VisibilityScope.AUDIENCE, SourceScene.GROUP, (A,))


def _term(word, key, audience, *, status="adopted"):
    return LearnedTerm(UUID(int=key), word, normalize_term(word), audience, status=status)


def test_slang_seed_rows_map_all_lexical_fields_without_usage():
    pack = load_character("jiang-haiyi")
    seeds = slang_seed_terms(pack.slang, pack.voice.slug)
    by_surface = {term.term: term for term in seeds}
    assert set(by_surface) == set(pack.slang.common_words) | set(pack.slang.regional_words) | set(
        pack.slang.emoji
    )
    assert len(seeds) == len(by_surface)
    assert pack.slang.usage not in by_surface
    assert all(term.origin == "seed" and term.status == "adopted" for term in seeds)
    assert all(term.audience == PUBLIC_AUDIENCE for term in seeds)
    assert by_surface["好家伙"].term_kind == "word"
    assert by_surface["好家伙"].meaning is None
    assert by_surface["嫑"].term_kind == "word"
    assert by_surface["嫑"].meaning == "不要"
    assert by_surface["捂脸"].term_kind == "emoji"
    assert by_surface["捂脸"].meaning == "尴尬"
    assert slang_seed_terms(pack.slang, pack.voice.slug) == seeds
    assert normalize_term(" ＡＢＣ　 哈哈 ") == "abc 哈哈"


def test_private_name_and_term_overlay_leaves_general_and_old_tokens_intact():
    private_term = _term("星影茶仓", 10, A_DM)
    public_term = _term("赤瓷鹤堂", 11, PUBLIC_AUDIENCE)
    faded_term = _term("紫炭雁池", 12, PUBLIC_AUDIENCE, status="faded")
    secret_name = ScopedPersonProfile(A, A_DM, "乌檀桥掌柜", ("箬叶灯塔",))
    self_name = ScopedPersonProfile(B, SELF_AUDIENCE, "白鱼纸船")
    malformed = replace(
        private_term, audience=AudiencePolicy(VisibilityScope.PUBLIC, SourceScene.PRIVATE)
    )
    tokenizer = ChineseTokenizer(
        [private_term, public_term, faded_term, malformed], [secret_name, self_name]
    )
    sentence = "乌檀桥掌柜带箬叶灯塔去星影茶仓找赤瓷鹤堂和白鱼纸船，路过紫炭雁池"
    base = tokenizer.tokenize(sentence)
    assert {"赤瓷鹤堂", "白鱼纸船", "掌柜", "茶"} <= base
    assert {"乌檀桥掌柜", "箬叶灯塔", "星影茶仓", "紫炭雁池"}.isdisjoint(base)
    room = UUID(int=20)
    private = tokenizer.tokenize_for_conversation(
        sentence, room, "private", frozenset({A}), terms=[private_term], profiles=[secret_name]
    )
    assert {"乌檀桥掌柜", "箬叶灯塔", "星影茶仓"} <= private
    assert base < private
    assert tokenizer.tokenize(sentence) == base
    for members, scene in (
        (frozenset({B}), "private"),
        (frozenset({A}), "group"),
        (None, "private"),
    ):
        assert (
            tokenizer.tokenize_for_conversation(
                sentence, room, scene, members, terms=[private_term], profiles=[secret_name]
            )
            == base
        )
    assert (
        tokenizer.tokenize_for_conversation(sentence, UUID(int=21), "private", frozenset({B}))
        == base
    )


@pytest.mark.parametrize("name", ["小林·陈", "小林-陈", "小林 陈"])
def test_scoped_custom_name_with_separator_keeps_its_exact_spelling(name):
    profile = ScopedPersonProfile(A, A_DM, name)
    tokenizer = ChineseTokenizer()
    room = UUID(int=20)
    sentence = f"昨天{name}来了"
    base = tokenizer.tokenize(sentence)
    private = tokenizer.tokenize_for_conversation(
        sentence, room, "private", frozenset({A}), profiles=[profile]
    )
    assert name not in base
    assert base | {name} <= private
    assert (
        tokenizer.tokenize_for_conversation(
            sentence, room, "private", frozenset({B}), profiles=[profile]
        )
        == base
    )
    assert name not in tokenizer.tokenize_for_conversation(
        "昨天小林陈来了", room, "private", frozenset({A}), profiles=[profile]
    )


def test_group_overlay_is_invalidated_by_membership_and_adoption_changes():
    word = "星影茶仓"
    term = _term(word, 10, A_GROUP)
    tokenizer = ChineseTokenizer()
    room = UUID(int=20)
    base = tokenizer.tokenize(word)
    assert word not in base
    assert tokenizer.tokenize_for_conversation(
        word, room, "group", frozenset({A}), terms=[term]
    ) == base | {word}
    assert (
        tokenizer.tokenize_for_conversation(word, room, "group", frozenset({A, B}), terms=[term])
        == base
    )
    assert (
        tokenizer.tokenize_for_conversation(word, room, "group", frozenset(), terms=[term]) == base
    )
    assert word in tokenizer.tokenize_for_conversation(
        word, room, "group", frozenset({A}), terms=[term]
    )
    assert (
        tokenizer.tokenize_for_conversation(
            word, room, "group", frozenset({A}), terms=[replace(term, status="faded")]
        )
        == base
    )
    tokenizer.replace_base_dictionary([replace(term, audience=PUBLIC_AUDIENCE)])
    assert word in tokenizer.tokenize(word)
    tokenizer.replace_base_dictionary([])
    assert tokenizer.tokenize(word) == base


def test_unicode_word_boundaries_agree_for_scoped_queries_and_delivery_receipts():
    term = _term("café", 10, A_DM)
    tokenizer = ChineseTokenizer()
    room = UUID(int=20)
    now = datetime(2026, 12, 3, 10, tzinfo=TZ)
    query = "昨天cafe\u0301很好喝"
    different_word = "昨天caféine很好喝"

    scoped = tokenizer.tokenize_for_conversation(
        query, room, "private", frozenset({A}), terms=[term]
    )
    assert tokenizer.tokenize(query) | {"café"} <= scoped
    assert "café" not in tokenizer.tokenize_for_conversation(
        different_word, room, "private", frozenset({A}), terms=[term]
    )
    assert tokenizer.tokenize_for_conversation(
        query, room, "private", frozenset({B}), terms=[term]
    ) == tokenizer.tokenize(query)
    assert bind_outbox_term_uses(UUID(int=30), different_word, [term]) == ()
    assert select_prompt_terms([term], "private", frozenset({A}), now=now) == (term,)
    (use,) = bind_outbox_term_uses(UUID(int=31), query, [term])
    used, _ = apply_term_delivery(term, use, now)
    assert select_prompt_terms([used], "private", frozenset({A}), now=now) == ()
