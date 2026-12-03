"""Chinese search terms with a shared per-character dictionary and scoped overlays."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING
from unicodedata import category, name, normalize
from uuid import NAMESPACE_URL, UUID, uuid5

from rjieba import Jieba

from human.memory.models import (
    AudiencePolicy,
    LearnedTerm,
    ScopedPersonProfile,
    SourceScene,
    TargetScene,
    VisibilityScope,
)
from human.memory.privacy import is_visible_to

if TYPE_CHECKING:
    from human.persona.pack import SlangSpec


_CUSTOM_WORD_FREQUENCY = 10_000
_MAX_CACHED_CONVERSATIONS = 16
_CJK_NAMES = ("CJK ", "HIRAGANA ", "KATAKANA ", "HANGUL ", "BOPOMOFO ", "IDEOGRAPHIC ")


def normalize_term(term: str) -> str:
    """Canonical spelling for term buckets and search tokens."""
    return " ".join(normalize("NFKC", term).casefold().split())


def _non_cjk_word_character(character: str) -> bool:
    return (
        character == "_" or character.isalnum() or category(character).startswith("M")
    ) and not name(character, "").startswith(_CJK_NAMES)


def contains_normalized_term(spelling: str, normalized_text: str) -> bool:
    """Find an exact spelling, allowing CJK adjacency around non-CJK words."""
    if not spelling:
        return False
    start = normalized_text.find(spelling)
    if start < 0:
        return False
    has_word_start = _non_cjk_word_character(spelling[0])
    has_word_end = _non_cjk_word_character(spelling[-1])
    if not (has_word_start or has_word_end):
        return True
    while start >= 0:
        end = start + len(spelling)
        if not (
            has_word_start
            and start > 0
            and _non_cjk_word_character(normalized_text[start - 1])
            or has_word_end
            and end < len(normalized_text)
            and _non_cjk_word_character(normalized_text[end])
        ):
            return True
        start = normalized_text.find(spelling, start + 1)
    return False


def slang_seed_terms(
    slang: SlangSpec, character_slug: str, *, origin_at: datetime | None = None
) -> tuple[LearnedTerm, ...]:
    """Map the three lexical fields in slang.yaml to stable seed rows."""
    audience = AudiencePolicy(VisibilityScope.PUBLIC, SourceScene.PUBLIC)
    seeds: dict[str, LearnedTerm] = {}
    entries = (
        ((word, None, "word") for word in slang.common_words),
        ((word, meaning, "word") for word, meaning in slang.regional_words.items()),
        ((word, meaning, "emoji") for word, meaning in slang.emoji.items()),
    )
    for group in entries:
        for word, meaning, kind in group:
            normalized = normalize_term(word)
            if not normalized:
                continue
            seeds[normalized] = LearnedTerm(
                term_id=uuid5(NAMESPACE_URL, f"human:memory:seed:{character_slug}:{normalized}"),
                term=word,
                normalized_term=normalized,
                audience=audience,
                origin="seed",
                status="adopted",
                term_kind="emoji" if kind == "emoji" else "word",
                meaning=meaning,
                last_seen_world_time=origin_at,
                adopted_at=origin_at,
            )
    return tuple(seeds.values())


def _dictionary(words: frozenset[str]) -> Jieba:
    dictionary = Jieba()
    for word in sorted(words):
        dictionary.add_word(word, _CUSTOM_WORD_FREQUENCY, None)
    return dictionary


def _tokens(dictionary: Jieba, text: str) -> frozenset[str]:
    return frozenset(
        token
        for token in dictionary.cut(text)
        if any(character.isalnum() or category(character) == "So" for character in token)
    )


def _complete_custom_matches(
    segmented: frozenset[str], text: str, custom_words: frozenset[str]
) -> frozenset[str]:
    # Jieba can split registered names at punctuation or emit a custom word inside a larger one.
    return segmented.difference(custom_words) | frozenset(
        word for word in custom_words if contains_normalized_term(word, text)
    )


def _profile_names(profile: ScopedPersonProfile) -> tuple[str, ...]:
    return (profile.display_name, *profile.aliases)


def _normalized_words(words: Iterable[str]) -> frozenset[str]:
    return frozenset(word for value in words if (word := normalize_term(value)))


def _general_words(
    terms: Iterable[LearnedTerm], profiles: Iterable[ScopedPersonProfile]
) -> frozenset[str]:
    return _normalized_words(
        term.term for term in terms if term.status == "adopted" and term.audience.is_general
    ) | _normalized_words(
        name
        for profile in profiles
        if profile.audience.is_general
        for name in _profile_names(profile)
    )


@dataclass(frozen=True)
class _Overlay:
    target_scene: TargetScene
    members: frozenset[UUID] | None
    words: frozenset[str]
    dictionary: Jieba


class ChineseTokenizer:
    """Share one general dictionary across conversations for a character.

    A scoped lookup always uses the current snapshot and scoped dictionary input. Its
    extra words live in a separate dictionary, so updating or evicting one conversation
    cannot contaminate general tokenization or another conversation's cache.
    """

    def __init__(
        self,
        base_terms: Iterable[LearnedTerm] = (),
        base_profiles: Iterable[ScopedPersonProfile] = (),
    ) -> None:
        self._base_words = _general_words(base_terms, base_profiles)
        self._base = _dictionary(self._base_words)
        self._overlays: OrderedDict[UUID, _Overlay] = OrderedDict()

    def replace_base_dictionary(
        self,
        terms: Iterable[LearnedTerm],
        profiles: Iterable[ScopedPersonProfile] = (),
    ) -> None:
        words = _general_words(terms, profiles)
        if words != self._base_words:
            self._base_words = words
            self._base = _dictionary(words)
            self._overlays.clear()

    def tokenize(self, text: str) -> frozenset[str]:
        """General words only. Suitable for lexing old or generally visible material."""
        normalized = normalize_term(text)
        return _complete_custom_matches(
            _tokens(self._base, normalized), normalized, self._base_words
        )

    def forget_conversation(self, conversation_id: UUID) -> None:
        self._overlays.pop(conversation_id, None)

    def tokenize_for_conversation(
        self,
        text: str,
        conversation_id: UUID,
        target_scene: TargetScene,
        current_members: frozenset[UUID] | None,
        *,
        terms: Iterable[LearnedTerm] = (),
        profiles: Iterable[ScopedPersonProfile] = (),
    ) -> frozenset[str]:
        normalized_text = normalize_term(text)
        base_tokens = _tokens(self._base, normalized_text)
        members = frozenset(current_members) if current_members is not None else None

        def scoped(audience: AudiencePolicy) -> bool:
            return audience.visibility_scope == VisibilityScope.AUDIENCE and is_visible_to(
                audience, target_scene, members
            )

        words = _normalized_words(
            term.term for term in terms if term.status == "adopted" and scoped(term.audience)
        ) | _normalized_words(
            name
            for profile in profiles
            if scoped(profile.audience)
            for name in _profile_names(profile)
        )
        if not words.difference(self._base_words):
            self.forget_conversation(conversation_id)
            return _complete_custom_matches(base_tokens, normalized_text, self._base_words)

        overlay = self._overlays.get(conversation_id)
        if (
            overlay is None
            or overlay.target_scene != target_scene
            or overlay.members != members
            or overlay.words != words
        ):
            overlay = _Overlay(target_scene, members, words, _dictionary(self._base_words | words))
            self._overlays[conversation_id] = overlay
        self._overlays.move_to_end(conversation_id)
        if len(self._overlays) > _MAX_CACHED_CONVERSATIONS:
            self._overlays.popitem(last=False)
        return _complete_custom_matches(
            base_tokens | _tokens(overlay.dictionary, normalized_text),
            normalized_text,
            self._base_words | overlay.words,
        )
