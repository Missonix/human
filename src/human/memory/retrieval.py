"""Privacy-filtered hybrid retrieval and whole-context budget assembly."""

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from functools import cache
from math import exp2, fsum, hypot, isfinite
from typing import Protocol
from unicodedata import normalize
from uuid import UUID

from human.core.clock import TZ
from human.memory.forgetting import strength_at
from human.memory.models import (
    AudiencePolicy,
    Episode,
    ImpressionSummary,
    LearnedTerm,
    SelfNarrative,
    TargetScene,
)
from human.memory.privacy import intersect_audiences, is_visible_to
from human.memory.tokenizer import ChineseTokenizer

MEMORY_CONTEXT_MAX_UTF8_BYTES = 2400
DEFAULT_MIN_RELEVANCE = 0.05
DEFAULT_MIN_SEMANTIC_SIMILARITY = 0.45
_WEEKDAYS = "一二三四五六日"
_PERIODS = {
    "凌晨": (0, 5),
    "早上": (5, 9),
    "上午": (9, 12),
    "中午": (12, 14),
    "下午": (14, 18),
    "傍晚": (18, 20),
    "晚上": (20, 24),
}
_TIME_CUE = re.compile(
    r"(?P<week>上上|上|这|本)?(?:周|星期|礼拜)(?P<weekday>[一二三四五六日天])"
    r"|(?P<day>大前天|前天|昨天|今天|昨日|今早|昨晚|昨早|今晚)"
    r"|(?P<ago>(?<![0-9零一二两三四五六七八九十百千])"
    r"(?:[一二三四五六七八九]?十[一二三四五六七八九]?|[一二两三四五六七八九]|[1-9][0-9]{0,2}))"
    r"(?P<unit>天|周)前"
    r"|(?P<range>刚刚|上上周|上周|这周|本周|最近|这几天|前几天)"
)
_PERIOD_CUE = re.compile(r"\s*(凌晨|早上|上午|中午|下午|傍晚|晚上|夜里|早晨|晚饭|午饭|早饭)")
_SEARCH_PERIODS = {
    **_PERIODS,
    "晚上": (19, 24),
    "夜里": (20, 24),
    "早晨": (5, 10),
    "早饭": (5, 10),
    "午饭": (11, 14),
    "晚饭": (17, 22),
}
_DAY_OFFSETS = {
    "大前天": 3,
    "前天": 2,
    "昨天": 1,
    "昨日": 1,
    "昨晚": 1,
    "昨早": 1,
    "今天": 0,
    "今早": 0,
    "今晚": 0,
}
_CHINESE_NUMBERS = dict(
    zip("一二三四五六七八九十两", (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 2), strict=True)
)


@dataclass(frozen=True, slots=True)
class TimeHint:
    start: datetime
    end: datetime

    def matches(self, occurred_at: datetime) -> bool:
        return self.start <= occurred_at < self.end


def _midnight(day: date) -> datetime:
    return datetime.combine(day, time.min, TZ)


def _day_hint(day: date, period: str | None = None) -> TimeHint:
    start_hour, end_hour = _SEARCH_PERIODS.get(period or "", (0, 24))
    midnight = _midnight(day)
    return TimeHint(midnight + timedelta(hours=start_hour), midnight + timedelta(hours=end_hour))


def _parse_number(text: str) -> int:
    if text.isascii():
        return int(text)
    tens, separator, ones = text.partition("十")
    if separator:
        return 10 * _CHINESE_NUMBERS.get(tens, 1) + _CHINESE_NUMBERS.get(ones, 0)
    return _CHINESE_NUMBERS[text]


def parse_time_hints(text: str, now: datetime) -> tuple[TimeHint, ...]:
    """Resolve recent Chinese calendar expressions in the character's timezone."""
    text = normalize("NFKC", text)
    local = now.astimezone(TZ)
    today = local.date()
    monday = today - timedelta(days=today.weekday())
    hints: list[TimeHint] = []
    for match in _TIME_CUE.finditer(text):
        period_match = _PERIOD_CUE.match(text, match.end())
        period = period_match[1] if period_match else None
        if weekday := match["weekday"]:
            offset = {"上": 7, "上上": 14}.get(match["week"], 0)
            day = monday + timedelta(days=_WEEKDAYS.index(weekday.replace("天", "日")) - offset)
            if match["week"] is None and day > today:
                day -= timedelta(days=7)
            hints.append(_day_hint(day, period))
        elif relative_day := match["day"]:
            period = {"今早": "早上", "昨早": "早上", "昨晚": "晚上", "今晚": "晚上"}.get(
                relative_day, period
            )
            hints.append(_day_hint(today - timedelta(days=_DAY_OFFSETS[relative_day]), period))
        elif number := match["ago"]:
            count = _parse_number(number)
            if match["unit"] == "天":
                hints.append(_day_hint(today - timedelta(days=count), period))
            else:
                start = _midnight(monday - timedelta(weeks=count))
                hints.append(TimeHint(start, start + timedelta(weeks=1)))
        else:
            phrase = match["range"]
            if phrase == "刚刚":
                hints.append(
                    TimeHint(local - timedelta(minutes=10), local + timedelta(microseconds=1))
                )
            elif phrase in ("上上周", "上周", "这周", "本周"):
                offset = {"上上周": 2, "上周": 1}.get(phrase, 0)
                start = _midnight(monday - timedelta(weeks=offset))
                hints.append(TimeHint(start, start + timedelta(weeks=1)))
            else:
                days = {"最近": 7, "这几天": 3, "前几天": 5}[phrase]
                end = today if phrase == "前几天" else today + timedelta(days=1)
                hints.append(TimeHint(_midnight(today - timedelta(days=days)), _midnight(end)))
    return tuple(hints)


def format_fuzzy_time(occurred_at: datetime, now: datetime) -> str:
    elapsed = now.astimezone(UTC) - occurred_at.astimezone(UTC)
    if timedelta(0) <= elapsed <= timedelta(minutes=10):
        return "刚刚"
    local = occurred_at.astimezone(TZ)
    local_now = now.astimezone(TZ)
    day, today = local.date(), local_now.date()
    period = next(label for label, (start, end) in _PERIODS.items() if start <= local.hour < end)
    day_diff = (today - day).days
    if day_diff in (0, 1, 2):
        return ("今天", "昨天", "前天")[day_diff] + period
    monday = today - timedelta(days=today.weekday())
    week_diff = (monday - day).days
    if day_diff < 0:
        return "之后"
    if week_diff <= 7:
        return ("本周" if week_diff <= 0 else "上周") + _WEEKDAYS[day.weekday()] + period
    if day_diff < 14:
        return "一周多前"
    if day_diff < 21:
        return "两周前"
    if day_diff < 30:
        return "三周前"
    if day_diff < 365:
        return f"约{day_diff // 30}个月前"
    return f"约{day_diff // 365}年前"


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("嵌入向量维度不一致。")
    left_norm, right_norm = hypot(*left), hypot(*right)
    if not isfinite(left_norm) or not isfinite(right_norm):
        raise ValueError("嵌入向量必须由有限数值组成。")
    if not left_norm or not right_norm:
        return 0.0
    similarity = fsum((x / left_norm) * (y / right_norm) for x, y in zip(left, right, strict=True))
    return max(-1.0, min(1.0, similarity))


@dataclass(frozen=True, slots=True)
class RetrievalQuery:
    text: str
    embedding: tuple[float, ...] | None = None
    person_ids: frozenset[UUID] = frozenset()
    search_tokens: frozenset[str] | None = None
    time_hints: tuple[TimeHint, ...] | None = None


@dataclass(frozen=True, slots=True)
class ScoredEpisode:
    episode: Episode
    similarity: float
    matched_keywords: int
    matched_people: int
    matches_time: bool
    relevance: float
    score: float


@cache
def _base_tokenizer() -> ChineseTokenizer:
    return ChineseTokenizer()


def _score_episode(
    episode: Episode,
    query: RetrievalQuery,
    search_tokens: frozenset[str],
    time_hints: tuple[TimeHint, ...],
    now: datetime,
    min_semantic_similarity: float,
) -> ScoredEpisode:
    similarity = (
        max(0.0, cosine_similarity(query.embedding, episode.embedding))
        if query.embedding is not None and episode.embedding is not None
        else 0.0
    )
    semantic_relevance = max(
        0.0, (similarity - min_semantic_similarity) / (1.0 - min_semantic_similarity)
    )
    keywords = len(episode.search_tokens & search_tokens)
    people = len(episode.person_ids & query.person_ids)
    matches_time = any(hint.matches(episode.occurred_at) for hint in time_hints)
    relevance = (
        0.60 * semantic_relevance
        + 0.20 * keywords / max(1, len(search_tokens))
        + 0.10 * people / max(1, len(query.person_ids))
        + 0.10 * matches_time
    )
    age_days = (now.astimezone(UTC) - episode.occurred_at.astimezone(UTC)) / timedelta(days=1)
    recency = exp2(-age_days / 14)
    score = (
        0.50 * relevance
        + 0.15 * recency
        + 0.15 * episode.importance
        + 0.20 * strength_at(episode, now)
    )
    return ScoredEpisode(episode, similarity, keywords, people, matches_time, relevance, score)


def _top_ids(
    episodes: Sequence[ScoredEpisode],
    route: Callable[[ScoredEpisode], float],
    limit: int,
    *,
    minimum: float = 0.0,
) -> set[UUID]:
    ranked = sorted(
        (item for item in episodes if route(item) > minimum),
        key=lambda item: (
            -route(item),
            -item.episode.occurred_at.timestamp(),
            item.episode.episode_id,
        ),
    )
    return {item.episode.episode_id for item in ranked[:limit]}


def retrieve_episodes(
    episodes: Iterable[Episode],
    query: RetrievalQuery,
    *,
    now: datetime,
    target_scene: TargetScene,
    current_members: frozenset[UUID] | None,
    tokenizer: ChineseTokenizer | None = None,
    min_relevance: float = DEFAULT_MIN_RELEVANCE,
    min_semantic_similarity: float = DEFAULT_MIN_SEMANTIC_SIMILARITY,
    limit: int = 20,
) -> tuple[ScoredEpisode, ...]:
    """Rank the union of the four visible candidate lists."""
    if limit < 0 or not 0 <= min_relevance <= 1 or not 0 <= min_semantic_similarity < 1:
        raise ValueError("检索上限和相关度阈值无效。")
    tokens = query.search_tokens
    if tokens is None:
        tokens = (tokenizer or _base_tokenizer()).tokenize(query.text)
    hints = query.time_hints if query.time_hints is not None else parse_time_hints(query.text, now)
    scored = [
        _score_episode(episode, query, tokens, hints, now, min_semantic_similarity)
        for episode in episodes
        if episode.occurred_at <= now
        and is_visible_to(episode.audience, target_scene, current_members)
    ]
    candidate_ids = (
        _top_ids(scored, lambda item: item.similarity, 30, minimum=min_semantic_similarity)
        | _top_ids(scored, lambda item: item.matched_keywords, 30)
        | _top_ids(scored, lambda item: item.matched_people, 20)
        | _top_ids(scored, lambda item: item.matches_time, 20)
    )
    ranked = sorted(
        (
            item
            for item in scored
            if item.episode.episode_id in candidate_ids and item.relevance >= min_relevance
        ),
        key=lambda item: (
            -item.score,
            -item.episode.occurred_at.timestamp(),
            item.episode.episode_id,
        ),
    )
    return tuple(ranked[:limit])


class TokenCounter(Protocol):
    def count(self, text: str, /) -> int: ...


class Utf8ByteBudgetCounter:
    def count(self, text: str, /) -> int:
        return len(text.encode("utf-8"))


@dataclass(frozen=True, slots=True)
class MemoryContext:
    text: str
    audience: AudiencePolicy | None
    episode_ids: tuple[UUID, ...]
    term_ids: tuple[UUID, ...]
    restricted_sources: tuple[tuple[str, AudiencePolicy], ...] = ()


def _line(text: str) -> str:
    return " ".join(text.split())


def assemble_memory_context(
    episodes: Iterable[ScoredEpisode],
    *,
    now: datetime,
    target_scene: TargetScene,
    current_members: frozenset[UUID] | None,
    terms: Iterable[LearnedTerm] = (),
    notes: Iterable[SelfNarrative] = (),
    impressions: Iterable[ImpressionSummary] = (),
    facts: Iterable[tuple[str, AudiencePolicy]] = (),
    counter: TokenCounter | None = None,
    budget: int = MEMORY_CONTEXT_MAX_UTF8_BYTES,
) -> MemoryContext:
    """Pack complete rows in priority order using the fully rendered context for every check."""
    if budget < 0:
        raise ValueError("记忆上下文预算不能为负。")
    counter = counter or Utf8ByteBudgetCounter()
    blocks: list[str] = []
    audience: AudiencePolicy | None = None
    episode_ids: list[UUID] = []
    term_ids: list[UUID] = []
    restricted_sources: list[tuple[str, AudiencePolicy]] = []

    def add(title: str, line: str, policy: AudiencePolicy) -> bool:
        nonlocal audience
        if not is_visible_to(policy, target_scene, current_members) or not line:
            return False
        combined = policy if audience is None else intersect_audiences((audience, policy))
        if combined is None:
            return False
        heading = f"【{title}】"
        extends_block = bool(blocks) and blocks[-1].startswith(heading + "\n")
        block = f"{blocks[-1] if extends_block else heading}\n- {line}"
        candidate = [*(blocks[:-1] if extends_block else blocks), block]
        if counter.count("\n\n".join(candidate)) > budget:
            return False
        blocks[:] = candidate
        audience = combined
        if not policy.is_general:
            restricted_sources.append((line, policy))
        return True

    # The term selector has already applied cooldown and selected one bucket per term.
    for term in terms:
        if term.origin != "learned" or term.status != "adopted":
            continue
        label = f"{term.term}（{term.meaning}）" if term.meaning else term.term
        if add("近期顺口词", _line(label), term.audience):
            term_ids.append(term.term_id)
    for text, policy in facts:
        add("记得的事实", _line(text), policy)
    for item in episodes:
        episode = item.episode
        if add(
            "想起的经历",
            f"{format_fuzzy_time(episode.occurred_at, now)} · {_line(episode.text)}",
            episode.audience,
        ):
            episode_ids.append(episode.episode_id)
    for note in notes:
        add("自我叙事", _line(note.text), note.audience)
    for impression in impressions:
        add("人物印象", _line(impression.text), impression.audience)
    return MemoryContext(
        "\n\n".join(blocks),
        audience,
        tuple(episode_ids),
        tuple(term_ids),
        tuple(restricted_sources),
    )
