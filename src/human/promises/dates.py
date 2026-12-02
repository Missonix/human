"""Resolve literal date phrases using the date rules captured with a promise."""

from datetime import date, datetime, time, timedelta
from re import fullmatch
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from human.core.clock import TZ

type MinuteOfDay = Annotated[int, Field(ge=0, lt=1440, strict=True)]


class PromiseDateRules(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    today_offset_minutes: Annotated[int, Field(ge=0, strict=True)] = 60
    morning_minute_of_day: MinuteOfDay = 540
    late_morning_minute_of_day: MinuteOfDay = 600
    noon_minute_of_day: MinuteOfDay = 720
    afternoon_minute_of_day: MinuteOfDay = 900
    evening_minute_of_day: MinuteOfDay = 1200
    default_minute_of_day: MinuteOfDay = 1200


_FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")
_CHINESE_DIGITS = "一二三四五六七八九"
_WEEKDAYS = {
    **{day: index for index, day in enumerate("一二三四五六日")},
    **{str(index + 1): index for index in range(7)},
    "天": 6,
}
_WEEK_PHRASE = r"(周|星期|礼拜|这周|下周)([一二三四五六日天1-7])"
_MONTH_PHRASE = r"([0-9]{1,2}|[一二三四五六七八九]|[二三]?十[一二三四五六七八九]?)[号日]"
DAY_PERIODS = ("早上", "上午", "中午", "下午", "晚上")
DATE_PHRASE = (
    rf"(?:今晚|(?:今天|明天|后天|{_WEEK_PHRASE}|{_MONTH_PHRASE})(?:{'|'.join(DAY_PERIODS)})?)"
)
_CALENDAR_DAY_RULES = PromiseDateRules(today_offset_minutes=1, default_minute_of_day=1)


def _at(day: date, minute_of_day: int) -> datetime:
    hour, minute = divmod(minute_of_day, 60)
    return datetime.combine(day, time(hour, minute), TZ)


def _day_number(text: str) -> int:
    if text.isascii() and text.isdigit():
        return int(text)
    if text in _CHINESE_DIGITS:
        return _CHINESE_DIGITS.index(text) + 1
    tens, _, ones = text.partition("十")
    return (10 if not tens else (_CHINESE_DIGITS.index(tens) + 1) * 10) + (
        _CHINESE_DIGITS.index(ones) + 1 if ones else 0
    )


def _next_month_day(local: datetime, day: int, minute: int) -> datetime | None:
    if not 1 <= day <= 31:
        return None
    for offset in range(12):
        year_delta, month_index = divmod(local.month - 1 + offset, 12)
        try:
            candidate = _at(date(local.year + year_delta, month_index + 1, day), minute)
        except ValueError:
            continue
        if candidate > local:
            return candidate
    return None


def resolve(when_text: str, basis: datetime, rules: PromiseDateRules) -> datetime | None:
    """Return a future Beijing timestamp for the supported literal phrases."""
    if basis.utcoffset() is None:
        return None
    try:
        local = basis.astimezone(TZ)
        return _resolve("".join(when_text.split()).translate(_FULLWIDTH_DIGITS), local, rules)
    except OverflowError:
        return None


def resolve_calendar_day(when_text: str, basis: datetime) -> date | None:
    """Resolve the Beijing date named by a phrase without applying its time deadline."""
    if basis.utcoffset() is None:
        return None
    try:
        midnight = _at(basis.astimezone(TZ).date(), 0)
        phrase = "".join(when_text.split()).translate(_FULLWIDTH_DIGITS)
        if phrase.endswith(DAY_PERIODS):
            phrase = phrase[:-2]
        resolved = _resolve(phrase, midnight, _CALENDAR_DAY_RULES)
        return resolved.date() if resolved is not None else None
    except OverflowError:
        return None


def _resolve(phrase: str, local: datetime, rules: PromiseDateRules) -> datetime | None:
    today = local.date()
    if phrase in ("今天", "今晚"):
        candidate = local + timedelta(minutes=rules.today_offset_minutes)
        return candidate if candidate.date() == today else None

    periods = {
        "早上": rules.morning_minute_of_day,
        "上午": rules.late_morning_minute_of_day,
        "中午": rules.noon_minute_of_day,
        "下午": rules.afternoon_minute_of_day,
        "晚上": rules.evening_minute_of_day,
    }
    minute = periods.get(phrase[-2:], rules.default_minute_of_day)
    if phrase[-2:] in periods:
        phrase = phrase[:-2]

    if phrase == "今天":
        candidate = _at(today, minute)
        return candidate if candidate > local else None
    if phrase in ("明天", "后天"):
        return _at(today + timedelta(days=1 if phrase == "明天" else 2), minute)

    week = fullmatch(_WEEK_PHRASE, phrase)
    if week is not None:
        prefix, weekday = week.groups()
        offset = _WEEKDAYS[weekday] - today.weekday()
        candidate = _at(today + timedelta(days=offset + (7 if prefix == "下周" else 0)), minute)
        if candidate > local:
            return candidate
        return None if prefix == "这周" else candidate + timedelta(days=7)

    month = fullmatch(_MONTH_PHRASE, phrase)
    if month is not None:
        return _next_month_day(local, _day_number(month[1]), minute)
    return None
