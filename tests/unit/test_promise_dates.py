from datetime import UTC, datetime, timedelta

import pytest

from human.core.clock import TZ
from human.promises.dates import PromiseDateRules, resolve

_MONDAY = datetime(2026, 11, 30, 10, tzinfo=TZ)
_RULES = PromiseDateRules()


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("今天", datetime(2026, 11, 30, 11, tzinfo=TZ)),
        ("今晚", datetime(2026, 11, 30, 11, tzinfo=TZ)),
        ("今天中午", datetime(2026, 11, 30, 12, tzinfo=TZ)),
        ("明天", datetime(2026, 12, 1, 20, tzinfo=TZ)),
        ("明天早上", datetime(2026, 12, 1, 9, tzinfo=TZ)),
        ("后天", datetime(2026, 12, 2, 20, tzinfo=TZ)),
        ("后天上午", datetime(2026, 12, 2, 10, tzinfo=TZ)),
        ("周四", datetime(2026, 12, 3, 20, tzinfo=TZ)),
        ("星期四下午", datetime(2026, 12, 3, 15, tzinfo=TZ)),
        ("礼拜四晚上", datetime(2026, 12, 3, 20, tzinfo=TZ)),
        ("这周四", datetime(2026, 12, 3, 20, tzinfo=TZ)),
        ("下周一", datetime(2026, 12, 7, 20, tzinfo=TZ)),
        ("这周日", datetime(2026, 12, 6, 20, tzinfo=TZ)),
        ("１２ 号", datetime(2026, 12, 12, 20, tzinfo=TZ)),
        ("十二日下午", datetime(2026, 12, 12, 15, tzinfo=TZ)),
    ],
)
def test_date_phrases_use_beijing_calendar(phrase: str, expected: datetime) -> None:
    result = resolve(phrase, _MONDAY.astimezone(UTC), _RULES)

    assert result == expected
    assert result is not None and result.tzinfo == TZ


def test_passed_weekday_rolls_over_only_when_this_week_was_not_explicit() -> None:
    thursday = datetime(2026, 12, 3, 20, tzinfo=TZ)
    sunday = datetime(2026, 12, 6, 20, tzinfo=TZ)

    assert resolve("周四", thursday, _RULES) == thursday + timedelta(days=7)
    assert resolve("这周四", thursday, _RULES) is None
    assert resolve("这周一", sunday, _RULES) is None
    assert resolve("星期一", sunday, _RULES) == sunday + timedelta(days=1)


def test_month_day_skips_missing_days_and_passed_times() -> None:
    assert resolve("31 号", _MONDAY, _RULES) == datetime(2026, 12, 31, 20, tzinfo=TZ)
    assert resolve("31 号", datetime(2026, 1, 31, 21, tzinfo=TZ), _RULES) == datetime(
        2026, 3, 31, 20, tzinfo=TZ
    )
    assert resolve("29 日", datetime(2028, 2, 1, 12, tzinfo=TZ), _RULES) == datetime(
        2028, 2, 29, 20, tzinfo=TZ
    )


@pytest.mark.parametrize("phrase", ["0 号", "32 日", "00日", "下个月", "过两天", "以后"])
def test_date_rejects_unsupported_or_invalid_phrases(phrase: str) -> None:
    assert resolve(phrase, _MONDAY, _RULES) is None


def test_today_respects_midnight_and_requires_future_period() -> None:
    assert resolve("今晚", _MONDAY.replace(hour=23, minute=1), _RULES) is None
    assert resolve("今天", _MONDAY.replace(hour=23), _RULES) is None
    assert resolve("今天早上", _MONDAY, _RULES) is None
    assert resolve("今天上午", _MONDAY, _RULES) is None


def test_captured_date_rules_override_offsets_and_period_times() -> None:
    rules = PromiseDateRules(
        today_offset_minutes=2,
        default_minute_of_day=1111,
        evening_minute_of_day=1145,
    )
    restored = PromiseDateRules.model_validate_json(rules.model_dump_json())
    late = _MONDAY.replace(hour=23, minute=50)

    assert resolve("今晚", late, restored) == late + timedelta(minutes=2)
    assert resolve("明天", late, restored) == datetime(2026, 12, 1, 18, 31, tzinfo=TZ)
    assert resolve("明天晚上", late, restored) == datetime(2026, 12, 1, 19, 5, tzinfo=TZ)
