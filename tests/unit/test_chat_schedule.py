from datetime import datetime, timedelta
from pathlib import Path
from shutil import copyfile

import pytest

from human.config import load_config
from human.core.clock import TZ
from human.core.errors import ConfigError
from human.core.rng import Rng
from human.persona import load_character
from human.runtime.schedule import activity_at, character_phone_available_at, next_read_time


def test_schedule_uses_beijing_time_and_quiet_period() -> None:
    settings = load_config(read_dotenv=False).runtime
    rng = Rng(1).stream("read")
    monday = datetime(2026, 11, 30, 10, tzinfo=TZ)
    assert activity_at(monday, settings) == "空闲"
    due = next_read_time(monday, monday, settings, rng)
    assert timedelta(minutes=1) <= due - monday <= timedelta(minutes=5)

    class_time = monday + timedelta(minutes=30)
    assert activity_at(class_time, settings) == "上课"
    due = next_read_time(class_time, class_time, settings, rng)
    assert timedelta(minutes=20) <= due - class_time <= timedelta(minutes=30)

    last = monday + timedelta(minutes=6)
    assert next_read_time(monday, last, settings, rng) == last + timedelta(minutes=1)


def test_read_waits_through_sleep() -> None:
    settings = load_config(read_dotenv=False).runtime
    rng = Rng(1).stream("read")
    early = datetime(2026, 11, 30, 3, tzinfo=TZ)
    late = early.replace(hour=1, minute=29)
    assert next_read_time(early, early, settings, rng) == early.replace(hour=8)
    assert next_read_time(late, late, settings, rng) == early.replace(hour=8)
    assert activity_at(early.replace(hour=23), settings) == "空闲"


def test_calendar_fallback_respects_hard_events_and_role_sleep() -> None:
    jiang = load_character()
    awake = datetime(2026, 12, 3, 20, tzinfo=TZ)
    exam = datetime(2026, 12, 12, 15, tzinfo=TZ)
    exam_end = exam.replace(hour=17, minute=25)
    assert character_phone_available_at(awake, jiang) == awake
    assert character_phone_available_at(exam - timedelta(seconds=1), jiang) == exam - timedelta(
        seconds=1
    )
    assert character_phone_available_at(exam, jiang) == exam_end
    assert character_phone_available_at(exam_end, jiang) == exam_end
    assert character_phone_available_at(awake.replace(hour=3), jiang) == awake.replace(hour=10)
    last = datetime.max.replace(tzinfo=TZ)
    assert character_phone_available_at(last, jiang) == last

    character_root = Path(__file__).resolve().parents[1] / "fixtures" / "characters"
    lin = load_character("lin-su", character_root=character_root)
    wake = datetime(2026, 11, 26, 8, 30, tzinfo=TZ)
    assert character_phone_available_at(wake.replace(hour=0), lin) == wake
    assert character_phone_available_at(wake, lin) == wake
    before_bed = wake.replace(hour=23, minute=29)
    assert character_phone_available_at(before_bed, lin) == before_bed
    assert character_phone_available_at(wake.replace(hour=23, minute=30), lin) == wake + timedelta(
        days=1
    )


def test_runtime_override_is_relative_to_environment_config(tmp_path: Path) -> None:
    environment = tmp_path / "sandbox.toml"
    environment.write_text(
        'runtime_config = "schedule.toml"\n' + Path("config/sandbox.toml").read_text()
    )
    copyfile("config/llm.toml", tmp_path / "llm.toml")
    schedule = tmp_path / "schedule.toml"
    schedule.write_text('wake_at = "07:25"\n')
    assert load_config(environment, read_dotenv=False).runtime.wake_at.minute == 25
    schedule.write_text('wake_at = "01:30"\n')
    with pytest.raises(ConfigError, match="运行时配置"):
        load_config(environment, read_dotenv=False)
