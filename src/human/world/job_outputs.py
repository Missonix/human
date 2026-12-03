"""Structured outputs for the world runtime's distinct model calls."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from human.world.schedule import ScheduleBlock

type ShortText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240)
]


class ScheduleDraft(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "blocks": [
                    {
                        "key": "routine:2026-11-26T08:00:00+08:00",
                        "wake_date": "2026-11-26",
                        "start_at": "2026-11-26T08:00:00+08:00",
                        "end_at": "2026-11-26T09:15:00+08:00",
                        "kind": "leisure",
                        "title": "在宿舍整理书桌",
                        "location": "宿舍",
                        "phone_availability": "free",
                        "can_elaborate": True,
                    }
                ]
            }
        },
    )

    blocks: list[ScheduleBlock] = Field(min_length=6)


class BlockDetail(BaseModel):
    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"example": {"detail_text": "在给旧笔记补目录"}}
    )

    detail_text: ShortText


class BlockActualSummary(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "actual_location": "宿舍",
                "actual_activity": "整理笔记",
                "summary": "在宿舍整理了笔记",
            }
        },
    )

    actual_location: ShortText | None = None
    actual_activity: ShortText | None = None
    summary: ShortText


class BrowseTerm(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_uid: str
    term: ShortText
    term_kind: Literal["word", "emoji"] = "word"
    meaning: ShortText | None = None
    character_fit: bool


class BrowseReaction(BaseModel):
    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"example": {"summary": "刷到夜校招生，有点想去看看"}}
    )

    summary: ShortText
    terms: list[BrowseTerm] = Field(default_factory=list, max_length=8)
