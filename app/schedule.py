"""Read the configured anonymized schedule without accepting a path from clients."""

import json
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Annotated
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

ClockTime = Annotated[str, Field(pattern=r"^(?:[01][0-9]|2[0-3]):[0-5][0-9]$")]
DEFAULT_FILE = Path(__file__).with_name("data") / "schedule.json"


class Lesson(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    start: ClockTime
    end: ClockTime
    title: str = Field(min_length=1, max_length=200)
    location: str = Field(min_length=1, max_length=200)


def read_schedule() -> dict[date, list[Lesson]]:
    source = Path(os.environ.get("LAB2_SCHEDULE_FILE", str(DEFAULT_FILE)))
    return TypeAdapter(dict[date, list[Lesson]]).validate_json(source.read_bytes())


def lessons_for(day: date) -> list[dict]:
    return [lesson.model_dump() for lesson in read_schedule().get(day, [])]


def current_week(now: datetime) -> str:
    timezone = ZoneInfo(os.environ.get("LAB2_SCHEDULE_TIMEZONE", "Europe/Moscow"))
    today = now.astimezone(timezone).date()
    monday = today - timedelta(days=today.weekday())
    schedule = read_schedule()
    days = {}
    for offset in range(7):
        day = monday + timedelta(days=offset)
        days[day.isoformat()] = [lesson.model_dump() for lesson in schedule.get(day, [])]
    return json.dumps({"timezone": timezone.key, "days": days}, ensure_ascii=False)
