"""Validated inputs and results exchanged by the supervisor and specialists."""

from datetime import date
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from app.schedule import Lesson

Specialist = Literal["schedule", "knowledge", "lifestyle"]
Target = Literal["schedule", "knowledge", "lifestyle", "clarify", "respond"]
Intent = Literal["user_query", "daily_briefing"]
Confidence = Annotated[float, Field(ge=0, le=1)]


class Contract(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False, revalidate_instances="always"
    )


class RouteDecision(Contract):
    target: Target
    reason: str = Field(min_length=1, max_length=240)
    confidence: Confidence


class AgentRequest(Contract):
    request_id: UUID
    trace_id: UUID
    actor_id: int = Field(gt=0)
    text: str = Field(max_length=200000)
    intent: Intent
    occurred_at: AwareDatetime
    timezone: str | None


class City(Contract):
    name: str = Field(min_length=1, max_length=100)
    country: str = Field(min_length=1, max_length=100)
    region: str = Field(max_length=150)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)

    @property
    def label(self) -> str:
        return ", ".join(
            dict.fromkeys(part for part in (self.name, self.region, self.country) if part)
        )


class Day(Contract):
    date: date
    lessons: list[Lesson]


class ScheduleFacts(Contract):
    kind: Literal["schedule"] = "schedule"
    days: list[Day]


class Material(Contract):
    id: str = Field(pattern=r"^[a-z0-9_-]{1,60}$")
    title: str = Field(min_length=1, max_length=160)


class Passage(Material):
    excerpt: str = Field(min_length=1, max_length=700)


class KnowledgeFacts(Contract):
    kind: Literal["knowledge"] = "knowledge"
    sources: list[Passage] = Field(max_length=5)


class WeatherFacts(Contract):
    kind: Literal["weather"] = "weather"
    city: str
    country: str
    temperature_c: float
    weather_code: int = Field(ge=0, le=99)
    wind_speed: float = Field(ge=0)
    wind_unit: str
    observed_at: str
    timezone: str


class EmptyFacts(Contract):
    kind: Literal["empty"] = "empty"


Facts = Annotated[
    ScheduleFacts | KnowledgeFacts | WeatherFacts | EmptyFacts, Field(discriminator="kind")
]


class AgentResult(Contract):
    status: Literal["success", "needs_clarification", "not_found", "failed"]
    message: str = Field(min_length=1, max_length=16000)
    confidence: Confidence
    facts: Facts = Field(default_factory=EmptyFacts)
    used_tools: tuple[str, ...] = ()
    error_code: str | None = None
    confirmation_id: UUID | None = None
