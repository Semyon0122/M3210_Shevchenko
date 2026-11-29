"""Lab 2 MCP server. Start with python -m app.mcp_server (stdio)."""

import asyncio
import json
import os
from datetime import UTC, date, datetime
from typing import Annotated, Literal
from uuid import UUID
from zoneinfo import ZoneInfoNotFoundError

import asyncpg
import mcp.types as types
from mcp.server import Server
from mcp.server.lowlevel.helper_types import ReadResourceContents
from mcp.server.stdio import stdio_server
from pydantic import AnyUrl, BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter

from app.lab2_store import Lab2Store
from app.lab3.contracts import City, Passage
from app.materials import CATALOG, CATALOG_URI, search
from app.schedule import Lesson, current_week, lessons_for
from app.weather import weather


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class WeatherArgs(Contract):
    city: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class ScheduleArgs(Contract):
    date: Annotated[str, Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")]


class ReminderArgs(Contract):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    remind_at: Annotated[
        str,
        Field(
            pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}(:[0-9]{2}(\.[0-9]+)?)?(Z|[+-][0-9]{2}:[0-9]{2})$"
        ),
    ]


class SearchArgs(Contract):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
    limit: int = Field(default=5, ge=1, le=5)


class ToolError(Contract):
    status: Literal["error"]
    code: str
    message: str


class WeatherResult(Contract):
    status: Literal["ok"]
    city: str
    country: str
    temperature_c: float
    weather_code: int
    wind_speed: float
    wind_unit: str
    observed_at: str
    timezone: str


class LocationOption(Contract):
    city: str
    country: str
    region: str


class WeatherChoices(Contract):
    status: Literal["ambiguous"]
    options: list[LocationOption]


class ScheduleResult(Contract):
    status: Literal["ok"]
    date: str
    lessons: list[Lesson]


class ReminderResult(Contract):
    status: Literal["ok"]
    reminder_id: int
    remind_at: str
    timezone: str
    created: bool


class SearchResult(Contract):
    status: Literal["ok"]
    matches: list[Passage] = Field(max_length=5)


def tool(name: str, description: str, arguments: type[Contract], result, read_only: bool):
    return types.Tool(
        name=name,
        description=description,
        inputSchema=arguments.model_json_schema(),
        outputSchema={"type": "object", **TypeAdapter(result | ToolError).json_schema()},
        annotations=types.ToolAnnotations(readOnlyHint=read_only, destructiveHint=False),
    )


TOOLS = [
    tool(
        "get_weather",
        "Текущая погода в городе, при необходимости с регионом и страной.",
        WeatherArgs,
        WeatherResult | WeatherChoices,
        True,
    ),
    tool(
        "get_schedule",
        "Занятия на одну календарную дату YYYY-MM-DD.",
        ScheduleArgs,
        ScheduleResult,
        True,
    ),
    tool(
        "add_reminder",
        "Создать напоминание с текстом и точным будущим временем после подтверждения.",
        ReminderArgs,
        ReminderResult,
        False,
    ),
    tool(
        "search_materials",
        "Поиск фрагментов в локальных учебных материалах.",
        SearchArgs,
        SearchResult,
        True,
    ),
]
WEEK_URI = AnyUrl("schedule://current-week")
MATERIALS_URI = AnyUrl(CATALOG_URI)
server = Server("itmo-student-tools")


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return TOOLS


def error(code: str, message: str) -> dict:
    return {"status": "error", "code": code, "message": message}


async def write_reminder(args: ReminderArgs, now: datetime) -> dict:
    timestamp = datetime.fromisoformat(args.remind_at)
    try:
        owner = int(os.environ["LAB2_OWNER_ID"])
        confirmation = UUID(os.environ["LAB2_CONFIRMATION_ID"])
        host = os.environ["LAB2_DB_HOST"]
        port = int(os.environ["LAB2_DB_PORT"])
        database = os.environ["LAB2_DB_NAME"]
        user = os.environ["LAB2_DB_USER"]
        password = os.environ["LAB2_DB_PASSWORD"]
    except (KeyError, ValueError):
        return error("unconfirmed", "Требуется действующее подтверждение владельца.")
    try:
        async with asyncpg.create_pool(
            host=host,
            port=port,
            database=database,
            user=user,
            password=password,
            min_size=1,
            max_size=1,
            timeout=5,
            command_timeout=5,
        ) as pool:
            result = await Lab2Store(pool).consume(owner, confirmation, args.text, timestamp, now)
    except (asyncpg.PostgresError, TimeoutError, OSError):
        return error("unavailable", "База напоминаний недоступна.")
    if result is None:
        return error("unconfirmed", "Подтверждение недействительно или срок истёк.")
    return {"status": "ok", **result}


async def call_tool(name: str, arguments: dict) -> dict:
    try:
        if name == "get_weather":
            city = WeatherArgs.model_validate(arguments).city
            location = os.environ.get("LAB3_VERIFIED_WEATHER")
            selected = City.model_validate_json(location) if location else None
            if selected is not None and selected.name != city:
                return error(
                    "invalid_arguments", "Город не совпадает с доверенным местоположением."
                )
            if selected is None:
                return await weather(city)
            return await weather(city, selected=selected)
        if name == "get_schedule":
            day = date.fromisoformat(ScheduleArgs.model_validate(arguments).date)
            try:
                lessons = await asyncio.to_thread(lessons_for, day)
            except (ValueError, OSError):
                return error("unavailable", "Расписание недоступно.")
            return {"status": "ok", "date": day.isoformat(), "lessons": lessons}
        if name == "add_reminder":
            return await write_reminder(ReminderArgs.model_validate(arguments), datetime.now(UTC))
        if name == "search_materials":
            args = SearchArgs.model_validate(arguments)
            try:
                matches = await asyncio.to_thread(search, args.query, args.limit)
            except OSError:
                return error("unavailable", "Учебные материалы недоступны.")
            return {"status": "ok", "matches": [match.model_dump() for match in matches]}
    except ValueError:
        return error("invalid_arguments", "Проверьте формат и значения аргументов.")
    return error("unknown_tool", "Неизвестный инструмент.")


@server.call_tool(validate_input=False)
async def handle_tool(name: str, arguments: dict):
    payload = await call_tool(name, arguments)
    if payload["status"] == "error":
        problem = ToolError.model_validate(payload)
        return types.CallToolResult(
            isError=True,
            content=[types.TextContent(type="text", text=problem.message)],
            structuredContent=problem.model_dump(),
        )
    return payload


@server.list_resources()
async def list_resources() -> list[types.Resource]:
    return [
        types.Resource(
            uri=WEEK_URI, name="Расписание на текущую неделю", mimeType="application/json"
        ),
        types.Resource(
            uri=MATERIALS_URI, name="Каталог учебных материалов", mimeType="application/json"
        ),
    ]


@server.read_resource()
async def read_resource(uri: AnyUrl):
    if uri == MATERIALS_URI:
        text = json.dumps({"documents": [doc.model_dump() for doc in CATALOG]}, ensure_ascii=False)
        return [ReadResourceContents(content=text, mime_type="application/json")]
    if uri != WEEK_URI:
        raise ValueError("Неизвестный ресурс.")
    try:
        text = await asyncio.to_thread(current_week, datetime.now(UTC))
    except (OSError, ValueError, ZoneInfoNotFoundError):
        raise ValueError("Расписание недоступно.") from None
    return [ReadResourceContents(content=text, mime_type="application/json")]


async def main() -> None:
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
