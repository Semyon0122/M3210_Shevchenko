import json
import sys
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import aiohttp
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app import weather
from app.mcp_server import call_tool
from app.schedule import current_week

MOSCOW = {
    "name": "Москва",
    "country": "Россия",
    "admin1": "Москва",
    "latitude": 55.75,
    "longitude": 37.62,
}
FORECAST = {
    "current": {
        "time": "2026-10-12T15:00",
        "temperature_2m": 10.5,
        "weather_code": 3,
        "wind_speed_10m": 4.0,
    },
    "timezone": "Europe/Moscow",
    "current_units": {"temperature_2m": "°C", "wind_speed_10m": "km/h"},
}
LESSON = {"start": "10:00", "end": "11:00", "title": "Алгоритмы", "location": "А-1"}


async def test_weather_uses_geocoded_location_and_current_observation(monkeypatch):
    fetch = AsyncMock(side_effect=[{"results": [MOSCOW]}, FORECAST])
    monkeypatch.setattr(weather, "get_json", fetch)
    assert await call_tool("get_weather", {"city": "  Москва, Россия  "}) == {
        "status": "ok",
        "city": "Москва",
        "country": "Россия",
        "temperature_c": 10.5,
        "weather_code": 3,
        "wind_speed": 4.0,
        "wind_unit": "km/h",
        "observed_at": "2026-10-12T15:00",
        "timezone": "Europe/Moscow",
    }
    assert fetch.await_args_list[0].args[1] == weather.GEOCODING_URL
    _, url, params = fetch.await_args_list[1].args
    assert url == weather.FORECAST_URL
    assert params["latitude"] == 55.75
    assert params["longitude"] == 37.62


async def test_weather_ambiguity_lists_regions_and_accepts_the_selection(monkeypatch):
    second = {**MOSCOW, "admin1": "Другая область", "latitude": 52.0}
    results = {"results": [MOSCOW, second]}
    fetch = AsyncMock(side_effect=[results, results, FORECAST])
    monkeypatch.setattr(weather, "get_json", fetch)
    assert await call_tool("get_weather", {"city": "Москва"}) == {
        "status": "ambiguous",
        "options": [
            {"city": "Москва", "country": "Россия", "region": "Москва"},
            {"city": "Москва", "country": "Россия", "region": "Другая область"},
        ],
    }
    assert fetch.await_count == 1
    assert (await call_tool("get_weather", {"city": "Москва, Другая область, Россия"}))[
        "status"
    ] == "ok"
    assert fetch.await_args.args[2]["latitude"] == 52.0


def test_same_name_in_same_region_has_selectable_location_labels():
    locations = [weather.Place(**{**MOSCOW, "latitude": lat}) for lat in (55.8, 55.9)]
    first, second = weather.match_places(locations, "Москва", [])
    assert first[1] != second[1]
    assert weather.match_places(locations, "Москва", [second[1], "Россия"]) == [second]


async def test_geocoding_can_omit_localized_country_name(monkeypatch):
    same_name = {
        "name": "Москва",
        "country_code": "US",
        "admin1": "Айдахо",
        "latitude": 46.73,
        "longitude": -116.99,
    }
    results = {"results": [MOSCOW, same_name]}
    fetch = AsyncMock(side_effect=[results, results, FORECAST])
    monkeypatch.setattr(weather, "get_json", fetch)
    ambiguous = await call_tool("get_weather", {"city": "Москва"})
    assert ambiguous["status"] == "ambiguous"
    assert ambiguous["options"][1]["country"] == "US"
    selected = await call_tool("get_weather", {"city": "Москва, Россия"})
    assert selected["status"] == "ok"
    assert selected["country"] == "Россия"


@pytest.mark.parametrize(
    ("response", "code"),
    [
        ({"generationtime_ms": 2.0}, "not_found"),
        ({"wrong": "shape"}, "invalid_response"),
        (TimeoutError(), "timeout"),
        (aiohttp.ClientConnectionError(), "unavailable"),
        ({"results": [{"name": "Москва"}]}, "invalid_response"),
    ],
)
async def test_weather_failures_are_explicit(monkeypatch, response, code):
    fetch = AsyncMock(side_effect=[response])
    monkeypatch.setattr(weather, "get_json", fetch)
    result = await call_tool("get_weather", {"city": "Москва"})
    assert (result["status"], result["code"]) == ("error", code)


async def test_weather_rejects_missing_observation_fields(monkeypatch):
    monkeypatch.setattr(weather, "get_json", AsyncMock(side_effect=[{"results": [MOSCOW]}, {}]))
    result = await call_tool("get_weather", {"city": "Москва"})
    assert result["code"] == "invalid_response"


@pytest.mark.parametrize(
    ("name", "args", "code"),
    [
        ("get_weather", {"city": "  "}, "invalid_arguments"),
        ("get_weather", {"city": "a" * 101}, "invalid_arguments"),
        ("get_schedule", {"date": "12/10/2026"}, "invalid_arguments"),
        ("get_schedule", {"date": "2026-02-30"}, "invalid_arguments"),
        ("get_schedule", {"date": "2026-10-12", "path": "/tmp/file"}, "invalid_arguments"),
        ("add_reminder", {"text": "  ", "remind_at": "2099-01-01T10:00:00Z"}, "invalid_arguments"),
        ("add_reminder", {"text": "обед", "remind_at": "2099-01-01T10:00"}, "invalid_arguments"),
        ("add_reminder", {"text": "обед", "remind_at": "2000-01-01T10:00Z"}, "unconfirmed"),
        (
            "add_reminder",
            {"text": "обед", "remind_at": "2099-01-01T10:00Z", "owner_id": 5},
            "invalid_arguments",
        ),
        ("unknown", {}, "unknown_tool"),
    ],
)
async def test_mcp_tools_reject_invalid_input(name, args, code):
    result = await call_tool(name, args)
    assert (result["status"], result["code"]) == ("error", code)


def test_week_resource_uses_schedule_timezone_across_new_year(monkeypatch, tmp_path):
    source = tmp_path / "timetable.json"
    source.write_text(json.dumps({"2024-12-30": [LESSON]}), encoding="utf-8")
    monkeypatch.setenv("LAB2_SCHEDULE_FILE", str(source))
    monkeypatch.setenv("LAB2_SCHEDULE_TIMEZONE", "Europe/Moscow")
    week = json.loads(current_week(datetime(2024, 12, 29, 22, 0, tzinfo=UTC)))
    assert week["timezone"] == "Europe/Moscow"
    assert list(week["days"]) == [
        "2024-12-30",
        "2024-12-31",
        "2025-01-01",
        "2025-01-02",
        "2025-01-03",
        "2025-01-04",
        "2025-01-05",
    ]
    assert week["days"]["2024-12-30"] == [LESSON]
    assert week["days"]["2025-01-05"] == []


async def test_independent_stdio_client_discovers_schema_reads_and_cannot_write(tmp_path):
    source = tmp_path / "timetable.json"
    source.write_text(json.dumps({"2026-10-12": [LESSON]}), encoding="utf-8")
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server"],
        env={"LAB2_SCHEDULE_FILE": str(source), "PYTHONUTF8": "1"},
    )
    async with stdio_client(server) as streams, ClientSession(*streams) as client:
        await client.initialize()
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert set(tools) == {"get_weather", "get_schedule", "add_reminder", "search_materials"}
        for tool in tools.values():
            assert tool.inputSchema["additionalProperties"] is False
            assert tool.outputSchema["type"] == "object"
        assert set(tools["add_reminder"].inputSchema["properties"]) == {"text", "remind_at"}
        with_lessons = await client.call_tool("get_schedule", {"date": "2026-10-12"})
        assert with_lessons.structuredContent == {
            "status": "ok",
            "date": "2026-10-12",
            "lessons": [LESSON],
        }
        empty = await client.call_tool("get_schedule", {"date": "2026-10-13"})
        assert empty.structuredContent == {"status": "ok", "date": "2026-10-13", "lessons": []}
        resources = {str(item.uri): item for item in (await client.list_resources()).resources}
        resource = resources["schedule://current-week"]
        week = await client.read_resource(resource.uri)
        assert len(json.loads(week.contents[0].text)["days"]) == 7
        catalog = await client.read_resource(resources["materials://catalog"].uri)
        assert len(json.loads(catalog.contents[0].text)["documents"]) == 3
        result = await client.call_tool("search_materials", {"query": "Что такое MCP?", "limit": 1})
        assert result.structuredContent["matches"][0]["id"] == "mcp"
        denied = await client.call_tool(
            "add_reminder", {"text": "Позвонить", "remind_at": "2099-01-01T10:00:00Z"}
        )
        assert denied.structuredContent["code"] == "unconfirmed"
        assert denied.isError
