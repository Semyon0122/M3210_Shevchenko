"""Current weather via Open-Meteo's geocoding and forecast APIs."""

from collections import Counter
from datetime import datetime
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import aiohttp
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
Nonempty = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]


class Place(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    name: Nonempty
    country: str = ""
    country_code: str = ""
    admin1: str = ""
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)

    @property
    def country_label(self) -> str:
        return self.country or self.country_code or "страна не указана"


class SearchResponse(BaseModel):
    model_config = ConfigDict(strict=True)
    results: list[Place] = Field(default_factory=list)
    generationtime_ms: float | None = None


class Observation(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    time: str
    temperature_2m: float
    weather_code: int = Field(ge=0, le=99)
    wind_speed_10m: float = Field(ge=0)


class Units(BaseModel):
    temperature_2m: Literal["°C"]
    wind_speed_10m: Literal["km/h"]


class Forecast(BaseModel):
    model_config = ConfigDict(strict=True)
    timezone: Nonempty
    current: Observation
    current_units: Units


async def get_json(session: aiohttp.ClientSession, url: str, params: dict):
    for attempt in range(2):
        try:
            async with session.get(url, params=params, allow_redirects=False) as response:
                if response.status >= 500 and attempt == 0:
                    continue
                if response.status != 200:
                    raise aiohttp.ClientError("Unexpected HTTP status")
                return await response.json()
        except (TimeoutError, aiohttp.ClientConnectionError):
            if attempt:
                raise
    raise aiohttp.ClientError("Weather provider unavailable")


def match_places(places: list[Place], name: str, qualifiers: list[str]) -> list[tuple[Place, str]]:
    # Geocoding can return two settlements with the same name even within one region.
    unique = {(p.name, p.country_label, p.latitude, p.longitude): p for p in places}.values()
    counts = Counter((p.name, p.country_label, p.admin1) for p in unique)
    matches = []
    for place in unique:
        region = place.admin1
        if counts[place.name, place.country_label, place.admin1] > 1:
            region = f"{region} ({place.latitude:g}° {place.longitude:g}°)".strip()
        terms = {
            v.casefold() for v in (place.country_label, place.country_code, place.admin1, region)
        }
        if all(q.casefold() in terms for q in qualifiers):
            matches.append((place, region))
    exact = [match for match in matches if match[0].name.casefold() == name.casefold()]
    return exact or matches


async def weather(city: str) -> dict:
    name, *qualifiers = [part.strip() for part in city.split(",")]
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as session:
            raw = await get_json(
                session, GEOCODING_URL, {"name": name, "language": "ru", "count": 100}
            )
            locations = SearchResponse.model_validate(raw)
            if "results" not in raw and locations.generationtime_ms is None:
                raise ValueError("Invalid geocoding response")
            matches = match_places(locations.results, name, qualifiers)
            if not matches:
                return {"status": "error", "code": "not_found", "message": "Город не найден."}
            if len(matches) > 1:
                return {
                    "status": "ambiguous",
                    "options": [
                        {"city": p.name, "country": p.country_label, "region": region}
                        for p, region in matches
                    ],
                }
            place, _ = matches[0]
            raw = await get_json(
                session,
                FORECAST_URL,
                {
                    "latitude": place.latitude,
                    "longitude": place.longitude,
                    "current": "temperature_2m,weather_code,wind_speed_10m",
                    "temperature_unit": "celsius",
                    "wind_speed_unit": "kmh",
                    "timezone": "auto",
                },
            )
            forecast = Forecast.model_validate(raw)
            ZoneInfo(forecast.timezone)
            datetime.fromisoformat(forecast.current.time)
            return {
                "status": "ok",
                "city": place.name,
                "country": place.country_label,
                "temperature_c": forecast.current.temperature_2m,
                "weather_code": forecast.current.weather_code,
                "wind_speed": forecast.current.wind_speed_10m,
                "wind_unit": forecast.current_units.wind_speed_10m,
                "observed_at": forecast.current.time,
                "timezone": forecast.timezone,
            }
    except TimeoutError:
        return {
            "status": "error",
            "code": "timeout",
            "message": "Погодный сервис не ответил вовремя.",
        }
    except (aiohttp.ClientError, OSError):
        return {"status": "error", "code": "unavailable", "message": "Погодный сервис недоступен."}
    except (ValueError, ZoneInfoNotFoundError):
        return {
            "status": "error",
            "code": "invalid_response",
            "message": "Некорректные данные погоды.",
        }
