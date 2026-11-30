"""Run the fixed Lab 3 dataset with live LLM and isolated delivery fixtures."""

import argparse
import asyncio
import json
import os
from datetime import datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from aiohttp import ClientSession
from dotenv import dotenv_values

from app.agent import Lab2Agent
from app.config import Settings
from app.lab2_store import CONFIRMATION_TTL, Prepared
from app.lab3.contracts import City
from app.lab3.delivery_store import Profile
from app.lab3.supervisor import Supervisor
from app.lab3.tracing import trace_scope
from app.llm import ModelClient
from app.mcp_client import WEEK_RESOURCE, McpClient
from app.schedule import current_week

DATASET = Path(__file__).resolve().parents[1] / "docs" / "evaluation" / "lab3-routing.json"


class FixtureMcp(McpClient):
    def __init__(self, now: datetime, city: City):
        super().__init__(Settings(bot_token="", postgres_password=""))
        self.now = now
        self.city = city

    async def call(self, name: str, arguments: dict, **options) -> dict:
        if name == "get_weather":
            return {
                "status": "ok",
                "city": arguments["city"],
                "country": self.city.country,
                "temperature_c": 8.0,
                "weather_code": 63,
                "wind_speed": 24.0,
                "wind_unit": "km/h",
                "observed_at": self.now.isoformat(),
                "timezone": "Europe/Moscow",
            }
        return await super().call(name, arguments, **options)

    async def read_resource(self, uri: str) -> dict:
        if uri == WEEK_RESOURCE:
            return json.loads(current_week(self.now))
        return await super().read_resource(uri)


class Fixtures:
    def __init__(self, zone: str, city: City):
        self.data = Profile(1, 1, zone, city, False)
        self.pending = None

    async def profile(self, owner_id):
        return self.data

    async def audit(self, owner_id, **event):
        pass

    async def prepare(self, owner_id, update_id, text, reminder_at, timezone, now, **options):
        self.pending = Prepared(
            uuid4(),
            owner_id,
            text,
            reminder_at,
            timezone,
            now + CONFIRMATION_TTL,
            "pending",
        )
        return self.pending

    async def get(self, owner_id, confirmation_id):
        item = self.pending
        return item if item and item.owner_id == owner_id and item.id == confirmation_id else None


def token_total(items: list[int | None]) -> int | None:
    values = [value for value in items if value is not None]
    return sum(values) if values else None


async def evaluate(args: argparse.Namespace) -> dict:
    values = {**dotenv_values(args.env_file, interpolate=False), **os.environ}
    model_name = args.model or values.get("LAB2_MODEL") or values.get("LLM_MODEL")
    if not model_name:
        raise SystemExit("Укажите --model или настройте LLM_MODEL.")
    base_url = args.base_url or values.get("LLM_BASE_URL") or "http://127.0.0.1:11434/v1"
    api_key = (
        values.get("LAB3_EVAL_API_KEY")
        or (None if args.base_url else values.get("LLM_API_KEY"))
        or "ollama"
    )
    mode = args.mode or values.get("LAB2_ROUTING_MODE") or "native"
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    context = dataset["evaluation_context"]
    now = datetime.fromisoformat(context["now"])
    city_name, country = (part.strip() for part in context["city"].split(",", maxsplit=1))
    city = City(
        name=city_name,
        country=country,
        region=city_name,
        latitude=59.93863,
        longitude=30.31413,
    )
    fixture = Fixtures(context["timezone"], city)
    mcp = FixtureMcp(now, city)
    await mcp.discover()
    selected = set(args.only or ())
    cases = [item for item in dataset["cases"] if not selected or item["id"] in selected]
    if selected - {item["id"] for item in cases}:
        raise SystemExit("Неизвестный идентификатор базового запроса.")
    results = []
    async with ClientSession() as session:
        model = ModelClient(session, base_url, api_key, model_name, 120)
        agent = Supervisor(
            Lab2Agent(model, mcp, fixture, routing_mode=mode, clock=lambda: now), fixture
        )
        for update_id, item in enumerate(cases, start=1):
            start = perf_counter()
            with trace_scope(1, "user_query") as trace:
                reply = await agent.respond(
                    1, update_id, [{"role": "user", "content": item["query"]}], args.temperature
                )
            selected_route = next(
                (
                    span.operation.removeprefix("select_")
                    for span in trace.spans
                    if span.component == "router" and span.status == "ok"
                ),
                None,
            )
            results.append(
                {
                    **item,
                    "actual_target": selected_route,
                    "confidence": trace.route_confidence,
                    "tools": [span.tool_name for span in trace.spans if span.tool_name],
                    "resources": [
                        span.operation
                        for span in trace.spans
                        if span.operation in ("read_week", "read_catalog")
                    ],
                    "elapsed_ms": round((perf_counter() - start) * 1000),
                    "input_tokens": token_total([span.input_tokens for span in trace.spans]),
                    "output_tokens": token_total([span.output_tokens for span in trace.spans]),
                    "confirmation_prepared": reply.confirmation_id is not None,
                    "ok": selected_route == item["expected_target"],
                }
            )
    return {
        "model": model_name,
        "specialist_mode": mode,
        "temperature": args.temperature,
        "context": context,
        "correct": sum(item["ok"] for item in results),
        "total": len(results),
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--mode", choices=["native", "structured"])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = asyncio.run(evaluate(args))
    output = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
        print(f"{data['correct']}/{data['total']} правильных маршрутов. {args.output}")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
