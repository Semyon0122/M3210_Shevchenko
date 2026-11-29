"""Measure the same routing and argument validation used by the running bot."""

import argparse
import asyncio
import json
import os
from datetime import datetime
from pathlib import Path
from time import perf_counter

from aiohttp import ClientSession
from dotenv import dotenv_values
from pydantic import ValidationError

from app.config import Settings
from app.llm import ModelClient, ModelError
from app.mcp_client import McpClient
from app.routing import SUPPORTED, ArgumentError, route, validated_arguments

DATASET = Path(__file__).resolve().parents[1] / "docs" / "evaluation" / "lab2-routing.json"


async def evaluate(args: argparse.Namespace) -> dict:
    values = {**dotenv_values(args.env_file, interpolate=False), **os.environ}
    model_name = args.model or values.get("LAB2_MODEL") or values.get("LLM_MODEL")
    if not model_name:
        raise SystemExit("Укажите --model или настройте LAB2_MODEL.")
    base_url = args.base_url or values.get("LLM_BASE_URL") or "http://127.0.0.1:11434/v1"
    if args.base_url:
        key = values.get("LAB2_EVAL_API_KEY") or "ollama"
    else:
        key = values.get("LAB2_EVAL_API_KEY") or values.get("LLM_API_KEY") or "ollama"
    mode = args.mode or values.get("LAB2_ROUTING_MODE") or "structured"
    timeout = int(values.get("LLM_TIMEOUT") or 90)
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    context = dataset["evaluation_context"]
    now = datetime.fromisoformat(context["now"])
    zone = context["timezone"]
    selected = set(args.only or [])
    cases = [case for case in dataset["cases"] if not selected or case["id"] in selected]
    if selected - {case["id"] for case in cases}:
        raise SystemExit("Указан неизвестный идентификатор базового запроса.")
    client = McpClient(Settings(bot_token="", postgres_password=""))
    tools = {name: tool for name, tool in (await client.discover()).items() if name in SUPPORTED}
    if set(tools) != SUPPORTED:
        raise SystemExit("Не удалось обнаружить три инструмента MCP.")

    results = []
    async with ClientSession() as session:
        model = ModelClient(session, base_url, key, model_name, timeout)
        for item in cases:
            start = perf_counter()
            query = item["query"]
            record = {**item, "actual_action": None, "actual_arguments": None}
            try:
                decision = await route(
                    model,
                    [{"role": "user", "content": query}],
                    tools,
                    now,
                    zone,
                    args.temperature,
                    mode,
                )
                record["actual_action"] = decision.action
                if decision.action in tools:
                    checked, _ = validated_arguments(
                        tools[decision.action], decision.arguments, prompt=query, zone=zone, now=now
                    )
                    record["actual_arguments"] = checked
                elif not decision.arguments:
                    record["actual_arguments"] = {}
                else:
                    raise ArgumentError("Unexpected arguments")
            except (ArgumentError, ModelError, ValidationError) as exc:
                record["error"] = type(exc).__name__
            record["routing_ok"] = record["actual_action"] == item["expected_action"]
            record["arguments_ok"] = record["routing_ok"] and (
                record["actual_arguments"] == item["expected_arguments"]
            )
            record["elapsed_ms"] = round((perf_counter() - start) * 1000)
            results.append(record)

    tool_cases = [item for item in results if item["expected_action"] in tools]
    return {
        "model": model_name,
        "mode": mode,
        "temperature": args.temperature,
        "context": context,
        "routing_correct": sum(item["routing_ok"] for item in results),
        "routing_total": len(results),
        "arguments_correct": sum(item["arguments_ok"] for item in tool_cases),
        "arguments_total": len(tool_cases),
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--base-url", help="Базовый URL Chat Completions для эксперимента")
    parser.add_argument("--model", help="Точное имя языковой модели")
    parser.add_argument("--mode", choices=["native", "structured"])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--only", nargs="+", help="Повторить указанные идентификаторы запросов")
    parser.add_argument("--output", type=Path, help="Путь для JSON с наблюдениями и метриками")
    args = parser.parse_args()
    result = asyncio.run(evaluate(args))
    data = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(data, encoding="utf-8")
        print(
            f"{result['routing_correct']}/{result['routing_total']} действий, "
            f"{result['arguments_correct']}/{result['arguments_total']} наборов аргументов. "
            f"Результаты: {args.output}"
        )
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
