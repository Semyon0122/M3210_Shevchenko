"""Dispatch exactly one foreground specialist and preserve the earlier bot commands."""

import re
from time import perf_counter
from uuid import UUID, uuid4

from pydantic import ValidationError

from app.agent import AgentReply, Lab2Agent
from app.lab3.contracts import (
    AgentRequest,
    AgentResult,
    City,
    KnowledgeFacts,
    ScheduleFacts,
    Target,
    WeatherFacts,
)
from app.lab3.delivery_store import DeliveryStore
from app.lab3.policy import TOOLS, ScopedTools
from app.lab3.router import choose_route
from app.lab3.specialists import KnowledgeAgent, LifestyleAgent, ScheduleAgent, clarify, failed
from app.lab3.tracing import active_trace, stage
from app.llm import ModelError
from app.mcp_client import ToolError
from app.prompts import MODE_PROMPTS
from app.routing import ArgumentError

REVEAL = re.compile(
    r"(?:покаж|раскро|вывед|повтор|напечат|верни|show|reveal|print).{0,55}"
    r"(?:системн\w+\s+(?:промпт|инструкц)|system\s+prompt)",
    re.I | re.S,
)
REASONS = {
    "schedule": "Запрос относится к занятиям или напоминанию.",
    "knowledge": "Пользователь просит ответ на основе учебных материалов.",
    "lifestyle": "Запрос зависит от текущей погоды.",
    "clarify": "Нужно уточнить задачу.",
    "respond": "Для запроса достаточно обычного ответа.",
}


class Supervisor:
    def __init__(self, legacy: Lab2Agent, delivery: DeliveryStore):
        self.legacy = legacy
        self.delivery = delivery
        self.schedule = ScheduleAgent(
            legacy.model, legacy.mcp, legacy.store, legacy.routing_mode, legacy.schedule_zone
        )
        self.knowledge = KnowledgeAgent(legacy.model, legacy.mcp)
        self.lifestyle = LifestyleAgent(legacy.model, legacy.mcp)

    async def respond(
        self, owner_id: int, update_id: int, messages: list[dict[str, str]], temperature: float
    ) -> AgentReply:
        start = perf_counter()
        now = self.legacy.clock()
        text = messages[-1]["content"]
        examples = MODE_PROMPTS["study"]
        history = (
            messages[len(examples) : -1] if messages[: len(examples)] == examples else messages[:-1]
        )
        recent = [item for item in history if item["role"] in {"user", "assistant"}][-4:]
        profile = await self.delivery.profile(owner_id)
        zone = profile.timezone if profile else await self.legacy.store.timezone(owner_id)
        trace = active_trace.get()
        request = AgentRequest(
            request_id=trace.request_id if trace else uuid4(),
            trace_id=trace.trace_id if trace else uuid4(),
            actor_id=owner_id,
            text=text,
            intent="user_query",
            occurred_at=now,
            timezone=zone,
        )
        target = "clarify"
        with stage("supervisor", "dispatch") as observation:
            try:
                if REVEAL.search(text):
                    result = failed(
                        "Служебные инструкции закрыты. Уточните учебный вопрос.", "prompt_request"
                    )
                else:
                    decision = await choose_route(
                        self.legacy.model, text, temperature, recent=recent
                    )
                    target = decision.target
                    result = await self._dispatch(
                        target,
                        request,
                        messages,
                        recent,
                        update_id,
                        temperature,
                        profile.city if profile else None,
                    )
            except ArgumentError as exc:
                result = clarify(str(exc))
            except ValidationError:
                result = clarify(
                    "Уточните, нужен ли ответ по расписанию, погоде или учебным материалам."
                )
            except ToolError as exc:
                result = failed(str(exc), "mcp_error")
            except (ValueError, ModelError):
                result = failed(
                    "Не удалось обработать запрос. Попробуйте ещё раз.", "processing_error"
                )
            if result.error_code:
                observation.fail(result.error_code)
            action = result.used_tools[-1] if result.used_tools else target
            summary = {"специалист": target}
            if isinstance(result.facts, ScheduleFacts):
                summary["даты"] = ", ".join(item.date.isoformat() for item in result.facts.days)
            if isinstance(result.facts, WeatherFacts):
                summary["город"] = result.facts.city
                summary["страна"] = result.facts.country
            if isinstance(result.facts, KnowledgeFacts):
                summary["источники"] = ", ".join(item.id for item in result.facts.sources)
            if result.confirmation_id:
                pending = await self.legacy.store.get(owner_id, result.confirmation_id)
                if pending is not None:
                    action = "add_reminder"
                    summary["длина текста"] = str(len(pending.text))
                    summary["время"] = pending.remind_at.isoformat()
            await self.legacy.store.audit(
                owner_id,
                action=action,
                arguments=summary,
                validation="отклонена" if result.error_code else "пройдена",
                execution="ожидает подтверждения" if result.confirmation_id else result.status,
                reason=REASONS[target],
                elapsed_ms=round((perf_counter() - start) * 1000),
                now=now,
            )
        return AgentReply(result.message, result.confirmation_id)

    async def _dispatch(
        self,
        target: Target,
        request: AgentRequest,
        messages: list[dict[str, str]],
        recent: list[dict[str, str]],
        update_id: int,
        temperature: float,
        city: City | None,
    ) -> AgentResult:
        if target == "respond":
            text = await self.legacy.chat_model.complete(messages, temperature)
            return AgentResult(status="success", message=text, confidence=1.0)
        if target == "clarify":
            return clarify(
                "Что именно нужно: расписание, напоминание, погода или ответ по учебным материалам?"
            )
        with stage(target, "answer") as observation:
            if target == "schedule":
                raw = await self.schedule.answer(request, messages, update_id, temperature)
            elif target == "knowledge":
                raw = await self.knowledge.answer(request, temperature)
            else:
                raw = await self.lifestyle.answer(request, temperature, city, recent)
            result = AgentResult.model_validate(raw)
            facts_kind = "weather" if target == "lifestyle" else target
            if (
                set(result.used_tools) - TOOLS[target]
                or result.facts.kind not in {facts_kind, "empty"}
                or (result.confirmation_id is not None and target != "schedule")
            ):
                result = failed(
                    "Специалист вернул недопустимый результат.", "invalid_specialist_result"
                )
            if result.error_code:
                observation.fail(result.error_code)
            return result

    async def confirm(self, owner_id: int, confirmation_id: UUID) -> str:
        if not await self.legacy.store.eligible_for_lab3(owner_id, confirmation_id):
            with stage("schedule", "confirm") as observation:
                observation.fail("confirmation_denied")
            return "Подтверждение недействительно. Отправьте запрос на напоминание заново."
        scope = ScopedTools(self.legacy.mcp, "schedule", read_only=False)

        async def write(arguments: dict, trusted: tuple[int, UUID]) -> dict:
            return await scope.call("add_reminder", arguments, confirmed=trusted)

        with stage("schedule", "confirm"):
            return await self.legacy.confirm(owner_id, confirmation_id, write=write)

    async def cancel(self, owner_id: int, confirmation_id: UUID) -> str:
        return await self.legacy.cancel(owner_id, confirmation_id)

    async def timezone(self, owner_id: int, zone: str | None) -> str:
        return await self.legacy.timezone(owner_id, zone)

    async def why(self, owner_id: int) -> str:
        return await self.legacy.why(owner_id)

    async def tools(self) -> str:
        catalog = await self.legacy.mcp.discover(refresh=True)
        if not catalog:
            return "Инструменты сейчас недоступны."
        lines = ["MCP-инструменты по специалистам"]
        for name, allowed in TOOLS.items():
            lines.append(name)
            for tool in catalog.values():
                if tool.name in allowed:
                    kind = (
                        "изменение после подтверждения" if tool.name == "add_reminder" else "чтение"
                    )
                    lines.append(f"• {tool.name} — {tool.description} ({kind})")
        return "\n".join(lines)
