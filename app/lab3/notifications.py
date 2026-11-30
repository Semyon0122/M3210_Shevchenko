"""Prepare one event per deadline, assemble briefings and deliver through Telegram."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo

import asyncpg
from aiogram import Bot
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
)

from app.lab3.contracts import AgentRequest, AgentResult
from app.lab3.delivery_store import MAX_ATTEMPTS, DeliveryJob, DeliveryStore, Profile
from app.lab3.specialists import KnowledgeAgent, LifestyleAgent, ScheduleAgent
from app.lab3.tracing import Trace, TraceStore, stage, trace_scope

logger = logging.getLogger(__name__)
BRIEFING_TIME = time(8)
TICK_SECONDS = 5
QUEUE_BATCH = 8
SOURCE_TIMEOUT = 12
SEND_TIMEOUT = 10
MAX_SECTION = 850


class DeliveryFailure(Exception):
    def __init__(self, code: str, *, temporary: bool, retry_after: int = 0):
        super().__init__(code)
        self.code = code
        self.temporary = temporary
        self.retry_after = retry_after


async def telegram_send(bot: Bot, chat_id: int, text: str) -> None:
    try:
        await bot.send_message(chat_id, text, parse_mode=None, request_timeout=SEND_TIMEOUT)
    except TelegramRetryAfter as exc:
        raise DeliveryFailure("rate_limit", temporary=True, retry_after=exc.retry_after) from None
    except (TelegramNetworkError, TelegramServerError):
        raise DeliveryFailure("telegram_unavailable", temporary=True) from None
    except TelegramAPIError:
        raise DeliveryFailure("telegram_rejected", temporary=False) from None


def _briefing_slot(profile: Profile, now: datetime) -> datetime:
    zone = ZoneInfo(profile.timezone or "UTC")
    return datetime.combine(now.astimezone(zone).date(), BRIEFING_TIME, tzinfo=zone)


class NotificationWorker:
    def __init__(
        self,
        store: DeliveryStore,
        traces: TraceStore,
        schedule: ScheduleAgent,
        knowledge: KnowledgeAgent,
        lifestyle: LifestyleAgent,
        sender: Callable[[int, str], Awaitable[None]],
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        self.store = store
        self.traces = traces
        self.schedule = schedule
        self.knowledge = knowledge
        self.lifestyle = lifestyle
        self.sender = sender
        self.clock = clock

    async def run(self) -> None:
        while True:
            try:
                await self.tick()
            except (asyncpg.PostgresError, OSError, TimeoutError) as exc:
                logger.warning("Сбой фоновой обработки (%s)", type(exc).__name__)
            await asyncio.sleep(TICK_SECONDS)

    async def tick(self) -> None:
        now = self.clock()
        await self.store.enqueue_reminders(now)
        for profile in await self.store.briefing_profiles():
            slot = _briefing_slot(profile, now)
            await self.store.enqueue_briefing(profile.owner_id, slot.date(), slot, now)
        await self.store.expire(now)
        for _ in range(QUEUE_BATCH):
            job = await self.store.claim(self.clock())
            if job is None:
                return
            with trace_scope(job.owner_id, job.kind) as trace:
                try:
                    with stage("worker", "deliver"):
                        await self._deliver(job, trace)
                finally:
                    await self.traces.record(trace)

    def _valid_profile(self, profile: Profile | None, job: DeliveryJob) -> bool:
        if profile is None:
            return False
        if job.kind == "reminder_delivery":
            return True
        if not profile.briefing_enabled or profile.city is None or profile.timezone is None:
            return False
        return _briefing_slot(profile, self.clock()) == job.scheduled_at

    async def _deliver(self, job: DeliveryJob, trace: Trace) -> None:
        profile = await self.store.profile(job.owner_id)
        if profile is None or not self._valid_profile(profile, job):
            await self.store.finish(job, "cancelled", self.clock(), error_code="consent_or_profile")
            return
        if job.kind == "daily_briefing":
            body = await self._briefing(profile, trace)
        else:
            record = await self.store.reminder(job.owner_id, job.reminder_id)
            if record is None:
                await self.store.finish(
                    job, "cancelled", self.clock(), error_code="reminder_missing"
                )
                return
            late = self.clock() > record.remind_at
            note = " · с задержкой" if late else ""
            body = f"Напоминание{note}\n\n{record.text}"
        now = self.clock()
        if now > job.deadline:
            await self.store.finish(job, "missed", now, error_code="expired")
            return
        if not await self.store.has_lease(job, now):
            return
        current = await self.store.profile(job.owner_id)
        if (
            current is None
            or not self._valid_profile(current, job)
            or (job.kind == "daily_briefing" and current != profile)
        ):
            await self.store.finish(job, "cancelled", self.clock(), error_code="consent_or_profile")
            return
        now = self.clock()
        if now > job.deadline:
            await self.store.finish(job, "missed", now, error_code="expired")
            return
        with stage("telegram", "send") as observation:
            try:
                async with asyncio.timeout(SEND_TIMEOUT):
                    await self.sender(current.destination_chat_id, body)
            except TimeoutError:
                observation.fail("send_timeout")
                await self._retry(job, DeliveryFailure("send_timeout", temporary=True))
            except DeliveryFailure as exc:
                observation.fail(exc.code)
                await self._retry(job, exc)
            else:
                await self.store.finish(job, "sent", self.clock())

    async def _retry(self, job: DeliveryJob, problem: DeliveryFailure) -> None:
        now = self.clock()
        if now > job.deadline:
            await self.store.finish(job, "missed", now, error_code="expired")
            return
        if not problem.temporary or job.attempts >= MAX_ATTEMPTS:
            await self.store.finish(job, "failed", now, error_code=problem.code)
            return
        delay = max(problem.retry_after, 10 if job.attempts == 1 else 30)
        next_attempt = now + timedelta(seconds=delay)
        if next_attempt <= job.deadline:
            await self.store.finish(
                job, "retry", now, error_code=problem.code, retry_at=next_attempt
            )
        else:
            await self.store.finish(job, "missed", now, error_code="retry_outside_window")

    async def _briefing(self, profile: Profile, trace: Trace) -> str:
        zone = ZoneInfo(profile.timezone or "UTC")
        now = self.clock()
        local = now.astimezone(zone)
        request = AgentRequest(
            request_id=trace.request_id,
            trace_id=trace.trace_id,
            actor_id=profile.owner_id,
            text="",
            intent="daily_briefing",
            occurred_at=now,
            timezone=profile.timezone,
        )
        assert profile.city is not None
        with stage("briefing", "assemble"):
            sections = await asyncio.gather(
                self._section("schedule", self.schedule.daily(request)),
                self._section("reminders", self._day_reminders(profile, local)),
                self._section("lifestyle", self.lifestyle.daily(profile.city)),
                self._section("knowledge", self.knowledge.daily(request)),
            )
        prepared = self.clock().astimezone(zone)
        titles = ("Занятия", "Напоминания", "Погода", "Учебный фокус")
        lines = [f"Сводка на {local:%d.%m.%Y}\nПодготовлена в {prepared:%H:%M} ({zone.key})."]
        lines.extend(f"{title}\n{value}" for title, value in zip(titles, sections, strict=True))
        return "\n\n".join(lines)

    async def _section(self, name: str, content: Awaitable[AgentResult | str]) -> str:
        with stage(name, "briefing_section") as observation:
            try:
                async with asyncio.timeout(SOURCE_TIMEOUT):
                    result = await content
            except TimeoutError:
                observation.fail("source_timeout")
                return "Источник не ответил вовремя."
            except Exception as exc:
                observation.fail(type(exc).__name__)
                return "Источник сейчас недоступен."
            if isinstance(result, AgentResult) and result.error_code:
                observation.fail(result.error_code)
            text = result.message if isinstance(result, AgentResult) else result
            return text if len(text) <= MAX_SECTION else text[: MAX_SECTION - 1] + "…"

    async def _day_reminders(self, profile: Profile, local: datetime) -> str:
        start = datetime.combine(local.date(), time.min, tzinfo=local.tzinfo)
        end = datetime.combine(local.date() + timedelta(days=1), time.min, tzinfo=local.tzinfo)
        reminders = await self.store.reminders_between(profile.owner_id, start, end)
        if not reminders:
            return "На сегодня нет запланированных напоминаний."
        return "\n".join(
            f"• {item.remind_at.astimezone(local.tzinfo):%H:%M} — {item.text}" for item in reminders
        )
