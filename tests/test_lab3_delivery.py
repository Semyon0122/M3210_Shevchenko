import asyncio
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from test_integration import database as database
from test_integration import pytestmark as pytestmark

from app.agent import Lab2Agent
from app.db import create_pool
from app.lab2_store import Lab2Store
from app.lab3.contracts import AgentResult, City
from app.lab3.delivery_store import LEASE_TIME, DeliveryStore
from app.lab3.notifications import DeliveryFailure, NotificationWorker
from app.lab3.supervisor import Supervisor
from app.lab3.tracing import TraceStore, stage, trace_scope
from app.mcp_client import McpClient

NOW = datetime(2026, 10, 12, 5, 0, tzinfo=UTC)
CITY = City(name="Казань", country="Россия", region="Татарстан", latitude=55.79, longitude=49.12)


@dataclass
class Clock:
    now: datetime = NOW

    def __call__(self):
        return self.now


@pytest.fixture
async def stores(database):
    settings, _, _, _ = database
    pool = await create_pool(settings)
    try:
        lab2 = Lab2Store(pool)
        await lab2.init()
        outbox = DeliveryStore(pool)
        await outbox.init()
        traces = TraceStore(pool)
        await traces.init()
        yield lab2, outbox, traces
    finally:
        await pool.close()


async def add_reminder(lab2, owner, update, due):
    prior = due - timedelta(hours=1)
    pending = await lab2.prepare(owner, update, f"Напоминание {update}", due, "UTC", prior)
    return await lab2.consume(owner, pending.id, pending.text, due, prior)


def worker_for(stores, clock):
    _, store, traces = stores
    schedule, knowledge, lifestyle, sender = (AsyncMock() for _ in range(4))
    schedule.daily.return_value = AgentResult(
        status="success", confidence=1.0, message="На сегодня занятий нет."
    )
    knowledge.daily.return_value = AgentResult(
        status="success", confidence=1.0, message="Повтори MCP. Источник: [mcp]."
    )
    lifestyle.daily.return_value = AgentResult(
        status="failed",
        confidence=0.0,
        message="Погода недоступна.",
        error_code="weather_unavailable",
    )
    return NotificationWorker(store, traces, schedule, knowledge, lifestyle, sender, clock=clock)


async def test_city_consent_and_traces_are_owner_bound(stores):
    lab2, store, traces = stores
    await store.remember_destination(1, 9001)
    await store.remember_destination(2, 9002)
    assert not await store.set_briefing(1, True)
    await lab2.set_timezone(1, "Europe/Moscow")
    assert not await store.set_briefing(1, True)
    (proposal,) = await store.propose_cities(1, [CITY], NOW)
    choice, _ = proposal
    assert (await store.profile(1)).city is None
    assert await store.select_city(2, choice, NOW) is None
    assert await store.select_city(1, choice, NOW + timedelta(minutes=5)) is None
    assert await store.select_city(1, choice, NOW) == CITY
    assert await store.select_city(1, choice, NOW) is None
    assert await store.set_briefing(1, True)
    first = await store.profile(1)
    second = await store.profile(2)
    assert first.destination_chat_id == 9001 and first.briefing_enabled and first.city == CITY
    assert (
        second.destination_chat_id == 9002 and not second.briefing_enabled and second.city is None
    )

    with trace_scope(1, "user_query") as trace:
        with stage("supervisor", "dispatch"):
            with stage("mcp", "call", tool="get_weather"):
                pass
    await traces.save(trace)
    output = await traces.describe(1, trace.trace_id)
    assert str(trace.trace_id) in output and "get_weather" in output
    assert "9001" not in output
    spans = await traces.pool.fetch(
        "SELECT span_id, parent_span_id FROM lab3_spans WHERE trace_id=$1 ORDER BY started_at",
        trace.trace_id,
    )
    assert spans[1]["parent_span_id"] == spans[0]["span_id"]
    assert await traces.describe(2, trace.trace_id) == "Трасса не найдена."


async def test_concurrent_preparation_and_restart_keep_one_reminder(stores):
    lab2, store, _ = stores
    clock = Clock()
    await store.remember_destination(1, 9001)
    old = await add_reminder(lab2, 1, 2, NOW - timedelta(minutes=16))
    await add_reminder(lab2, 1, 3, NOW)
    await add_reminder(lab2, 1, 4, NOW + timedelta(days=1))
    await asyncio.gather(
        store.enqueue_reminders(NOW), DeliveryStore(store.pool).enqueue_reminders(NOW)
    )
    await store.enqueue_reminders(NOW)
    await store.enqueue_reminders(NOW)
    assert await store.pool.fetchval("SELECT count(*) FROM lab3_outbox") == 2
    assert (
        await store.pool.fetchval(
            "SELECT state FROM lab3_outbox WHERE reminder_id=$1", old["reminder_id"]
        )
        == "missed"
    )
    leases = [item for item in await asyncio.gather(store.claim(NOW), store.claim(NOW)) if item]
    assert len(leases) == 1 and leases[0].attempts == 1
    assert await DeliveryStore(store.pool).claim(NOW + LEASE_TIME - timedelta(seconds=1)) is None
    resumed = await DeliveryStore(store.pool).claim(NOW + LEASE_TIME)
    assert resumed.id == leases[0].id and resumed.attempts == 2
    assert not await store.finish(leases[0], "sent", NOW + LEASE_TIME)
    clock.now = NOW + 2 * LEASE_TIME
    worker = worker_for(stores, clock)
    await worker.tick()
    await worker.tick()
    worker.sender.assert_awaited_once_with(9001, "Напоминание · с задержкой\n\nНапоминание 3")
    assert (
        await store.pool.fetchval("SELECT state FROM lab3_outbox WHERE id=$1", resumed.id) == "sent"
    )
    await add_reminder(lab2, 17, 5, clock.now)
    await worker.tick()
    worker.sender.assert_awaited_once()
    await store.remember_destination(17, 9017)
    await worker.tick()
    assert worker.sender.await_args.args[0] == 9017


async def test_retry_limit_permanent_error_and_reminder_grace(stores):
    lab2, store, _ = stores
    clock = Clock()
    for owner in (1, 2, 3, 4):
        await store.remember_destination(owner, 9000 + owner)
    bound = await add_reminder(lab2, 1, 1, NOW - timedelta(minutes=15))
    retry = await add_reminder(lab2, 2, 2, NOW)
    blocked = await add_reminder(lab2, 3, 3, NOW)
    expired = await add_reminder(lab2, 4, 4, NOW - timedelta(minutes=15, microseconds=1))
    worker = worker_for(stores, clock)

    async def send(chat, _):
        if chat == 9002:
            raise DeliveryFailure("temporary", temporary=True)
        if chat == 9003:
            raise DeliveryFailure("blocked", temporary=False)

    worker.sender.side_effect = send
    await worker.tick()
    clock.now += timedelta(seconds=10)
    await worker.tick()
    clock.now += timedelta(seconds=30)
    await worker.tick()
    await worker.tick()
    rows = await store.pool.fetch("SELECT reminder_id, state, attempts FROM lab3_outbox")
    state = {row["reminder_id"]: (row["state"], row["attempts"]) for row in rows}
    assert state == {
        bound["reminder_id"]: ("sent", 1),
        retry["reminder_id"]: ("failed", 3),
        blocked["reminder_id"]: ("failed", 1),
        expired["reminder_id"]: ("missed", 0),
    }
    assert len(worker.sender.await_args_list) == 5


async def test_briefing_grace_partial_data_and_recheck_of_consent(stores):
    lab2, store, traces = stores
    clock = Clock(NOW - timedelta(seconds=1))
    await store.remember_destination(1, 9001)
    await lab2.set_timezone(1, "Europe/Moscow")
    worker = worker_for(stores, clock)
    await worker.tick()
    worker.sender.assert_not_awaited()
    (proposal,) = await store.propose_cities(1, [CITY], clock.now)
    await store.select_city(1, proposal[0], clock.now)
    await store.set_briefing(1, True)
    await worker.tick()
    worker.sender.assert_not_awaited()
    clock.now = NOW + timedelta(hours=1, microseconds=1)
    await worker.tick()
    worker.sender.assert_not_awaited()
    clock.now = NOW + timedelta(days=1, hours=1)
    await asyncio.gather(worker.tick(), worker.tick())
    worker.sender.assert_awaited_once()
    destination, text = worker.sender.await_args.args
    assert destination == 9001
    assert "занятий нет" in text and "нет запланированных" in text
    assert "Погода недоступна" in text and "Источник: [mcp]" in text
    assert "09:00 (Europe/Moscow)" in text
    assert "weather_unavailable" in await traces.describe(1)

    clock.now = NOW + timedelta(days=2)

    async def withdraw(_):
        await store.set_briefing(1, False)
        return AgentResult(status="not_found", confidence=0.0, message="Материалы отсутствуют.")

    worker.knowledge.daily.side_effect = withdraw
    await worker.tick()
    worker.sender.assert_awaited_once()
    assert (
        await store.pool.fetchval(
            "SELECT state FROM lab3_outbox WHERE local_date=$1", clock.now.date()
        )
        == "cancelled"
    )


async def test_only_checked_schedule_request_can_be_confirmed_in_lab3(database, stores):
    settings, _, _, _ = database
    lab2, store, _ = stores
    now = datetime.now(UTC).replace(microsecond=0)
    future = now + timedelta(minutes=5)
    await store.remember_destination(1, 9100)
    await lab2.set_timezone(1, "UTC")
    old = await lab2.prepare(1, 21, "Старая подготовка", future, "UTC", now)
    model = AsyncMock()
    model.structured.side_effect = [
        '{"target":"schedule","reason":"явное напоминание","confidence":0.99}',
        json.dumps(
            {
                "action": "add_reminder",
                "arguments": {
                    "text": "сделать перерыв",
                    "remind_at": future.isoformat(),
                },
            }
        ),
    ]
    supervisor = Supervisor(Lab2Agent(model, McpClient(settings), lab2, clock=lambda: now), store)
    assert "заново" in await supervisor.confirm(1, old.id)
    result = await supervisor.respond(
        1, 22, [{"role": "user", "content": f"Напомни {future.isoformat()} сделать перерыв."}], 0.0
    )
    assert result.confirmation_id is not None
    assert "заново" in await supervisor.confirm(2, result.confirmation_id)
    assert await store.pool.fetchval("SELECT count(*) FROM lab2_reminders") == 0
    created = await supervisor.confirm(1, result.confirmation_id)
    repeated = await supervisor.confirm(1, result.confirmation_id)
    assert "№1 создано" in created and "№1 уже было создано" in repeated
    assert await store.pool.fetchval("SELECT count(*) FROM lab2_reminders") == 1
