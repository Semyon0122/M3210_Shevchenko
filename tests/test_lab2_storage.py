import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest
from test_integration import database as database
from test_integration import pytestmark as pytestmark

from app.db import create_pool
from app.dialogs import ChatStore
from app.lab2_store import Lab2Store
from app.mcp_client import McpClient

NOW = datetime(2026, 9, 28, 9, tzinfo=UTC)
WHEN = NOW + timedelta(hours=1)


@pytest.fixture
async def store(database):
    settings, _, _, _ = database
    pool = await create_pool(settings)
    try:
        storage = Lab2Store(pool)
        await storage.init()
        yield storage
    finally:
        await pool.close()


async def test_concurrent_delivery_and_confirmation_write_exactly_once(store):
    requests = await asyncio.gather(
        *(store.prepare(10, 1, "Повторить тему", WHEN, "Europe/Moscow", NOW) for _ in range(7))
    )
    pending = requests[0]
    assert all(item == pending for item in requests)
    assert pending.status == "pending"
    assert pending.expires_at == NOW + timedelta(minutes=5)

    # Повторная доставка сохраняет ранее показанные аргументы и исходный срок.
    assert (
        await store.prepare(10, 1, "Другое дело", WHEN, "UTC", NOW + timedelta(minutes=1))
        == pending
    )
    local_time = WHEN.astimezone(ZoneInfo("Europe/Moscow"))
    results = await asyncio.gather(
        *(store.consume(10, pending.id, pending.text, local_time, NOW) for _ in range(7))
    )
    assert len({result["reminder_id"] for result in results}) == 1
    assert sum(result["created"] for result in results) == 1
    assert all(result["remind_at"] == WHEN.isoformat() for result in results)
    assert all(result["timezone"] == "Europe/Moscow" for result in results)
    assert await store.pool.fetchval("SELECT count(*) FROM lab2_reminders") == 1
    assert (await store.get(10, pending.id)).status == "created"
    assert not await store.cancel(10, pending.id, NOW)
    later = await store.consume(10, pending.id, pending.text, WHEN, WHEN + timedelta(days=1))
    assert later == {**results[0], "created": False}


async def test_owner_arguments_expiry_and_cancellation_are_enforced(store):
    pending = await store.prepare(1, 7, "Проверить работу", WHEN, "UTC", NOW)
    other = await store.prepare(2, 7, pending.text, WHEN, "UTC", NOW)
    assert other.id != pending.id
    assert await store.get(2, pending.id) is None
    assert not await store.cancel(2, pending.id, NOW)
    assert await store.consume(2, pending.id, pending.text, WHEN, NOW) is None
    assert await store.consume(1, uuid4(), pending.text, WHEN, NOW) is None
    assert await store.consume(1, pending.id, "Другой текст", WHEN, NOW) is None
    different_time = WHEN + timedelta(seconds=1)
    assert await store.consume(1, pending.id, pending.text, different_time, NOW) is None
    assert await store.consume(1, pending.id, pending.text, WHEN, pending.expires_at) is None
    assert not await store.cancel(1, pending.id, pending.expires_at)
    assert await store.prepare(1, 7, pending.text, WHEN, "UTC", WHEN) == pending

    assert await store.cancel(2, other.id, NOW)
    assert not await store.cancel(2, other.id, NOW)
    assert (await store.prepare(2, 7, other.text, WHEN, "UTC", NOW)).status == "cancelled"
    assert await store.consume(2, other.id, other.text, WHEN, NOW) is None
    almost_now = NOW + timedelta(seconds=2)
    near = await store.prepare(1, 8, "Скоро", almost_now, "UTC", NOW)
    assert await store.consume(1, near.id, near.text, almost_now, almost_now) is None
    with pytest.raises(ValueError):
        await store.prepare(1, 9, "Уже поздно", NOW, "UTC", NOW)
    assert await store.pool.fetchval("SELECT count(*) FROM lab2_reminders") == 0


async def test_timezone_and_audit_survive_reinit_and_preserve_lab1(store):
    chats = ChatStore(store.pool)
    await chats.init()
    await chats.set_mode(1, "translate")
    assert await store.timezone(1) is None
    await store.set_timezone(1, "UTC")
    await store.set_timezone(1, "Europe/Moscow")
    assert await store.last_audit(1) is None
    summary = {
        "action": "get_schedule",
        "arguments": {"date": "2026-09-28"},
        "validation": "ok",
        "execution": "ok",
        "reason": "Расписание на дату.",
        "elapsed_ms": 4,
    }
    await store.audit(1, **summary, now=NOW)
    await store.audit(1, **{**summary, "action": "clarify"}, now=NOW - timedelta(seconds=5))
    other_app = Lab2Store(store.pool)
    await other_app.init()
    assert await other_app.timezone(1) == "Europe/Moscow"
    assert await other_app.timezone(2) is None
    assert await other_app.last_audit(1) == {**summary, "occurred_at": NOW}
    assert await other_app.last_audit(2) is None
    assert (await chats.state(1)).mode == "translate"


async def test_trusted_stdio_confirmation_binds_owner_and_arguments(database, store):
    settings, _, _, _ = database
    mcp = McpClient(settings)
    assert set(await mcp.discover()) == {
        "get_weather",
        "get_schedule",
        "add_reminder",
        "search_materials",
    }
    assert "schedule://current-week" in mcp.resources
    now = datetime.now(UTC)
    remind_at = (now + timedelta(hours=1)).replace(microsecond=0)
    pending = await store.prepare(11, 123, "проверить отчёт", remind_at, "UTC", now)
    args = {"text": pending.text, "remind_at": remind_at.isoformat()}

    assert (await mcp.call("add_reminder", args, confirmed=(12, pending.id)))[
        "code"
    ] == "unconfirmed"
    assert (
        await mcp.call("add_reminder", {**args, "text": "другой текст"}, confirmed=(11, pending.id))
    )["code"] == "unconfirmed"
    assert await store.pool.fetchval("SELECT count(*) FROM lab2_reminders") == 0

    results = await asyncio.gather(
        *(mcp.call("add_reminder", args, confirmed=(11, pending.id)) for _ in range(2))
    )
    assert all(result["status"] == "ok" for result in results)
    assert len({result["reminder_id"] for result in results}) == 1
    assert sum(result["created"] for result in results) == 1
    assert await store.pool.fetchval("SELECT count(*) FROM lab2_reminders") == 1
