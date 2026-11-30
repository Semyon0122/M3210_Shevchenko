"""Постоянные настройки пользователя, подтверждения напоминаний и аудит ЛР2."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import asyncpg

CONFIRMATION_TTL = timedelta(minutes=5)


@dataclass(frozen=True)
class Prepared:
    id: UUID
    owner_id: int
    text: str
    remind_at: datetime
    timezone: str
    expires_at: datetime
    status: str


def _utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("Нужно время с явным часовым поясом.")
    return value.astimezone(UTC)


class Lab2Store:
    def __init__(self, pool: asyncpg.Pool):
        self.pool = pool

    async def init(self) -> None:
        async with self.pool.acquire() as connection, connection.transaction():
            # Бот и MCP-сервер могут впервые подключиться к одной БД одновременно.
            await connection.execute("SELECT pg_advisory_xact_lock(3210, 2)")
            await connection.execute(
                """
                CREATE TABLE IF NOT EXISTS lab2_timezones (
                    owner_id bigint PRIMARY KEY,
                    timezone text NOT NULL
                );
                CREATE TABLE IF NOT EXISTS lab2_confirmations (
                    id uuid PRIMARY KEY,
                    owner_id bigint NOT NULL,
                    update_id bigint NOT NULL,
                    text text NOT NULL CHECK (length(text) BETWEEN 1 AND 500),
                    remind_at timestamptz NOT NULL,
                    timezone text NOT NULL,
                    expires_at timestamptz NOT NULL,
                    status text NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending', 'created', 'cancelled')),
                    UNIQUE (owner_id, update_id)
                );
                CREATE TABLE IF NOT EXISTS lab2_reminders (
                    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    confirmation_id uuid NOT NULL UNIQUE REFERENCES lab2_confirmations(id),
                    created_at timestamptz NOT NULL
                );
                ALTER TABLE lab2_confirmations
                    ADD COLUMN IF NOT EXISTS origin text NOT NULL DEFAULT 'lab2';
                CREATE TABLE IF NOT EXISTS lab2_audit (
                    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    owner_id bigint NOT NULL,
                    occurred_at timestamptz NOT NULL,
                    action text NOT NULL,
                    arguments jsonb NOT NULL,
                    validation text NOT NULL,
                    execution text NOT NULL,
                    reason text NOT NULL,
                    elapsed_ms integer NOT NULL CHECK (elapsed_ms >= 0)
                );
                CREATE INDEX IF NOT EXISTS lab2_audit_by_owner
                    ON lab2_audit (owner_id, occurred_at DESC, id DESC);
                """
            )

    async def timezone(self, owner_id: int) -> str | None:
        return await self.pool.fetchval(
            "SELECT timezone FROM lab2_timezones WHERE owner_id = $1", owner_id
        )

    async def set_timezone(self, owner_id: int, timezone: str) -> None:
        ZoneInfo(timezone)
        await self.pool.execute(
            """
            INSERT INTO lab2_timezones (owner_id, timezone) VALUES ($1, $2)
            ON CONFLICT (owner_id) DO UPDATE SET timezone = EXCLUDED.timezone
            """,
            owner_id,
            timezone,
        )

    async def prepare(
        self,
        owner_id: int,
        update_id: int,
        text: str,
        remind_at: datetime,
        timezone: str,
        now: datetime,
        *,
        origin: str = "lab2",
    ) -> Prepared:
        if not text.strip() or len(text) > 500:
            raise ValueError("Нужен текст напоминания длиной от 1 до 500 символов.")
        now = _utc(now)
        remind_at = _utc(remind_at)
        async with self.pool.acquire() as connection, connection.transaction():
            if remind_at > now:
                await connection.execute(
                    """
                    INSERT INTO lab2_confirmations
                        (id, owner_id, update_id, text, remind_at, timezone, expires_at, origin)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                    ON CONFLICT (owner_id, update_id) DO NOTHING
                    """,
                    uuid4(),
                    owner_id,
                    update_id,
                    text,
                    remind_at,
                    timezone,
                    now + CONFIRMATION_TTL,
                    origin,
                )
            # Также возвращаем исходную операцию при поздней повторной доставке update.
            row = await connection.fetchrow(
                """
                SELECT id, owner_id, text, remind_at, timezone, expires_at, status
                FROM lab2_confirmations WHERE owner_id = $1 AND update_id = $2
                """,
                owner_id,
                update_id,
            )
            if row is None:
                raise ValueError("Время напоминания должно быть в будущем.")
            return Prepared(**row)

    async def eligible_for_lab3(self, owner_id: int, confirmation_id: UUID) -> bool:
        return bool(
            await self.pool.fetchval(
                """
            SELECT true FROM lab2_confirmations WHERE owner_id=$1 AND id=$2
                AND (origin='lab3_schedule' OR status='created')
            """,
                owner_id,
                confirmation_id,
            )
        )

    async def get(self, owner_id: int, confirmation_id: UUID) -> Prepared | None:
        row = await self.pool.fetchrow(
            """
            SELECT id, owner_id, text, remind_at, timezone, expires_at, status
            FROM lab2_confirmations WHERE owner_id = $1 AND id = $2
            """,
            owner_id,
            confirmation_id,
        )
        return Prepared(**row) if row else None

    async def cancel(self, owner_id: int, confirmation_id: UUID, now: datetime) -> bool:
        return bool(
            await self.pool.fetchval(
                """
                UPDATE lab2_confirmations SET status = 'cancelled'
                WHERE owner_id = $1 AND id = $2 AND status = 'pending'
                    AND expires_at > $3 AND remind_at > $3
                RETURNING true
                """,
                owner_id,
                confirmation_id,
                _utc(now),
            )
        )

    async def consume(
        self, owner_id: int, confirmation_id: UUID, text: str, remind_at: datetime, now: datetime
    ) -> dict | None:
        now = _utc(now)
        remind_at = _utc(remind_at)
        async with self.pool.acquire() as connection, connection.transaction():
            row = await connection.fetchrow(
                """
                SELECT status, expires_at, timezone FROM lab2_confirmations
                WHERE owner_id = $1 AND id = $2 AND text = $3 AND remind_at = $4
                FOR UPDATE
                """,
                owner_id,
                confirmation_id,
                text,
                remind_at,
            )
            if row is None or row["status"] == "cancelled":
                return None
            created = row["status"] == "pending"
            if created:
                if now >= row["expires_at"] or now >= remind_at:
                    return None
                reminder_id = await connection.fetchval(
                    """
                    INSERT INTO lab2_reminders (confirmation_id, created_at) VALUES ($1, $2)
                    RETURNING id
                    """,
                    confirmation_id,
                    now,
                )
                await connection.execute(
                    "UPDATE lab2_confirmations SET status = 'created' WHERE id = $1",
                    confirmation_id,
                )
            else:
                reminder_id = await connection.fetchval(
                    "SELECT id FROM lab2_reminders WHERE confirmation_id = $1", confirmation_id
                )
            return {
                "reminder_id": reminder_id,
                "remind_at": remind_at.isoformat(),
                "timezone": row["timezone"],
                "created": created,
            }

    async def audit(
        self,
        owner_id: int,
        *,
        action: str,
        arguments: dict,
        validation: str,
        execution: str,
        reason: str,
        elapsed_ms: int,
        now: datetime,
    ) -> None:
        """Сохраняет краткое резюме решения, подготовленное приложением для /why."""
        await self.pool.execute(
            """
            INSERT INTO lab2_audit (owner_id, action, arguments, validation, execution,
                                    reason, elapsed_ms, occurred_at)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            """,
            owner_id,
            action,
            json.dumps(arguments, ensure_ascii=False),
            validation,
            execution,
            reason,
            elapsed_ms,
            _utc(now),
        )

    async def last_audit(self, owner_id: int) -> dict | None:
        row = await self.pool.fetchrow(
            """
            SELECT action, arguments, validation, execution, reason, elapsed_ms, occurred_at
            FROM lab2_audit WHERE owner_id = $1
            ORDER BY occurred_at DESC, id DESC LIMIT 1
            """,
            owner_id,
        )
        return {**row, "arguments": json.loads(row["arguments"])} if row else None
