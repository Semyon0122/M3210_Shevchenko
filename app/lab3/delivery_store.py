"""Durable notification settings, event preparation and lease-based delivery."""

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Literal
from uuid import UUID, uuid4

import asyncpg

from app.lab3.contracts import City

MAX_ATTEMPTS = 3
LEASE_TIME = timedelta(seconds=60)
CITY_CONFIRMATION_TIME = timedelta(minutes=5)
BRIEFING_GRACE = timedelta(hours=1)
Kind = Literal["daily_briefing", "reminder_delivery"]
DeliveryStatus = Literal["sent", "retry", "failed", "missed", "cancelled"]


@dataclass(frozen=True)
class Profile:
    owner_id: int
    destination_chat_id: int
    timezone: str | None
    city: City | None
    briefing_enabled: bool


@dataclass(frozen=True)
class DeliveryJob:
    id: UUID
    owner_id: int
    kind: Kind
    scheduled_at: datetime
    deadline: datetime
    local_date: date | None
    reminder_id: int | None
    attempts: int
    lease_id: UUID


@dataclass(frozen=True)
class Reminder:
    text: str
    remind_at: datetime
    timezone: str


def _profile(row: asyncpg.Record) -> Profile:
    return Profile(
        owner_id=row["owner_id"],
        destination_chat_id=row["destination_chat_id"],
        timezone=row["timezone"],
        city=City.model_validate_json(row["city"]) if row["city"] else None,
        briefing_enabled=row["briefing_enabled"],
    )


class DeliveryStore:
    def __init__(self, pool: asyncpg.Pool):
        self.pool = pool

    async def init(self) -> None:
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.execute("SELECT pg_advisory_xact_lock(3210, 32)")
            await connection.execute(
                """
                CREATE TABLE IF NOT EXISTS lab3_profiles (
                    owner_id bigint PRIMARY KEY CHECK (owner_id > 0),
                    destination_chat_id bigint NOT NULL CHECK (destination_chat_id > 0),
                    city jsonb,
                    briefing_enabled boolean NOT NULL DEFAULT false
                );
                CREATE TABLE IF NOT EXISTS lab3_city_choices (
                    id uuid PRIMARY KEY,
                    owner_id bigint NOT NULL REFERENCES lab3_profiles(owner_id),
                    city jsonb NOT NULL,
                    expires_at timestamptz NOT NULL
                );
                CREATE INDEX IF NOT EXISTS lab3_city_choice_owner ON lab3_city_choices (owner_id);
                CREATE TABLE IF NOT EXISTS lab3_outbox (
                    id uuid PRIMARY KEY,
                    owner_id bigint NOT NULL,
                    kind text NOT NULL CHECK (kind IN ('daily_briefing', 'reminder_delivery')),
                    local_date date,
                    reminder_id bigint UNIQUE REFERENCES lab2_reminders(id),
                    scheduled_at timestamptz NOT NULL,
                    deadline timestamptz NOT NULL,
                    next_attempt_at timestamptz NOT NULL,
                    state text NOT NULL DEFAULT 'pending'
                      CHECK (state IN ('pending','sending','retry','sent',
                                       'failed','missed','cancelled')),
                    attempts integer NOT NULL DEFAULT 0 CHECK (attempts BETWEEN 0 AND 3),
                    lease_id uuid,
                    lease_until timestamptz,
                    sent_at timestamptz,
                    error_code text,
                    UNIQUE (owner_id, kind, local_date),
                    CHECK (
                        (kind = 'daily_briefing' AND local_date IS NOT NULL AND reminder_id IS NULL)
                        OR (kind = 'reminder_delivery' AND local_date IS NULL
                            AND reminder_id IS NOT NULL)
                    )
                );
                CREATE INDEX IF NOT EXISTS lab3_outbox_due ON lab3_outbox (next_attempt_at)
                    WHERE state IN ('pending', 'retry', 'sending');
                CREATE INDEX IF NOT EXISTS lab3_reminder_owner_time
                    ON lab2_confirmations (owner_id, remind_at) WHERE status = 'created';
                """
            )

    async def remember_destination(self, owner_id: int, chat_id: int) -> None:
        await self.pool.execute(
            """
            INSERT INTO lab3_profiles (owner_id, destination_chat_id) VALUES ($1, $2)
            ON CONFLICT (owner_id) DO UPDATE SET destination_chat_id = EXCLUDED.destination_chat_id
            WHERE lab3_profiles.destination_chat_id <> EXCLUDED.destination_chat_id
            """,
            owner_id,
            chat_id,
        )

    async def profile(self, owner_id: int) -> Profile | None:
        row = await self.pool.fetchrow(
            """
            SELECT p.owner_id, p.destination_chat_id, p.city, p.briefing_enabled, t.timezone
            FROM lab3_profiles p LEFT JOIN lab2_timezones t USING (owner_id)
            WHERE p.owner_id = $1
            """,
            owner_id,
        )
        return _profile(row) if row else None

    async def propose_cities(
        self, owner_id: int, cities: list[City], now: datetime
    ) -> list[tuple[UUID, City]]:
        proposals = [(uuid4(), city) for city in cities]
        async with self.pool.acquire() as connection, connection.transaction():
            owner = await connection.fetchval(
                "SELECT owner_id FROM lab3_profiles WHERE owner_id = $1 FOR UPDATE", owner_id
            )
            if owner is None:
                return []
            await connection.execute("DELETE FROM lab3_city_choices WHERE owner_id = $1", owner_id)
            await connection.executemany(
                "INSERT INTO lab3_city_choices VALUES ($1, $2, $3::jsonb, $4)",
                [
                    (identity, owner_id, city.model_dump_json(), now + CITY_CONFIRMATION_TIME)
                    for identity, city in proposals
                ],
            )
        return proposals

    async def select_city(self, owner_id: int, choice_id: UUID, now: datetime) -> City | None:
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.fetchval(
                "SELECT owner_id FROM lab3_profiles WHERE owner_id = $1 FOR UPDATE", owner_id
            )
            raw = await connection.fetchval(
                """
                SELECT city FROM lab3_city_choices
                WHERE id = $1 AND owner_id = $2 AND expires_at > $3
                """,
                choice_id,
                owner_id,
                now,
            )
            if raw is None:
                return None
            city = City.model_validate_json(raw)
            await connection.execute(
                "UPDATE lab3_profiles SET city = $2::jsonb WHERE owner_id = $1", owner_id, raw
            )
            await connection.execute("DELETE FROM lab3_city_choices WHERE owner_id = $1", owner_id)
            return city

    async def set_briefing(self, owner_id: int, enabled: bool) -> bool:
        return bool(
            await self.pool.fetchval(
                """
            UPDATE lab3_profiles p SET briefing_enabled = $2
            WHERE p.owner_id = $1 AND (NOT $2 OR (
                p.city IS NOT NULL AND EXISTS (
                    SELECT 1 FROM lab2_timezones t WHERE t.owner_id = p.owner_id
                )
            )) RETURNING true
            """,
                owner_id,
                enabled,
            )
        )

    async def briefing_profiles(self) -> list[Profile]:
        rows = await self.pool.fetch(
            """
            SELECT p.owner_id, p.destination_chat_id, p.city, p.briefing_enabled, t.timezone
            FROM lab3_profiles p JOIN lab2_timezones t USING (owner_id)
            WHERE p.briefing_enabled AND p.city IS NOT NULL
            """
        )
        return [_profile(row) for row in rows]

    async def enqueue_briefing(
        self, owner_id: int, day: date, scheduled_at: datetime, now: datetime
    ) -> None:
        deadline = scheduled_at + BRIEFING_GRACE
        if not scheduled_at <= now <= deadline:
            return
        await self.pool.execute(
            """
            INSERT INTO lab3_outbox (
                id, owner_id, kind, local_date, scheduled_at, deadline, next_attempt_at
            )
            SELECT $1, p.owner_id, 'daily_briefing', $3, $4, $5, $6
            FROM lab3_profiles p JOIN lab2_timezones t USING (owner_id)
            WHERE p.owner_id = $2 AND p.briefing_enabled AND p.city IS NOT NULL
            ON CONFLICT (owner_id, kind, local_date) DO NOTHING
            """,
            uuid4(),
            owner_id,
            day,
            scheduled_at,
            deadline,
            now,
        )

    async def enqueue_reminders(self, now: datetime) -> None:
        await self.pool.execute(
            """
            INSERT INTO lab3_outbox (
                id, owner_id, kind, reminder_id, scheduled_at, deadline,
                next_attempt_at, state, error_code
            )
            SELECT gen_random_uuid(), c.owner_id, 'reminder_delivery', r.id, c.remind_at,
                   c.remind_at + interval '15 minutes', $1,
                   CASE WHEN c.remind_at + interval '15 minutes' < $1
                        THEN 'missed' ELSE 'pending' END,
                   CASE WHEN c.remind_at + interval '15 minutes' < $1 THEN 'expired' END
            FROM lab2_reminders r JOIN lab2_confirmations c ON c.id = r.confirmation_id
            WHERE c.status = 'created' AND c.remind_at <= $1
                AND NOT EXISTS (SELECT 1 FROM lab3_outbox WHERE reminder_id = r.id)
            ORDER BY c.remind_at, r.id LIMIT 200
            ON CONFLICT (reminder_id) DO NOTHING
            """,
            now,
        )

    async def expire(self, now: datetime) -> None:
        await self.pool.execute(
            """
            UPDATE lab3_outbox SET
                state = CASE WHEN deadline < $1 THEN 'missed' ELSE 'failed' END,
                error_code = CASE WHEN deadline < $1 THEN 'expired' ELSE 'attempts_exhausted' END,
                lease_id = NULL, lease_until = NULL
            WHERE (state IN ('pending', 'retry') OR (state = 'sending' AND lease_until <= $1))
                AND (deadline < $1 OR attempts >= $2)
            """,
            now,
            MAX_ATTEMPTS,
        )

    async def claim(self, now: datetime) -> DeliveryJob | None:
        row = await self.pool.fetchrow(
            """
            WITH candidate AS (
                SELECT id FROM lab3_outbox
                WHERE scheduled_at <= $1 AND next_attempt_at <= $1 AND deadline >= $1
                    AND attempts < $4
                    AND (state IN ('pending','retry') OR (state = 'sending' AND lease_until <= $1))
                    AND EXISTS (
                        SELECT 1 FROM lab3_profiles p WHERE p.owner_id = lab3_outbox.owner_id
                    )
                ORDER BY deadline, next_attempt_at, id
                LIMIT 1 FOR UPDATE SKIP LOCKED
            )
            UPDATE lab3_outbox outbox SET
                state='sending', attempts=outbox.attempts+1, lease_id=$2, lease_until=$3
            FROM candidate WHERE outbox.id = candidate.id
            RETURNING outbox.id, owner_id, kind, scheduled_at, deadline, local_date,
                      reminder_id, attempts, lease_id
            """,
            now,
            uuid4(),
            now + LEASE_TIME,
            MAX_ATTEMPTS,
        )
        return DeliveryJob(**row) if row else None

    async def has_lease(self, job: DeliveryJob, now: datetime) -> bool:
        return bool(
            await self.pool.fetchval(
                """
            SELECT true FROM lab3_outbox
            WHERE id = $1 AND lease_id = $2 AND state = 'sending' AND lease_until > $3
            """,
                job.id,
                job.lease_id,
                now,
            )
        )

    async def finish(
        self,
        job: DeliveryJob,
        status: DeliveryStatus,
        now: datetime,
        *,
        error_code: str | None = None,
        retry_at: datetime | None = None,
    ) -> bool:
        return bool(
            await self.pool.fetchval(
                """
            UPDATE lab3_outbox SET state = $3, sent_at = $4::timestamptz,
                error_code = $5, next_attempt_at = coalesce($6, next_attempt_at),
                lease_id = NULL, lease_until = NULL
            WHERE id = $1 AND lease_id = $2 AND state = 'sending' RETURNING true
            """,
                job.id,
                job.lease_id,
                status,
                now if status == "sent" else None,
                error_code,
                retry_at,
            )
        )

    async def reminder(self, owner_id: int, reminder_id: int) -> Reminder | None:
        row = await self.pool.fetchrow(
            """
            SELECT c.text, c.remind_at, c.timezone
            FROM lab2_reminders r JOIN lab2_confirmations c ON c.id = r.confirmation_id
            WHERE c.owner_id = $1 AND r.id = $2 AND c.status = 'created'
            """,
            owner_id,
            reminder_id,
        )
        return Reminder(**row) if row else None

    async def reminders_between(
        self, owner_id: int, start: datetime, end: datetime
    ) -> list[Reminder]:
        rows = await self.pool.fetch(
            """
            SELECT c.text, c.remind_at, c.timezone
            FROM lab2_reminders r JOIN lab2_confirmations c ON c.id = r.confirmation_id
            WHERE c.owner_id = $1 AND c.status = 'created'
                AND c.remind_at >= $2 AND c.remind_at < $3
            ORDER BY c.remind_at, r.id LIMIT 20
            """,
            owner_id,
            start,
            end,
        )
        return [Reminder(**row) for row in rows]
