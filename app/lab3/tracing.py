"""Trace metadata without messages, arguments, prompts or tool payloads."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID, uuid4

import asyncpg

logger = logging.getLogger(__name__)


@dataclass
class Span:
    span_id: UUID
    parent_span_id: UUID | None
    component: str
    operation: str
    started_at: datetime
    tool_name: str | None = None
    model_name: str | None = None
    finished_at: datetime | None = None
    status: str = "ok"
    error_code: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None

    def fail(self, code: str) -> None:
        self.status = "error"
        self.error_code = code


@dataclass
class Trace:
    actor_id: int
    intent: str
    trace_id: UUID = field(default_factory=uuid4)
    request_id: UUID = field(default_factory=uuid4)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    spans: list[Span] = field(default_factory=list)
    route_confidence: float | None = None


active_trace: ContextVar[Trace | None] = ContextVar("lab3_trace", default=None)
active_span: ContextVar[UUID | None] = ContextVar("lab3_span", default=None)


@contextmanager
def trace_scope(actor_id: int, intent: str) -> Iterator[Trace]:
    trace = Trace(actor_id=actor_id, intent=intent)
    token = active_trace.set(trace)
    parent_token = active_span.set(None)
    try:
        yield trace
    finally:
        active_span.reset(parent_token)
        active_trace.reset(token)


@contextmanager
def stage(
    component: str,
    operation: str,
    *,
    tool: str | None = None,
    model: str | None = None,
) -> Iterator[Span]:
    current = active_trace.get()
    span = Span(uuid4(), active_span.get(), component, operation, datetime.now(UTC), tool, model)
    if current is not None:
        current.spans.append(span)
    token = active_span.set(span.span_id)
    try:
        yield span
    except BaseException as exc:
        if span.status == "ok":
            span.fail(type(exc).__name__)
        raise
    finally:
        span.finished_at = datetime.now(UTC)
        active_span.reset(token)


class TraceStore:
    def __init__(self, pool: asyncpg.Pool):
        self.pool = pool

    async def init(self) -> None:
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.execute("SELECT pg_advisory_xact_lock(3210, 31)")
            await connection.execute(
                """
                CREATE TABLE IF NOT EXISTS lab3_traces (
                    trace_id uuid PRIMARY KEY,
                    request_id uuid NOT NULL,
                    actor_id bigint NOT NULL,
                    intent text NOT NULL,
                    created_at timestamptz NOT NULL
                );
                CREATE INDEX IF NOT EXISTS lab3_traces_owner_time
                    ON lab3_traces (actor_id, created_at DESC);
                CREATE TABLE IF NOT EXISTS lab3_spans (
                    trace_id uuid NOT NULL REFERENCES lab3_traces(trace_id) ON DELETE CASCADE,
                    span_id uuid PRIMARY KEY,
                    parent_span_id uuid,
                    component text NOT NULL,
                    operation text NOT NULL,
                    started_at timestamptz NOT NULL,
                    finished_at timestamptz NOT NULL,
                    status text NOT NULL,
                    tool_name text,
                    model_name text,
                    input_tokens integer,
                    output_tokens integer,
                    error_code text
                );
                CREATE INDEX IF NOT EXISTS lab3_spans_trace ON lab3_spans (trace_id, started_at);
                """
            )

    async def save(self, trace: Trace) -> None:
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.execute(
                """
                INSERT INTO lab3_traces (trace_id, request_id, actor_id, intent, created_at)
                VALUES ($1, $2, $3, $4, $5)
                """,
                trace.trace_id,
                trace.request_id,
                trace.actor_id,
                trace.intent,
                trace.created_at,
            )
            await connection.executemany(
                """
                INSERT INTO lab3_spans (
                    trace_id, span_id, parent_span_id, component, operation,
                    started_at, finished_at, status, tool_name, model_name,
                    input_tokens, output_tokens, error_code
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
                """,
                [
                    (
                        trace.trace_id,
                        item.span_id,
                        item.parent_span_id,
                        item.component,
                        item.operation,
                        item.started_at,
                        item.finished_at,
                        item.status,
                        item.tool_name,
                        item.model_name,
                        item.input_tokens,
                        item.output_tokens,
                        item.error_code,
                    )
                    for item in trace.spans
                    if item.finished_at is not None
                ],
            )

    async def record(self, trace: Trace) -> None:
        try:
            await self.save(trace)
        except (asyncpg.PostgresError, OSError, TimeoutError):
            logger.warning("Не удалось сохранить трассу %s", trace.trace_id)

    async def prune(self) -> None:
        await self.pool.execute(
            "DELETE FROM lab3_traces WHERE created_at < now() - interval '30 days'"
        )

    async def describe(self, actor_id: int, trace_id: UUID | None = None) -> str:
        trace = await self.pool.fetchrow(
            """
            SELECT trace_id, intent FROM lab3_traces
            WHERE actor_id = $1 AND ($2::uuid IS NULL OR trace_id = $2)
            ORDER BY created_at DESC, trace_id DESC LIMIT 1
            """,
            actor_id,
            trace_id,
        )
        if trace is None:
            return "Трасса не найдена."
        records = await self.pool.fetch(
            """
            SELECT component, operation, started_at, finished_at, status, tool_name,
                   input_tokens, output_tokens, error_code
            FROM lab3_spans WHERE trace_id = $1 ORDER BY started_at, span_id
            """,
            trace["trace_id"],
        )
        lines = [f"Трасса {trace['trace_id']} · {trace['intent']}"]
        for item in records:
            elapsed = round((item["finished_at"] - item["started_at"]).total_seconds() * 1000)
            tool = f" · {item['tool_name']}" if item["tool_name"] else ""
            problem = f" · {item['error_code']}" if item["error_code"] else ""
            tokens = (
                f" · токены {item['input_tokens']}/{item['output_tokens']}"
                if item["input_tokens"] is not None and item["output_tokens"] is not None
                else ""
            )
            lines.append(
                f"{item['component']}.{item['operation']}{tool} · {elapsed} мс · "
                f"{item['status']}{problem}{tokens}"
            )
        return "\n".join(lines)
