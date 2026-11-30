import asyncio
from dataclasses import dataclass
from weakref import WeakValueDictionary

import asyncpg


@dataclass(frozen=True)
class ChatState:
    mode: str = "study"
    temperature: float = 0.3


class ContextLimitError(ValueError):
    """The instructions and current message exceed the request budget."""


def build_messages(
    instructions: list[dict[str, str]],
    history: list[dict[str, str]],
    prompt: str,
    max_chars: int,
) -> list[dict[str, str]]:
    chars = sum(len(message["content"]) for message in instructions) + len(prompt)
    if chars > max_chars:
        raise ContextLimitError

    start = len(history)
    for end in range(len(history), 1, -2):
        user, assistant = history[end - 2 : end]
        chars += len(user["content"]) + len(assistant["content"])
        if chars > max_chars:
            break
        start = end - 2
    return [*instructions, *history[start:], {"role": "user", "content": prompt}]


class ChatStore:
    def __init__(self, pool: asyncpg.Pool):
        self.pool = pool
        self._locks: WeakValueDictionary[int, asyncio.Lock] = WeakValueDictionary()

    def lock(self, chat_id: int) -> asyncio.Lock:
        """Serialize turns and commands for one chat within the polling process."""
        lock = self._locks.get(chat_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[chat_id] = lock
        return lock

    async def init(self) -> None:
        await self.pool.execute(
            """
            CREATE TABLE IF NOT EXISTS lab1_chat_state (
                chat_id bigint PRIMARY KEY,
                mode text NOT NULL DEFAULT 'study',
                temperature double precision NOT NULL DEFAULT 0.3
                    CHECK (temperature IN (0.0, 0.3, 0.7, 1.0))
            );
            CREATE TABLE IF NOT EXISTS lab1_messages (
                chat_id bigint NOT NULL,
                id bigint GENERATED ALWAYS AS IDENTITY,
                role text NOT NULL,
                content text NOT NULL,
                reply_to bigint,
                PRIMARY KEY (chat_id, id),
                UNIQUE (chat_id, reply_to),
                FOREIGN KEY (chat_id, reply_to) REFERENCES lab1_messages (chat_id, id)
                    ON DELETE CASCADE,
                CHECK ((role = 'user' AND reply_to IS NULL)
                    OR (role = 'assistant' AND reply_to IS NOT NULL))
            );
            """
        )

    async def state(self, chat_id: int) -> ChatState:
        row = await self.pool.fetchrow(
            "SELECT mode, temperature FROM lab1_chat_state WHERE chat_id = $1", chat_id
        )
        return ChatState(row["mode"], row["temperature"]) if row else ChatState()

    async def history(self, chat_id: int, max_messages: int) -> list[dict[str, str]]:
        rows = await self.pool.fetch(
            """
            SELECT request.content AS user_content, response.content AS assistant_content
            FROM lab1_messages AS response
            JOIN lab1_messages AS request ON request.chat_id = response.chat_id
                AND request.id = response.reply_to AND request.role = 'user'
            WHERE response.chat_id = $1 AND response.role = 'assistant'
            ORDER BY request.id DESC
            LIMIT $2
            """,
            chat_id,
            max_messages // 2,
        )
        messages = []
        for row in reversed(rows):
            messages.extend(
                (
                    {"role": "user", "content": row["user_content"]},
                    {"role": "assistant", "content": row["assistant_content"]},
                )
            )
        return messages

    async def quiz_context(self, chat_id: int) -> tuple[str, str] | None:
        """Return the first answered topic and the latest quiz reply for this chat."""
        row = await self.pool.fetchrow(
            """
            SELECT request.content AS topic, (
                SELECT content FROM lab1_messages
                WHERE chat_id = $1 AND role = 'assistant'
                ORDER BY id DESC LIMIT 1
            ) AS last_reply
            FROM lab1_messages AS reply
            JOIN lab1_messages AS request ON request.chat_id = reply.chat_id
                AND request.id = reply.reply_to AND request.role = 'user'
            WHERE reply.chat_id = $1 AND reply.role = 'assistant'
            ORDER BY request.id LIMIT 1
            """,
            chat_id,
        )
        return (row["topic"], row["last_reply"]) if row else None

    async def save_message(
        self, chat_id: int, role: str, content: str, *, reply_to: int | None = None
    ) -> int:
        return await self.pool.fetchval(
            """
            INSERT INTO lab1_messages (chat_id, role, content, reply_to)
            VALUES ($1, $2, $3, $4)
            RETURNING id
            """,
            chat_id,
            role,
            content,
            reply_to,
        )

    async def set_mode(self, chat_id: int, mode: str) -> None:
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.execute(
                """
                INSERT INTO lab1_chat_state (chat_id, mode) VALUES ($1, $2)
                ON CONFLICT (chat_id) DO UPDATE SET mode = EXCLUDED.mode
                """,
                chat_id,
                mode,
            )
            await connection.execute("DELETE FROM lab1_messages WHERE chat_id = $1", chat_id)

    async def set_temperature(self, chat_id: int, temperature: float) -> None:
        await self.pool.execute(
            """
            INSERT INTO lab1_chat_state (chat_id, temperature) VALUES ($1, $2)
            ON CONFLICT (chat_id) DO UPDATE SET temperature = EXCLUDED.temperature
            """,
            chat_id,
            temperature,
        )

    async def reset(self, chat_id: int) -> None:
        await self.pool.execute("DELETE FROM lab1_messages WHERE chat_id = $1", chat_id)
