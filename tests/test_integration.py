"""RUN_INTEGRATION=1 python -m pytest -m integration -v.

Тест создаёт собственные контейнер и volume; пользовательскую БД не использует.
"""

import asyncio
import json
import os
import secrets
import socket
import time
from dataclasses import replace

import asyncpg
import pytest

from app.config import Settings
from app.db import create_pool
from app.dialogs import ChatState, ChatStore
from app.health import HealthState, health_result
from scripts.common import CommandError, run_command

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUN_INTEGRATION") != "1",
        reason="Включите RUN_INTEGRATION=1 для Docker-тестов",
    ),
]


@pytest.fixture
def database():
    name = "itmo-test-" + secrets.token_hex(6)
    volume = name + "-data"
    password = secrets.token_urlsafe(24)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    def docker(*args):
        return run_command(["docker", *args], label="Интеграционный Docker-тест", timeout=180)

    def wait_until_ready():
        deadline = time.monotonic() + 60
        while True:
            try:
                docker("exec", name, "pg_isready", "-h", "127.0.0.1", "-U", "bot", "-d", "bot")
                return
            except CommandError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)

    docker("info")
    docker("volume", "create", volume)
    try:
        docker(
            "run",
            "-d",
            "--name",
            name,
            "-p",
            f"127.0.0.1:{port}:5432",
            "-e",
            "POSTGRES_DB=bot",
            "-e",
            "POSTGRES_USER=bot",
            "-e",
            f"POSTGRES_PASSWORD={password}",
            "--mount",
            f"type=volume,source={volume},target=/var/lib/postgresql/data",
            "postgres:16-bookworm",
        )
        info = json.loads(docker("inspect", name))[0]
        assert int(info["NetworkSettings"]["Ports"]["5432/tcp"][0]["HostPort"]) == port
        wait_until_ready()
        yield (
            Settings(
                bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk",
                postgres_password=password,
                postgres_port=port,
            ),
            docker,
            wait_until_ready,
            name,
        )
    finally:
        try:
            docker("rm", "-f", name)
        finally:
            docker("volume", "rm", volume)


async def test_real_db_password_restart_health_and_persistence(database):
    # Arrange
    settings, docker, wait_until_ready, name = database
    pool = await create_pool(settings)
    task = asyncio.create_task(asyncio.Event().wait())
    state = HealthState(pool=pool, initialized=True, polling_task=task)
    try:
        await pool.execute("CREATE TABLE integration_probe (value text NOT NULL)")
        await pool.execute("INSERT INTO integration_probe VALUES ($1)", "Сохранилось 👋")
        # Act / Assert: реальное подключение и ошибка пароля.
        assert (await health_result(state))[0] == 200
        with pytest.raises(asyncpg.InvalidPasswordError):
            await create_pool(replace(settings, postgres_password="wrong-password"))
        # Act / Assert: потеря соединения и сохранность данных после запуска.
        await asyncio.to_thread(docker, "stop", name)
        assert (await health_result(state))[0] == 503
        await asyncio.to_thread(docker, "start", name)
        await asyncio.to_thread(wait_until_ready)
        for _ in range(60):
            if (await health_result(state))[0] == 200:
                break
            await asyncio.sleep(1)
        assert (await health_result(state))[0] == 200
        assert await pool.fetchval("SELECT value FROM integration_probe") == "Сохранилось 👋"
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await pool.close()


async def test_chat_history_and_settings_persist_and_are_isolated(database):
    # Arrange
    settings, _, _, _ = database
    pool = await create_pool(settings)
    try:
        store = ChatStore(pool)
        await store.init()
        await store.set_mode(100, "translate")
        await store.set_temperature(100, 0.7)
        first = await store.save_message(100, "user", "Переведи слово «кот».")
        await store.save_message(100, "assistant", "Cat", reply_to=first)
        await store.save_message(100, "user", "Запрос завершился ошибкой")
        second = await store.save_message(100, "user", "А слово «собака»?")
        await store.save_message(100, "assistant", "Dog", reply_to=second)
        other = await store.save_message(200, "user", "Что такое Python?")
        await store.save_message(200, "assistant", "Язык программирования", reply_to=other)
    finally:
        await pool.close()

    # Act / Assert: a new application instance sees persisted settings and complete turns.
    pool = await create_pool(settings)
    try:
        store = ChatStore(pool)
        await store.init()
        assert await store.state(100) == ChatState(mode="translate", temperature=0.7)
        assert await store.state(200) == ChatState()
        newest = [
            {"role": "user", "content": "А слово «собака»?"},
            {"role": "assistant", "content": "Dog"},
        ]
        assert await store.history(100, 3) == newest
        assert await store.history(100, 10) == [
            {"role": "user", "content": "Переведи слово «кот»."},
            {"role": "assistant", "content": "Cat"},
            *newest,
        ]
        other_history = [
            {"role": "user", "content": "Что такое Python?"},
            {"role": "assistant", "content": "Язык программирования"},
        ]
        assert await store.history(200, 10) == other_history

        # Act / Assert: reset keeps settings, switching mode keeps temperature.
        await store.reset(100)
        assert await store.history(100, 10) == []
        assert await store.state(100) == ChatState(mode="translate", temperature=0.7)
        pending = await store.save_message(100, "user", "Снова переведи текст.")
        await store.save_message(100, "assistant", "Translated text", reply_to=pending)
        await store.set_mode(100, "study")
        assert await store.history(100, 10) == []
        assert await store.state(100) == ChatState(mode="study", temperature=0.7)
        assert await store.history(200, 10) == other_history
    finally:
        await pool.close()


async def test_quiz_context_uses_completed_turns_of_current_chat(database):
    settings, _, _, _ = database
    pool = await create_pool(settings)
    try:
        store = ChatStore(pool)
        await store.init()
        await store.set_mode(100, "quiz")
        await store.save_message(100, "user", "Неотвеченная тема")
        assert await store.quiz_context(100) is None
        topic = await store.save_message(100, "user", "Списки Python")
        await store.save_message(100, "assistant", "Как добавить элемент?", reply_to=topic)
        answer = await store.save_message(100, "user", "append")
        await store.save_message(100, "assistant", "Верно! А как удалить?", reply_to=answer)
        await store.save_message(100, "user", "Неотвеченная попытка")
        await store.set_mode(200, "quiz")
        other = await store.save_message(200, "user", "SQL")
        await store.save_message(200, "assistant", "Для чего нужен JOIN?", reply_to=other)
    finally:
        await pool.close()

    pool = await create_pool(settings)
    try:
        store = ChatStore(pool)
        assert await store.quiz_context(100) == ("Списки Python", "Верно! А как удалить?")
        await store.reset(100)
        assert await store.quiz_context(100) is None
        assert await store.quiz_context(200) == ("SQL", "Для чего нужен JOIN?")
        await store.set_mode(200, "study")
        assert await store.quiz_context(200) is None
    finally:
        await pool.close()
