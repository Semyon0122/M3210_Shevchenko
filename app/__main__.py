import argparse
import asyncio
import logging
from functools import partial

from aiogram import Dispatcher
from aiohttp import ClientSession

from app.agent import Lab2Agent
from app.config import ConfigError, Settings
from app.db import create_pool
from app.dialogs import ChatStore
from app.handlers.assistant import create_router
from app.health import HealthState, start_health_server
from app.lab2_store import Lab2Store
from app.lab3.delivery_store import DeliveryStore
from app.lab3.notifications import NotificationWorker, telegram_send
from app.lab3.supervisor import Supervisor
from app.lab3.tracing import TraceStore
from app.llm import ModelClient
from app.logging_setup import configure_logging
from app.mcp_client import McpClient
from app.telegram import create_bot

logger = logging.getLogger("app")


async def run(settings: Settings) -> None:
    state = HealthState()
    bot = create_bot(settings)
    runner = None
    try:
        state.pool = await create_pool(settings)
        logger.info("PostgreSQL подключён: SELECT 1 выполнен.")
        # Начальная проверка токена и маршрута через прокси ограничена по времени.
        async with asyncio.timeout(30):
            me = await bot.get_me()
            webhook = await bot.get_webhook_info()
        if webhook.url:
            raise ConfigError(
                "У бота установлен webhook. Удалите его перед запуском polling "
                "или используйте отдельного учебного бота."
            )
        logger.info("Telegram доступен. Бот @%s запускает polling.", me.username)
        store = ChatStore(state.pool)
        await store.init()
        lab2_store = Lab2Store(state.pool)
        await lab2_store.init()
        delivery_store = DeliveryStore(state.pool)
        await delivery_store.init()
        traces = TraceStore(state.pool)
        await traces.init()
        await traces.prune()
        mcp = McpClient(settings)
        await mcp.discover()
        dispatcher = Dispatcher()
        dispatcher.include_router(create_router())
        runner = await start_health_server(state, settings.health_port)
        async with ClientSession() as session:
            model = ModelClient(
                session,
                settings.llm_base_url,
                settings.llm_api_key,
                settings.llm_model,
                settings.llm_timeout,
            )
            agent_model = model
            if settings.lab2_model and settings.lab2_model != settings.llm_model:
                agent_model = ModelClient(
                    session,
                    settings.llm_base_url,
                    settings.llm_api_key,
                    settings.lab2_model,
                    settings.llm_timeout,
                )
            legacy = Lab2Agent(
                agent_model,
                mcp,
                lab2_store,
                chat_model=model,
                routing_mode=settings.lab2_routing_mode,
                schedule_zone=settings.lab2_schedule_timezone,
            )
            agent = Supervisor(legacy, delivery_store)
            worker = NotificationWorker(
                delivery_store,
                traces,
                agent.schedule,
                agent.knowledge,
                agent.lifestyle,
                partial(telegram_send, bot),
            )
            state.polling_task = asyncio.create_task(
                dispatcher.start_polling(
                    bot,
                    db=state.pool,
                    store=store,
                    model=model,
                    agent=agent,
                    delivery_store=delivery_store,
                    traces=traces,
                    settings=settings,
                    allowed_updates=dispatcher.resolve_used_update_types(),
                    close_bot_session=False,
                )
            )
            state.initialized = True
            worker_task = asyncio.create_task(worker.run())
            try:
                await state.polling_task
            finally:
                worker_task.cancel()
                await asyncio.gather(worker_task, return_exceptions=True)
    finally:
        state.initialized = False
        if state.polling_task and not state.polling_task.done():
            state.polling_task.cancel()
            await asyncio.gather(state.polling_task, return_exceptions=True)
        if runner:
            await runner.cleanup()
        await bot.session.close()
        if state.pool:
            try:
                async with asyncio.timeout(10):
                    await state.pool.close()
            except TimeoutError:
                state.pool.terminate()


def main() -> int:
    parser = argparse.ArgumentParser(description="AI-ассистент студента в Telegram")
    parser.add_argument("--env-file", default=".env")
    args = parser.parse_args()
    try:
        settings = Settings.load(args.env_file)
        settings.require_llm()
    except ConfigError as exc:
        print(str(exc))
        return 1
    configure_logging(settings)
    try:
        asyncio.run(run(settings))
    except KeyboardInterrupt:
        logger.info("Бот остановлен.")
    except Exception:
        logger.exception("Не удалось запустить бот. Проверьте БД, токен и прокси.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
