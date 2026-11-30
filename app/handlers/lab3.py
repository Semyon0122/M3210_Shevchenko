"""Private notification settings and trace queries."""

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import aiohttp
from aiogram import BaseMiddleware, F, Router
from aiogram.enums import ChatType
from aiogram.filters import Command, CommandObject
from aiogram.filters.callback_data import CallbackData
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from app.handlers.lab2 import AGENT_UNAVAILABLE, send_reply
from app.lab3.delivery_store import DeliveryStore
from app.lab3.tracing import TraceStore, stage, trace_scope
from app.weather import geocode

LAB3_HELP = (
    "\n/city Город, Страна — выбрать и подтвердить город"
    "\n/briefing_on — включить сводку на 08:00"
    "\n/briefing_off — выключить сводку"
    "\n/notifications — настройки уведомлений"
    "\n/trace last — последняя трасса. /trace UUID — конкретная трасса"
)


class CityButton(CallbackData, prefix="lab3city"):
    choice_id: UUID


class PrivateTraceMiddleware(BaseMiddleware):
    async def __call__(
        self,
        handler: Callable[[Any, dict[str, Any]], Awaitable[Any]],
        event: Any,
        data: dict[str, Any],
    ) -> Any:
        store: DeliveryStore | None = data.get("delivery_store")
        traces: TraceStore | None = data.get("traces")
        message = event.message if isinstance(event, CallbackQuery) else event
        owner = event.from_user if isinstance(event, (Message, CallbackQuery)) else None
        if (
            store is None
            or traces is None
            or not isinstance(message, Message)
            or message.chat.type != ChatType.PRIVATE
            or owner is None
            or owner.is_bot
        ):
            return await handler(event, data)
        if isinstance(event, Message):
            await store.remember_destination(owner.id, message.chat.id)
            head = (message.text or "").lstrip().partition(" ")[0].partition("@")[0]
            if head.casefold() == "/trace":
                return await handler(event, data)
        intent = "confirmation" if isinstance(event, CallbackQuery) else "user_query"
        with trace_scope(owner.id, intent) as trace:
            try:
                with stage("telegram", "update"):
                    return await handler(event, data)
            finally:
                await traces.record(trace)


async def notification_command(
    message: Message,
    command: CommandObject,
    delivery_store: DeliveryStore | None = None,
) -> None:
    if delivery_store is None or message.from_user is None:
        await send_reply(message, AGENT_UNAVAILABLE)
        return
    owner = message.from_user.id
    if command.command == "city":
        await show_city_options(message, owner, command.args or "", delivery_store)
        return
    if command.command == "briefing_on":
        enabled = await delivery_store.set_briefing(owner, True)
        text = (
            "Сводка включена. Она приходит в 08:00 по вашему часовому поясу."
            if enabled
            else "Сначала укажите /timezone и подтвердите город через /city."
        )
    elif command.command == "briefing_off":
        await delivery_store.set_briefing(owner, False)
        text = "Ежедневная сводка отключена."
    else:
        profile = await delivery_store.profile(owner)
        if profile is None:
            text = "Настройки уведомлений ещё не созданы."
        else:
            text = "\n".join(
                (
                    f"Город: {profile.city.label if profile.city else 'не задан'}",
                    f"Часовой пояс: {profile.timezone or 'не задан'}",
                    f"Сводка в 08:00: {'включена' if profile.briefing_enabled else 'отключена'}",
                )
            )
    await send_reply(message, text)


async def show_city_options(
    message: Message, owner_id: int, argument: str, store: DeliveryStore
) -> None:
    query = argument.strip()
    if not 1 <= len(query) <= 100:
        await send_reply(message, "Укажите город и страну: /city Санкт-Петербург, Россия")
        return
    with stage("profile", "geocode") as observation:
        try:
            cities = await geocode(query)
        except (aiohttp.ClientError, OSError, ValueError, TimeoutError):
            observation.fail("geocoding_error")
            await send_reply(message, "Не удалось проверить город. Попробуйте позже.")
            return
    if not cities:
        await send_reply(message, "Город не найден. Проверьте название и страну.")
        return
    if len(cities) > 5:
        await send_reply(message, "Найдено много вариантов. Укажите город, регион и страну.")
        return
    candidates = await store.propose_cities(owner_id, cities, datetime.now(UTC))
    if not candidates:
        await send_reply(message, "Не удалось подготовить выбор города. Повторите команду /city.")
        return
    markup = InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=city.label[:64], callback_data=CityButton(choice_id=identity).pack()
                )
            ]
            for identity, city in candidates
        ]
    )
    places = "\n".join(f"• {city.label}" for _, city in candidates)
    with stage("telegram", "reply"):
        await message.answer(
            f"Подтвердите один вариант в течение пяти минут.\n{places}",
            parse_mode=None,
            reply_markup=markup,
        )


async def confirm_city(
    query: CallbackQuery, callback_data: CityButton, delivery_store: DeliveryStore | None = None
) -> None:
    if delivery_store is None or not isinstance(query.message, Message):
        await query.answer(AGENT_UNAVAILABLE, show_alert=True)
        return
    city = await delivery_store.select_city(
        query.from_user.id, callback_data.choice_id, datetime.now(UTC)
    )
    if city is None:
        await query.answer("Выбор города истёк или уже использован.", show_alert=True)
        return
    await query.answer()
    await send_reply(query.message, f"Город сохранён: {city.label}.")


async def trace_command(
    message: Message, command: CommandObject, traces: TraceStore | None = None
) -> None:
    if traces is None or message.from_user is None:
        await send_reply(message, AGENT_UNAVAILABLE)
        return
    argument = (command.args or "last").strip()
    try:
        identity = None if argument == "last" else UUID(argument)
    except ValueError:
        await send_reply(message, "Используйте /trace last или /trace UUID.")
        return
    await send_reply(message, await traces.describe(message.from_user.id, identity))


def register_lab3_handlers(router: Router) -> None:
    middleware = PrivateTraceMiddleware()
    router.message.outer_middleware(middleware)
    router.callback_query.outer_middleware(middleware)
    router.message.register(
        notification_command, Command("city", "briefing_on", "briefing_off", "notifications")
    )
    router.message.register(trace_command, Command("trace"))
    router.callback_query.register(
        confirm_city, F.message.chat.type == ChatType.PRIVATE, CityButton.filter()
    )
