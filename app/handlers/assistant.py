"""Telegram-команды и обработка запросов к ассистенту."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import TYPE_CHECKING

from aiogram import Bot, F, Router
from aiogram.enums import ChatAction, ChatType, MessageEntityType
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandObject
from aiogram.types import Message, Update

from app.config import Settings
from app.dialogs import ChatStore, ContextLimitError, build_messages
from app.handlers.lab2 import AGENT_HELP, register_agent_handlers, send_reply
from app.handlers.lab3 import LAB3_HELP, register_lab3_handlers
from app.llm import ModelClient, ModelError
from app.prompts import MODE_PROMPTS
from app.quiz import quiz_reply

if TYPE_CHECKING:
    from app.agent import Lab2Agent
    from app.lab3.delivery_store import DeliveryStore
    from app.lab3.supervisor import Supervisor

TEMPERATURES = {"0.0": 0.0, "0.3": 0.3, "0.7": 0.7, "1.0": 1.0}
HELP_TEXT = (
    "Я учебный AI-ассистент. Напишите вопрос, чтобы начать.\n\n"
    "/study — объяснения по программированию\n"
    "/translate — перевод на указанный язык\n"
    "/quiz — викторина. Например, /quiz Списки в Python\n"
    "/settings — режим, модель и температура\n"
    "/settings 0.7 — установить температуру\n"
    "/reset — очистить историю"
)
MODEL_ERROR_TEXT = "Не удалось получить ответ от модели. Попробуйте ещё раз позже."
CONTEXT_ERROR_TEXT = (
    "Запрос не помещается в контекст модели. Сократите сообщение и отправьте снова."
)


async def show_help(
    message: Message,
    agent: Lab2Agent | Supervisor | None = None,
    delivery_store: DeliveryStore | None = None,
) -> None:
    text = HELP_TEXT + (AGENT_HELP if agent is not None else "")
    await message.answer(text + (LAB3_HELP if delivery_store is not None else ""), parse_mode=None)


async def switch_mode(
    message: Message,
    command: CommandObject,
    store: ChatStore,
    bot: Bot,
    model: ModelClient,
    settings: Settings,
) -> None:
    chat_id = message.chat.id
    mode = command.command
    async with store.lock(chat_id):
        await store.set_mode(chat_id, mode)
        notice = f"Режим /{mode} включён. История очищена."
        topic = (command.args or "").strip()
        if mode == "quiz" and not topic:
            notice += (
                "\nНазовите тему викторины, например «Списки в Python». Я задам первый вопрос."
            )
        await message.answer(notice, parse_mode=None)
        if mode == "quiz" and topic:
            await answer_prompt(message, topic, bot, store, model, settings)


async def show_or_set_temperature(
    message: Message, command: CommandObject, store: ChatStore, model: ModelClient
) -> None:
    argument = (command.args or "").strip()
    chat_id = message.chat.id
    if argument and argument not in TEMPERATURES:
        await message.answer(
            "Допустимые значения: 0.0, 0.3, 0.7 и 1.0. Пример: /settings 0.7",
            parse_mode=None,
        )
        return
    async with store.lock(chat_id):
        if argument:
            await store.set_temperature(chat_id, TEMPERATURES[argument])
            await message.answer(f"Температура установлена на {argument}.", parse_mode=None)
            return
        state = await store.state(chat_id)
        await message.answer(
            f"Режим: /{state.mode}\n"
            f"Модель: {model.name}\n"
            f"Температура: {state.temperature:.1f}\n\n"
            "Чтобы изменить её, отправьте /settings 0.7. "
            "Доступны 0.0, 0.3, 0.7 и 1.0.",
            parse_mode=None,
        )


async def reset_history(message: Message, store: ChatStore) -> None:
    chat_id = message.chat.id
    async with store.lock(chat_id):
        await store.reset(chat_id)
        await message.answer("История очищена. Режим и температура сохранены.", parse_mode=None)


async def show_typing(bot: Bot, chat_id: int) -> None:
    await asyncio.sleep(0.5)
    with suppress(TelegramAPIError):
        while True:
            await bot.send_chat_action(chat_id, ChatAction.TYPING, request_timeout=3)
            await asyncio.sleep(4)


async def answer_text(
    message: Message,
    bot: Bot,
    store: ChatStore,
    model: ModelClient,
    settings: Settings,
    event_update: Update | None = None,
    agent: Lab2Agent | Supervisor | None = None,
) -> None:
    prompt = message.text
    if not prompt or not prompt.strip():
        return
    chat_id = message.chat.id
    async with store.lock(chat_id):
        await answer_prompt(message, prompt, bot, store, model, settings, event_update, agent)


async def answer_prompt(
    message: Message,
    prompt: str,
    bot: Bot,
    store: ChatStore,
    model: ModelClient,
    settings: Settings,
    event_update: Update | None = None,
    agent: Lab2Agent | Supervisor | None = None,
) -> None:
    chat_id = message.chat.id
    state = await store.state(chat_id)
    user_message_id = await store.save_message(chat_id, "user", prompt)
    confirmation_id = None
    typing = asyncio.create_task(show_typing(bot, chat_id))
    try:
        if state.mode == "quiz":
            reply = await quiz_reply(
                model,
                await store.quiz_context(chat_id),
                prompt,
                state.temperature,
                settings.history_max_chars,
            )
        else:
            history = await store.history(chat_id, settings.history_max_messages)
            messages = build_messages(
                MODE_PROMPTS[state.mode], history, prompt, settings.history_max_chars
            )
            if (
                state.mode == "study"
                and agent is not None
                and message.from_user is not None
                and event_update is not None
            ):
                result = await agent.respond(
                    owner_id=message.from_user.id,
                    update_id=event_update.update_id,
                    messages=messages,
                    temperature=state.temperature,
                )
                reply, confirmation_id = result.text, result.confirmation_id
            else:
                reply = await model.complete(messages, state.temperature)
    except ContextLimitError:
        await message.answer(CONTEXT_ERROR_TEXT, parse_mode=None)
        return
    except ModelError:
        reply = ""
    finally:
        typing.cancel()
        await asyncio.gather(typing, return_exceptions=True)
    if not reply.strip():
        await message.answer(MODEL_ERROR_TEXT, parse_mode=None)
        return
    await store.save_message(chat_id, "assistant", reply, reply_to=user_message_id)
    await send_reply(message, reply, confirmation_id)


def create_router() -> Router:
    router = Router(name="assistant")
    router.message.filter(F.chat.type == ChatType.PRIVATE, F.text)
    router.message.register(show_help, Command("start"))
    router.message.register(switch_mode, Command(*MODE_PROMPTS))
    router.message.register(show_or_set_temperature, Command("settings"))
    router.message.register(reset_history, Command("reset"))
    register_agent_handlers(router)
    register_lab3_handlers(router)
    router.message.register(
        show_help,
        F.entities[0].type == MessageEntityType.BOT_COMMAND,
        F.entities[0].offset == 0,
    )
    router.message.register(answer_text)
    return router
