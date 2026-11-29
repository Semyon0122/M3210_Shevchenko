"""Команды агента и кнопки подтверждения для личного чата."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal
from uuid import UUID

from aiogram import F, Router
from aiogram.enums import ChatType
from aiogram.filters import Command, CommandObject
from aiogram.filters.callback_data import CallbackData
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from app.lab3.tracing import stage

if TYPE_CHECKING:
    from app.agent import Lab2Agent

TELEGRAM_TEXT_LIMIT = 4096
AGENT_HELP = (
    "\n\nВ режиме /study также можно спросить про погоду, расписание или попросить напоминание."
    "\n/tools — доступные действия"
    "\n/timezone Europe/Moscow — задать часовой пояс; /timezone — посмотреть текущий"
    "\n/why — как агент обработал последний запрос"
)
AGENT_UNAVAILABLE = "Агент сейчас недоступен. Попробуйте позже."


class ReminderAction(CallbackData, prefix="lab2"):
    action: Literal["confirm", "cancel"]
    confirmation_id: UUID


async def send_reply(message: Message, text: str, confirmation_id: UUID | None = None) -> None:
    markup = None
    if confirmation_id is not None:
        markup = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text="Подтвердить",
                        callback_data=ReminderAction(
                            action="confirm", confirmation_id=confirmation_id
                        ).pack(),
                    ),
                    InlineKeyboardButton(
                        text="Отменить",
                        callback_data=ReminderAction(
                            action="cancel", confirmation_id=confirmation_id
                        ).pack(),
                    ),
                ]
            ]
        )
    for start in range(0, len(text), TELEGRAM_TEXT_LIMIT):
        end = start + TELEGRAM_TEXT_LIMIT
        with stage("telegram", "reply"):
            await message.answer(
                text[start:end], parse_mode=None, reply_markup=markup if end >= len(text) else None
            )


async def agent_command(
    message: Message, command: CommandObject, agent: Lab2Agent | None = None
) -> None:
    if agent is None or message.from_user is None:
        await message.answer(AGENT_UNAVAILABLE)
        return
    owner_id = message.from_user.id
    if command.command == "tools":
        reply = await agent.tools()
    elif command.command == "why":
        reply = await agent.why(owner_id)
    else:
        reply = await agent.timezone(owner_id, (command.args or "").strip() or None)
    await send_reply(message, reply)


async def reminder_callback(
    query: CallbackQuery, callback_data: ReminderAction, agent: Lab2Agent | None = None
) -> None:
    if agent is None or not isinstance(query.message, Message):
        await query.answer(AGENT_UNAVAILABLE, show_alert=True)
        return
    await query.answer()
    owner_id = query.from_user.id
    if callback_data.action == "confirm":
        reply = await agent.confirm(owner_id, callback_data.confirmation_id)
    else:
        reply = await agent.cancel(owner_id, callback_data.confirmation_id)
    await send_reply(query.message, reply)


def register_agent_handlers(router: Router) -> None:
    router.message.register(agent_command, Command("tools", "why", "timezone"))
    router.callback_query.register(
        reminder_callback, F.message.chat.type == ChatType.PRIVATE, ReminderAction.filter()
    )
