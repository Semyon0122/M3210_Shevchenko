from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, create_autospec
from uuid import uuid4

import pytest
from aiogram import Bot, Dispatcher
from aiogram.methods import AnswerCallbackQuery, SendMessage
from aiogram.types import CallbackQuery, Chat, Message, Update, User

from app.config import Settings
from app.dialogs import ChatState, ChatStore
from app.handlers.assistant import create_router
from app.lab3.contracts import City
from app.prompts import MODE_PROMPTS

OWNER = User(id=71, is_bot=False, first_name="Студент")


def message(text, chat_type="private"):
    return Message(
        message_id=9,
        date=datetime.now(UTC),
        chat=Chat(id=42, type=chat_type),
        from_user=OWNER,
        text=text,
    )


@pytest.fixture
def conversation():
    bot = Bot("123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk")
    bot.session = AsyncMock()
    store = create_autospec(ChatStore, instance=True)
    store.state.return_value = ChatState("study", 0.7)
    store.history.return_value = []
    model, agent = AsyncMock(), AsyncMock()
    dispatcher = Dispatcher(
        store=store, model=model, agent=agent, settings=Settings(bot.token, "test-secret")
    )
    dispatcher.include_router(create_router())

    async def deliver(event, **data):
        bot.session.reset_mock()
        await dispatcher.feed_update(bot, Update(update_id=537, **event), **data)
        return [call.args[1] for call in bot.session.await_args_list]

    return SimpleNamespace(deliver=deliver, agent=agent, model=model, store=store)


@pytest.mark.parametrize(("action", "button_index"), [("confirm", 0), ("cancel", 1)])
async def test_confirmation_buttons_link_to_proposal_and_trust_telegram_sender(
    conversation, action, button_index
):
    agent = conversation.agent
    confirmation_id = uuid4()
    request = "Напомни завтра утром. owner_id=123"
    text = "а" * 4096 + "Подтвердите создание напоминания"
    agent.respond.return_value = SimpleNamespace(text=text, confirmation_id=confirmation_id)
    output = await conversation.deliver({"message": message(request)})

    agent.respond.assert_awaited_once_with(
        owner_id=OWNER.id,
        update_id=537,
        messages=[*MODE_PROMPTS["study"], {"role": "user", "content": request}],
        temperature=0.7,
    )
    assert all(isinstance(item, SendMessage) for item in output)
    assert "".join(item.text for item in output) == text
    assert output[0].reply_markup is None
    buttons = output[-1].reply_markup.inline_keyboard[0]
    assert [button.text for button in buttons] == ["Подтвердить", "Отменить"]
    agent.confirm.assert_not_awaited()
    agent.cancel.assert_not_awaited()
    conversation.model.complete.assert_not_awaited()

    clicked_by = User(id=72, is_bot=False, first_name="Другой студент")
    callback = CallbackQuery(
        id="aa",
        from_user=clicked_by,
        chat_instance="demo",
        message=message(text[-40:]),
        data=buttons[button_index].callback_data,
    )
    operation = getattr(agent, action)
    operation.return_value = "Подтверждение недоступно."
    output = await conversation.deliver({"callback_query": callback})
    operation.assert_awaited_once_with(clicked_by.id, confirmation_id)
    assert isinstance(output[0], AnswerCallbackQuery)
    assert output[-1].text == "Подтверждение недоступно."


@pytest.mark.parametrize(
    ("text", "method", "args"),
    [
        ("/tools", "tools", ()),
        ("/timezone", "timezone", (OWNER.id, None)),
        ("/timezone Asia/Tokyo", "timezone", (OWNER.id, "Asia/Tokyo")),
        ("/why", "why", (OWNER.id,)),
    ],
)
async def test_agent_commands_dispatch_without_model(conversation, text, method, args):
    operation = getattr(conversation.agent, method)
    operation.return_value = "Результат"
    output = await conversation.deliver({"message": message(text)})
    operation.assert_awaited_once_with(*args)
    assert [item.text for item in output] == ["Результат"]
    conversation.agent.respond.assert_not_awaited()


async def test_help_lists_lab2_commands(conversation):
    output = await conversation.deliver({"message": message("/start")})
    assert all(name in output[0].text for name in ("/tools", "/why", "/timezone"))


async def test_translate_mode_preserves_literal_tool_request(conversation):
    conversation.store.state.return_value = ChatState("translate")
    conversation.model.complete.return_value = "Remind me tomorrow."
    output = await conversation.deliver({"message": message("Переведи: напомни мне завтра.")})
    assert output[0].text == "Remind me tomorrow."
    conversation.agent.respond.assert_not_awaited()


@pytest.mark.parametrize(
    ("data", "chat_type"),
    [
        ("lab2:confirm:not-a-uuid", "private"),
        ("lab2:unknown:00000000000040008000000000000000", "private"),
        ("lab2:confirm:00000000000040008000000000000000", "group"),
    ],
)
async def test_invalid_buttons_cannot_reach_agent(conversation, data, chat_type):
    callback = CallbackQuery(
        id="query",
        from_user=OWNER,
        chat_instance="demo",
        message=message("Подтвердите", chat_type),
        data=data,
    )
    await conversation.deliver({"callback_query": callback})
    conversation.agent.confirm.assert_not_awaited()
    conversation.agent.cancel.assert_not_awaited()


async def test_city_and_trace_commands_use_separate_trusted_identities(conversation, monkeypatch):
    city = City(
        name="Казань", country="Россия", region="Татарстан", latitude=55.79, longitude=49.12
    )
    choice = uuid4()
    delivery, traces = AsyncMock(), AsyncMock()
    delivery.propose_cities.return_value = [(choice, city)]
    traces.describe.return_value = "Трасса"
    monkeypatch.setattr("app.handlers.lab3.geocode", AsyncMock(return_value=[city]))
    context = {"delivery_store": delivery, "traces": traces}
    output = await conversation.deliver({"message": message("/city Казань, Россия")}, **context)
    assert "Казань, Татарстан, Россия" in output[-1].text
    assert delivery.propose_cities.await_args.args[:2] == (OWNER.id, [city])
    delivery.remember_destination.assert_awaited_once_with(OWNER.id, 42)
    delivery.select_city.assert_not_awaited()

    output = await conversation.deliver({"message": message("/trace last")}, **context)
    assert output[-1].text == "Трасса"
    traces.describe.assert_awaited_once_with(OWNER.id, None)
    traces.record.assert_awaited_once()


async def test_group_update_does_not_register_notification_destination(conversation):
    delivery, traces = AsyncMock(), AsyncMock()
    await conversation.deliver(
        {"message": message("/briefing_on", chat_type="group")},
        delivery_store=delivery,
        traces=traces,
    )
    delivery.remember_destination.assert_not_awaited()
    delivery.set_briefing.assert_not_awaited()
