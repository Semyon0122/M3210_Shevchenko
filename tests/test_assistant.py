from dataclasses import dataclass, replace
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, call, create_autospec

import pytest
from aiogram import Bot, Dispatcher
from aiogram.methods import SendMessage
from aiogram.types import Chat, Message, PhotoSize, Update, User

from app.config import Settings
from app.dialogs import ChatState, ChatStore
from app.handlers.assistant import create_router
from app.llm import ModelClient, ModelError
from app.prompts import MODE_PROMPTS


@dataclass
class ChatHarness:
    bot: Bot
    dispatcher: Dispatcher
    store: MagicMock
    model: MagicMock
    settings: Settings

    async def send(self, text: str | None, chat_id: int = 42, chat_type: str = "private"):
        self.bot.session.reset_mock()
        message = Message(
            message_id=1,
            date=datetime.now(UTC),
            chat=Chat(id=chat_id, type=chat_type),
            from_user=User(id=chat_id, is_bot=False, first_name="Студент"),
            text=text,
            photo=[PhotoSize(file_id="a", file_unique_id="b", width=1, height=1)]
            if text is None
            else None,
        )
        await self.dispatcher.feed_update(
            self.bot,
            Update(update_id=1, message=message),
            store=self.store,
            model=self.model,
            settings=self.settings,
        )
        return [
            args[1].text
            for args, _ in self.bot.session.call_args_list
            if isinstance(args[1], SendMessage)
        ]


@pytest.fixture
def chat():
    token = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk"
    bot = Bot(token)
    bot.session = AsyncMock()
    dispatcher = Dispatcher()
    dispatcher.include_router(create_router())
    store = create_autospec(ChatStore, instance=True)
    store.state.return_value = ChatState()
    store.history.return_value = []
    store.quiz_context.return_value = None
    store.save_message.return_value = 10
    model = create_autospec(ModelClient, instance=True)
    model.name = "test-model"
    model.complete.return_value = "Ответ модели."
    return ChatHarness(bot, dispatcher, store, model, Settings(token, "test-password"))


async def test_message_passes_current_mode_history_and_temperature(chat):
    # Arrange
    chat.store.state.return_value = ChatState("translate", 1.0)
    history = [
        {"role": "user", "content": "Переводи на французский."},
        {"role": "assistant", "content": "Договорились."},
    ]
    chat.store.history.return_value = history

    # Act
    replies = await chat.send("Добрый день")

    # Assert
    chat.model.complete.assert_awaited_once_with(
        [*MODE_PROMPTS["translate"], *history, {"role": "user", "content": "Добрый день"}],
        1.0,
    )
    assert chat.store.save_message.await_args_list == [
        call(42, "user", "Добрый день"),
        call(42, "assistant", "Ответ модели.", reply_to=10),
    ]
    assert replies == ["Ответ модели."]


async def test_start_lists_available_commands(chat):
    # Act
    replies = await chat.send("/start")

    # Assert
    assert len(replies) == 1
    for command in ("/study", "/translate", "/quiz", "/settings", "/reset"):
        assert command in replies[0]
    chat.model.complete.assert_not_awaited()


@pytest.mark.parametrize("mode", ["study", "translate"])
async def test_mode_command_updates_store_without_model_call(chat, mode):
    # Act
    replies = await chat.send(f"/{mode}", chat_id=17)

    # Assert
    assert replies == [f"Режим /{mode} включён. История очищена."]
    chat.store.set_mode.assert_awaited_once_with(17, mode)
    chat.model.complete.assert_not_awaited()


async def test_quiz_without_topic_invites_user_to_choose_one(chat):
    replies = await chat.send("/quiz", chat_id=17)

    chat.store.set_mode.assert_awaited_once_with(17, "quiz")
    assert "тему" in " ".join(replies).lower()
    chat.model.complete.assert_not_awaited()


@pytest.mark.parametrize("inline_topic", [True, False])
async def test_quiz_uses_topic_and_asks_one_question(chat, inline_topic):
    topic = "Сортировка вставками"
    first = "Как меняется отсортированная часть массива?"
    second = "Какова сложность алгоритма?"
    chat.model.complete.return_value = f"{first}\n{second}\nОтвет: за один шаг."
    chat.store.state.return_value = ChatState("quiz", 0.3)

    if inline_topic:
        replies = await chat.send(f"/quiz {topic}")
    else:
        await chat.send("/quiz")
        replies = await chat.send(topic)

    chat.store.set_mode.assert_awaited_once_with(42, "quiz")
    chat.model.complete.assert_awaited_once()
    model_input = "\n".join(m["content"] for m in chat.model.complete.await_args.args[0])
    assert topic in model_input
    assert f"/quiz {topic}" not in model_input
    visible = "\n".join(replies)
    assert first in visible
    assert second not in visible
    assert "Ответ: за один шаг" not in visible
    chat.store.save_message.assert_any_await(42, "user", topic)


async def test_quiz_supplies_question_if_model_only_invites_questions(chat):
    topic = "Поиск в ширину"
    chat.store.state.return_value = ChatState("quiz", 0.3)
    chat.model.complete.return_value = "Задавайте вопросы!"

    replies = await chat.send(topic)

    visible = "\n".join(replies)
    assert topic.casefold() in visible.casefold()
    assert visible.count("?") == 1
    assert "Задавайте вопросы!" not in visible


async def test_quiz_grades_answer_against_previous_question_and_continues(chat):
    topic = "Алгоритмы на графах"
    previous = "Какая структура данных нужна для поиска в ширину?"
    answer = "Очередь"
    following = "Как пометить посещённую вершину?"
    chat.store.state.return_value = ChatState("quiz", 0.3)
    chat.store.quiz_context.return_value = (topic, previous)
    chat.model.complete.side_effect = ["ВЕРНО. Всё правильно.", following]

    replies = await chat.send(answer)

    assert chat.model.complete.await_count == 2
    grading = chat.model.complete.await_args_list[0].args[0]
    model_input = "\n".join(m["content"] for m in grading)
    for text in (topic, previous, answer):
        assert text in model_input
    visible = "\n".join(replies)
    assert "Всё правильно." in visible
    assert following in visible


async def test_quiz_partial_answer_gets_hint_and_same_question(chat):
    question = "В каком порядке стек отдаёт элементы?"
    chat.store.state.return_value = ChatState("quiz", 0.3)
    chat.store.quiz_context.return_value = ("Стек", question)
    chat.model.complete.return_value = "ПОВТОРИ. Подумай о порядке."

    replies = await chat.send("По одному")

    chat.model.complete.assert_awaited_once()
    visible = "\n".join(replies)
    assert "Подумай о порядке." in visible
    assert question in visible


async def test_reset_targets_calling_chat(chat):
    # Act
    replies = await chat.send("/reset", chat_id=17)

    # Assert
    assert replies == ["История очищена. Режим и температура сохранены."]
    chat.store.reset.assert_awaited_once_with(17)
    chat.store.set_mode.assert_not_awaited()
    chat.store.set_temperature.assert_not_awaited()
    chat.model.complete.assert_not_awaited()


async def test_settings_displays_mode_model_and_temperature(chat):
    # Act
    replies = await chat.send("/settings")

    # Assert
    assert replies == [
        "Режим: /study\nМодель: test-model\nТемпература: 0.3\n\n"
        "Чтобы изменить её, отправьте /settings 0.7. Доступны 0.0, 0.3, 0.7 и 1.0."
    ]
    chat.model.complete.assert_not_awaited()


@pytest.mark.parametrize("temperature", ["0.0", "0.3", "0.7", "1.0"])
async def test_settings_accepts_allowed_temperature(chat, temperature):
    # Act
    replies = await chat.send(f"/settings {temperature}", chat_id=17)

    # Assert
    assert replies == [f"Температура установлена на {temperature}."]
    chat.store.set_temperature.assert_awaited_once_with(17, float(temperature))
    chat.model.complete.assert_not_awaited()


async def test_settings_rejects_invalid_temperature(chat):
    # Act
    replies = await chat.send("/settings 0.9")

    # Assert
    assert replies == ["Допустимые значения: 0.0, 0.3, 0.7 и 1.0. Пример: /settings 0.7"]
    chat.store.set_temperature.assert_not_awaited()
    chat.model.complete.assert_not_awaited()


@pytest.mark.parametrize("error", [ModelError("secret prompt"), None])
async def test_invalid_model_reply_is_safe_and_does_not_save_assistant(chat, error):
    # Arrange
    chat.model.complete.side_effect = error
    chat.model.complete.return_value = "  "

    # Act
    replies = await chat.send("Запрос")

    # Assert
    assert replies == ["Не удалось получить ответ от модели. Попробуйте ещё раз позже."]
    chat.store.save_message.assert_awaited_once_with(42, "user", "Запрос")


async def test_long_reply_is_sent_in_order_without_losing_text(chat):
    # Arrange
    reply = "Начало\n" + "абв 🎉 " * 1500 + "\nКонец"
    chat.model.complete.return_value = reply

    # Act
    replies = await chat.send("Длинный ответ")

    # Assert
    assert len(replies) > 1
    assert all(0 < len(chunk) <= 4096 for chunk in replies)
    assert "".join(replies) == reply
    chat.store.save_message.assert_awaited_with(42, "assistant", reply, reply_to=10)


async def test_oversized_request_is_recorded_without_calling_model(chat):
    # Arrange
    chat.settings = replace(chat.settings, history_max_chars=1000)
    prompt = "Слишком длинное сообщение. " * 50

    # Act
    replies = await chat.send(prompt)

    # Assert
    assert replies == [
        "Запрос не помещается в контекст модели. Сократите сообщение и отправьте снова."
    ]
    chat.store.save_message.assert_awaited_once_with(42, "user", prompt)
    chat.model.complete.assert_not_awaited()


@pytest.mark.parametrize(("text", "chat_type"), [("Вопрос", "group"), (None, "private")])
async def test_only_private_text_reaches_model(chat, text, chat_type):
    # Act
    replies = await chat.send(text, chat_type=chat_type)

    # Assert
    assert replies == []
    chat.model.complete.assert_not_awaited()
    chat.store.state.assert_not_awaited()
