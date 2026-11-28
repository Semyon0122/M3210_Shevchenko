import logging
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest

from app.llm import ModelClient, ModelError

BASE_URL = "https://llm.example/v1"
API_KEY = "test-api-secret"
MESSAGES = [
    {"role": "system", "content": "Системная инструкция"},
    {"role": "user", "content": "Сообщение пользователя"},
    {"role": "assistant", "content": "Предыдущий ответ"},
    {"role": "user", "content": "Продолжи"},
]


@pytest.fixture
def model_http():
    session = MagicMock(spec=aiohttp.ClientSession)
    response = session.post.return_value.__aenter__.return_value
    response.status = 200
    response.json = AsyncMock()
    return ModelClient(session, BASE_URL + "/", API_KEY, "test-model", 3), session, response


async def test_chat_completion_uses_ordered_messages_and_safe_metrics(model_http, caplog):
    # Arrange
    model, session, response = model_http
    caplog.set_level(logging.INFO, logger="app.llm")
    answer = "  Ответ с отступом\n  "
    response.json.return_value = {
        "choices": [{"message": {"content": answer}}],
        "usage": {"prompt_tokens": 42, "completion_tokens": 5, "provider_detail": API_KEY},
    }

    # Act
    result = await model.complete(MESSAGES, 0.7)

    # Assert
    assert result == answer
    session.post.assert_called_once_with(
        BASE_URL + "/chat/completions",
        headers={"Authorization": "Bearer " + API_KEY},
        json={"model": "test-model", "messages": MESSAGES, "temperature": 0.7},
        timeout=aiohttp.ClientTimeout(total=3),
        allow_redirects=False,
    )
    started, finished = (record.getMessage() for record in caplog.records)
    request_id = started.split("id=", 1)[1].split()[0]
    assert f"id={request_id} model=test-model result=ok temperature=0.7" in finished
    assert "elapsed_ms=" in finished
    assert "tokens={'prompt_tokens': 42, 'completion_tokens': 5}" in finished
    for text in [API_KEY, answer, *(message["content"] for message in MESSAGES)]:
        assert text not in caplog.text


@pytest.mark.parametrize("status", [301, 401, 503])
async def test_http_error_has_safe_message_and_no_body_read(model_http, caplog, status):
    # Arrange
    model, _, response = model_http
    response.status = status
    caplog.set_level(logging.INFO, logger="app.llm")

    # Act
    with pytest.raises(ModelError) as error:
        await model.complete(MESSAGES, 0.3)

    # Assert
    assert str(error.value) == "Сервис модели сейчас недоступен. Попробуй ещё раз позже."
    assert f"result=http_{status}" in caplog.text
    response.json.assert_not_awaited()


@pytest.mark.parametrize(
    ("failure", "message", "outcome"),
    [
        (TimeoutError(API_KEY), "Модель не успела ответить. Попробуй ещё раз.", "timeout"),
        (
            aiohttp.ClientConnectionError(API_KEY),
            "Сервис модели сейчас недоступен. Попробуй ещё раз позже.",
            "unavailable",
        ),
    ],
)
async def test_network_error_has_safe_message(model_http, caplog, failure, message, outcome):
    # Arrange
    model, session, _ = model_http
    session.post.side_effect = failure
    caplog.set_level(logging.INFO, logger="app.llm")

    # Act
    with pytest.raises(ModelError) as error:
        await model.complete(MESSAGES, 1.0)

    # Assert
    assert str(error.value) == message
    assert error.value.__suppress_context__
    assert f"result={outcome}" in caplog.text
    assert API_KEY not in caplog.text


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {},
        {"choices": []},
        {"choices": [{"message": {"content": None}}]},
        {"choices": [{"message": {"content": " \t "}}]},
    ],
)
async def test_missing_model_text_is_rejected(model_http, payload):
    # Arrange
    model, _, response = model_http
    response.json.return_value = payload

    # Act
    with pytest.raises(ModelError) as error:
        await model.complete(MESSAGES, 0.0)

    # Assert
    assert str(error.value) == "Модель не вернула текстовый ответ. Попробуй ещё раз."
