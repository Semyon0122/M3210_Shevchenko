"""Асинхронный клиент OpenAI-совместимого Chat Completions API."""

import logging
from time import perf_counter
from uuid import uuid4

import aiohttp

from app.lab3.tracing import Span, stage

logger = logging.getLogger(__name__)


class ModelError(Exception):
    """Ошибка обращения к модели с безопасным сообщением для пользователя."""


class ModelClient:
    def __init__(
        self,
        session: aiohttp.ClientSession,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float,
    ) -> None:
        self._session = session
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._timeout = aiohttp.ClientTimeout(total=timeout)
        self.name = model

    async def complete(self, messages: list[dict[str, str]], temperature: float) -> str:
        reply = await self._request(messages, temperature)
        return reply["content"]

    async def structured(
        self, messages: list[dict[str, str]], temperature: float, schema: dict
    ) -> str:
        reply = await self._request(
            messages,
            temperature,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "agent_result", "schema": schema, "strict": True},
            },
        )
        return reply["content"]

    async def with_tools(
        self, messages: list[dict[str, str]], temperature: float, tools: list[dict]
    ) -> dict:
        return await self._request(messages, temperature, tools=tools)

    async def _request(self, messages: list[dict[str, str]], temperature: float, **options) -> dict:
        with stage("llm", "completion", model=self.name) as observation:
            return await self._exchange(messages, temperature, observation, **options)

    async def _exchange(
        self, messages: list[dict[str, str]], temperature: float, observation: Span, **options
    ) -> dict:
        request_id = uuid4().hex
        start = perf_counter()
        outcome = "interrupted"
        usage = {}
        logger.info("Запрос LLM начат: id=%s model=%s", request_id, self.name)
        try:
            async with self._session.post(
                self._url,
                headers=self._headers,
                json={
                    "model": self.name,
                    "messages": messages,
                    "temperature": temperature,
                    **options,
                },
                timeout=self._timeout,
                allow_redirects=False,
            ) as response:
                if not 200 <= response.status < 300:
                    outcome = f"http_{response.status}"
                    raise ModelError("Сервис модели сейчас недоступен. Попробуй ещё раз позже.")
                payload = await response.json()

            message = payload["choices"][0]["message"]
            content = message.get("content") if isinstance(message, dict) else None
            tool_calls = isinstance(message, dict) and message.get("tool_calls")
            if not (isinstance(content, str) and content.strip()) and not (
                "tools" in options and isinstance(tool_calls, list) and tool_calls
            ):
                raise ValueError("Отсутствует текст ответа")
            usage = _token_usage(payload.get("usage"))
            outcome = "ok"
            return message
        except TimeoutError:
            outcome = "timeout"
            raise ModelError("Модель не успела ответить. Попробуй ещё раз.") from None
        except (aiohttp.ContentTypeError, ValueError, KeyError, IndexError, TypeError):
            outcome = "invalid_response"
            raise ModelError("Модель не вернула текстовый ответ. Попробуй ещё раз.") from None
        except aiohttp.ClientError:
            outcome = "unavailable"
            raise ModelError("Сервис модели сейчас недоступен. Попробуй ещё раз позже.") from None
        finally:
            observation.input_tokens = usage.get("prompt_tokens")
            observation.output_tokens = usage.get("completion_tokens")
            if outcome != "ok":
                observation.fail(outcome)
            logger.info(
                "Запрос LLM завершён: id=%s model=%s result=%s temperature=%s elapsed_ms=%.0f "
                "tokens=%s",
                request_id,
                self.name,
                outcome,
                temperature,
                (perf_counter() - start) * 1000,
                usage,
            )


def _token_usage(usage: object) -> dict[str, int]:
    if not isinstance(usage, dict):
        return {}
    result = {}
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        count = usage.get(name)
        if type(count) is int and count >= 0:
            result[name] = count
    return result
