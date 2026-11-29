"""Discovery and calls to the private stdio MCP server."""

import asyncio
import json
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from uuid import UUID

from jsonschema import Draft202012Validator
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from pydantic import AnyUrl

from app.config import Settings
from app.lab3.contracts import City

logger = logging.getLogger(__name__)
WEEK_RESOURCE = "schedule://current-week"


class ToolError(Exception):
    """The server or the requested capability could not be used."""


class McpClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.tools: dict[str, types.Tool] = {}
        self.resources: tuple[str, ...] = ()
        self._discovery = asyncio.Lock()

    @asynccontextmanager
    async def _connect(
        self, trusted_env: dict[str, str] | None = None
    ) -> AsyncIterator[ClientSession]:
        env = {"LAB2_SCHEDULE_TIMEZONE": self.settings.lab2_schedule_timezone}
        if self.settings.lab2_schedule_file:
            env["LAB2_SCHEDULE_FILE"] = self.settings.lab2_schedule_file
        env.update(trusted_env or {})
        parameters = StdioServerParameters(
            command=sys.executable, args=["-m", "app.mcp_server"], env=env
        )
        async with (
            stdio_client(parameters) as (read, write),
            ClientSession(read, write, read_timeout_seconds=timedelta(seconds=20)) as session,
        ):
            await session.initialize()
            yield session

    async def discover(self, *, refresh: bool = False) -> dict[str, types.Tool]:
        async with self._discovery:
            if self.tools and not refresh:
                return self.tools
            try:
                async with self._connect() as session:
                    listed = await session.list_tools()
                    resources = await session.list_resources()
                self.tools = {tool.name: tool for tool in listed.tools if tool.outputSchema}
                self.resources = tuple(str(item.uri) for item in resources.resources)
                if WEEK_RESOURCE not in self.resources:
                    logger.warning("MCP: ресурс расписания отсутствует")
                logger.info("MCP: обнаружено инструментов %s", len(self.tools))
            except Exception as exc:
                self.tools = {}
                self.resources = ()
                logger.warning("MCP: сбой инициализации или обнаружения (%s)", type(exc).__name__)
            return self.tools

    async def call(
        self,
        name: str,
        arguments: dict,
        *,
        confirmed: tuple[int, UUID] | None = None,
        location: City | None = None,
    ) -> dict:
        tool = self.tools.get(name)
        if tool is None:
            raise ToolError("Действие через MCP недоступно.")
        is_write = name == "add_reminder"
        read_only = bool(tool.annotations and tool.annotations.readOnlyHint)
        if (is_write != (confirmed is not None)) or (not is_write and not read_only):
            raise ToolError("Действие через MCP недоступно.")
        if not Draft202012Validator(tool.inputSchema).is_valid(arguments):
            raise ToolError("Аргументы не соответствуют схеме инструмента.")
        trusted = {}
        if confirmed:
            owner, confirmation = confirmed
            trusted = {
                "LAB2_CONFIRMATION_ID": str(confirmation),
                "LAB2_OWNER_ID": str(owner),
                "LAB2_DB_HOST": self.settings.postgres_host,
                "LAB2_DB_PORT": str(self.settings.postgres_port),
                "LAB2_DB_NAME": self.settings.postgres_db,
                "LAB2_DB_USER": self.settings.postgres_user,
                "LAB2_DB_PASSWORD": self.settings.postgres_password,
            }
        if location is not None:
            if name != "get_weather" or arguments.get("city") != location.name:
                raise ToolError(
                    "Доверенное местоположение относится только к прогнозу этого города."
                )
            trusted["LAB3_VERIFIED_WEATHER"] = location.model_dump_json()
        try:
            async with self._connect(trusted) as session:
                result = await session.call_tool(name, arguments)
        except Exception as exc:
            self.tools = {}
            self.resources = ()
            logger.warning("MCP: ошибка вызова %s (%s)", name, type(exc).__name__)
            raise ToolError("Сервер инструментов сейчас недоступен.") from None
        payload = result.structuredContent
        if not isinstance(payload, dict) or not Draft202012Validator(tool.outputSchema).is_valid(
            payload
        ):
            raise ToolError("Инструмент вернул данные неизвестного формата.")
        if result.isError and payload.get("status") != "error":
            raise ToolError("Инструмент завершился ошибкой.")
        return payload

    async def read_resource(self, uri: str) -> dict:
        if uri not in self.resources:
            raise ToolError("Ресурс недоступен.")
        try:
            async with self._connect() as session:
                response = await session.read_resource(AnyUrl(uri))
            (content,) = response.contents
            if not isinstance(content, types.TextResourceContents) or len(content.text) > 32_000:
                raise ValueError("Unexpected resource payload")
            result = json.loads(content.text)
            if not isinstance(result, dict):
                raise ValueError("Unexpected resource payload")
            return result
        except Exception as exc:
            logger.warning("MCP: ошибка чтения ресурса (%s)", type(exc).__name__)
            raise ToolError("Не удалось прочитать ресурс.") from None
