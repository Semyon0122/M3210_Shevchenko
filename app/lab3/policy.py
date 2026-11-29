"""Per-request capabilities. Neither the Router nor tool output can add permissions."""

from uuid import UUID

from mcp.types import Tool

from app.lab3.contracts import City, Specialist
from app.lab3.tracing import stage
from app.materials import CATALOG_URI
from app.mcp_client import WEEK_RESOURCE, McpClient, ToolError

TOOLS = {
    "schedule": frozenset({"get_schedule", "add_reminder"}),
    "knowledge": frozenset({"search_materials"}),
    "lifestyle": frozenset({"get_weather"}),
}
RESOURCES = {
    "schedule": frozenset({WEEK_RESOURCE}),
    "knowledge": frozenset({CATALOG_URI}),
    "lifestyle": frozenset(),
}
MAX_OPERATIONS = 2


class ScopedTools:
    def __init__(self, client: McpClient, specialist: Specialist, *, read_only: bool = True):
        self.client = client
        self.specialist = specialist
        self.read_only = read_only
        self.operations = 0
        self.used_tools: list[str] = []

    async def available(self) -> dict[str, Tool]:
        catalog = await self.client.discover()
        return {
            name: tool
            for name, tool in catalog.items()
            if name in TOOLS[self.specialist] and (not self.read_only or name != "add_reminder")
        }

    def _count(self) -> None:
        if self.operations >= MAX_OPERATIONS:
            raise ToolError("Лимит обращений к инструментам исчерпан.")
        self.operations += 1

    async def call(
        self,
        name: str,
        arguments: dict,
        *,
        confirmed: tuple[int, UUID] | None = None,
        location: City | None = None,
    ) -> dict:
        if name not in TOOLS[self.specialist] or (self.read_only and name == "add_reminder"):
            with stage("policy", "deny_tool") as observation:
                observation.fail("tool_denied")
            raise ToolError("Инструмент недоступен этому специалисту.")
        if name not in await self.available():
            raise ToolError("Инструмент недоступен на сервере.")
        self._count()
        with stage("mcp", "call", tool=name) as observation:
            self.used_tools.append(name)
            options = {}
            if confirmed is not None:
                options["confirmed"] = confirmed
            if location is not None:
                options["location"] = location
            result = await self.client.call(name, arguments, **options)
            if result.get("status") == "error":
                observation.fail("tool_error")
            return result

    async def resource(self, uri: str) -> dict:
        if uri not in RESOURCES[self.specialist]:
            with stage("policy", "deny_resource") as observation:
                observation.fail("resource_denied")
            raise ToolError("Ресурс недоступен этому специалисту.")
        await self.client.discover()
        if uri not in self.client.resources:
            raise ToolError("Ресурс недоступен на сервере.")
        self._count()
        with stage("mcp", "read_catalog" if self.specialist == "knowledge" else "read_week"):
            return await self.client.read_resource(uri)
