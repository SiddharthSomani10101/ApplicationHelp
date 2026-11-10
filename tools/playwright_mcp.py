"""Connection helpers for the Playwright MCP browser server."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import sys
import tempfile

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import McpError


@asynccontextmanager
async def connect_playwright_mcp() -> AsyncIterator[list[BaseTool]]:
    """Start Playwright MCP and keep its browser session alive while in use."""
    if sys.platform == "win32":
        server = StdioServerParameters(
            command="cmd",
            args=["/d", "/s", "/c", "npx --yes @playwright/mcp@latest"],
        )
    else:
        server = StdioServerParameters(
            command="npx",
            args=["--yes", "@playwright/mcp@latest"],
        )

    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as error_log:
        try:
            async with stdio_client(
                server,
                errlog=error_log,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    tools = await load_mcp_tools(session)
                    if not tools:
                        raise RuntimeError(
                            "Playwright MCP started without exposing tools."
                        )
                    yield tools
        except FileNotFoundError as exc:
            raise RuntimeError(
                "Could not launch Playwright MCP. Install Node.js and npm, then "
                "restart the application."
            ) from exc
        except McpError as exc:
            raise RuntimeError(f"Could not connect to Playwright MCP: {exc}") from exc
