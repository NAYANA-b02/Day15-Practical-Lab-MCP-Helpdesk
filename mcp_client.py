from contextlib import asynccontextmanager
from typing import AsyncIterator

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from settings import MCP_AUTH_TOKEN, PROJECT_DIR


@asynccontextmanager
async def connect_to_helpdesk_server() -> AsyncIterator[ClientSession]:
    if not MCP_AUTH_TOKEN:
        raise RuntimeError("MCP_AUTH_TOKEN is missing from the lab .env file.")

    parameters = StdioServerParameters(
        command=str(PROJECT_DIR / ".venv" / "Scripts" / "python.exe"),
        args=["server.py"],
        cwd=str(PROJECT_DIR),
        env={"MCP_AUTH_TOKEN": MCP_AUTH_TOKEN},
    )

    async with stdio_client(parameters) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            yield session