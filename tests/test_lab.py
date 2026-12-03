import asyncio
import os
import shutil
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import McpError
from mcp.types import CallToolResult, TextContent

from agent import build_agent_graph, validate_registered_tools
from memory import ConversationMemory
from settings import (
    MCP_AUTH_TOKEN,
    PROJECT_DIR,
    verify_auth_token,
)


@asynccontextmanager
async def connected_session(
    token: str | None = None,
    ticket_file: Path | None = None,
):
    child_env = {"MCP_AUTH_TOKEN": token or MCP_AUTH_TOKEN or ""}
    if ticket_file is not None:
        child_env["HELPDESK_TICKET_FILE"] = str(ticket_file)
    parameters = StdioServerParameters(
        command=str(PROJECT_DIR / ".venv" / "Scripts" / "python.exe"),
        args=["server.py"],
        cwd=str(PROJECT_DIR),
        env=child_env,
    )
    with open(os.devnull, "w", encoding="utf-8") as error_log:
        async with stdio_client(parameters, errlog=error_log) as (
            read_stream,
            write_stream,
        ):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                yield session


def result_text(result: CallToolResult) -> str:
    return "\n".join(
        item.text for item in result.content if isinstance(item, TextContent)
    )


def exception_tree_contains(
    error: BaseException,
    expected: type[BaseException],
) -> bool:
    if isinstance(error, expected):
        return True
    return any(
        exception_tree_contains(child, expected)
        for child in getattr(error, "exceptions", ())
    )


class MCPServerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.ticket_file = Path(self.temp_dir.name) / "tickets.json"
        shutil.copyfile(
            PROJECT_DIR / "data" / "mock_tickets.json",
            self.ticket_file,
        )

    async def asyncTearDown(self) -> None:
        self.temp_dir.cleanup()

    async def test_successful_tool_discovery(self) -> None:
        async with connected_session(ticket_file=self.ticket_file) as session:
            listed = await session.list_tools()
            self.assertEqual(
                {tool.name for tool in listed.tools},
                {"get_ticket", "create_ticket", "search_kb"},
            )
            schemas = validate_registered_tools(listed.tools)
            self.assertEqual(len(schemas), 3)
            input_schemas = {
                tool.name: tool.inputSchema
                for tool in listed.tools
            }
            self.assertIn(
                "pattern",
                input_schemas["get_ticket"]["properties"]["ticket_id"],
            )
            self.assertIn(
                "human_approved",
                input_schemas["create_ticket"]["properties"],
            )
            self.assertGreaterEqual(
                input_schemas["search_kb"]["properties"]["query"]["minLength"],
                3,
            )

    async def test_ticket_lookup_and_invalid_ticket_id(self) -> None:
        async with connected_session(ticket_file=self.ticket_file) as session:
            found = await session.call_tool(
                "get_ticket",
                {"ticket_id": "TKT-1001"},
            )
            self.assertFalse(found.isError)
            self.assertIn("in_progress", result_text(found))

            invalid = await session.call_tool(
                "get_ticket",
                {"ticket_id": "not-a-ticket"},
            )
            self.assertTrue(invalid.isError)

    async def test_ticket_requires_approval_and_creates_when_approved(self) -> None:
        async with connected_session(ticket_file=self.ticket_file) as session:
            request = {
                "title": "Email access is unavailable",
                "description": "The web mail application rejects my sign-in.",
                "category": "software",
                "priority": "medium",
            }
            rejected = await session.call_tool(
                "create_ticket",
                {**request, "human_approved": False},
            )
            self.assertTrue(rejected.isError)

            missing = await session.call_tool(
                "get_ticket",
                {"ticket_id": "TKT-1003"},
            )
            self.assertTrue(missing.isError)

            created = await session.call_tool(
                "create_ticket",
                {**request, "human_approved": True},
            )
            self.assertFalse(created.isError)
            self.assertIn("TKT-1003", result_text(created))

    async def test_invalid_authentication_is_rejected(self) -> None:
        self.assertFalse(verify_auth_token("wrong-token", MCP_AUTH_TOKEN))
        invalid_token = f"{MCP_AUTH_TOKEN}-invalid"
        parameters = StdioServerParameters(
            command=str(PROJECT_DIR / ".venv" / "Scripts" / "python.exe"),
            args=["server.py"],
            cwd=str(PROJECT_DIR),
            env={"MCP_AUTH_TOKEN": invalid_token},
        )

        with open(os.devnull, "w", encoding="utf-8") as error_log:
            try:
                async with stdio_client(parameters, errlog=error_log) as streams:
                    async with ClientSession(*streams) as session:
                        await session.initialize()
            except Exception as error:
                self.assertTrue(exception_tree_contains(error, McpError))
            else:
                self.fail("An invalid token unexpectedly initialized an MCP session.")

    async def test_search_kb_returns_answer_and_sources(self) -> None:
        import server

        mock_result = {
            "answer": "Reset your password through the account portal.",
            "sources": [
                {
                    "source": "it_security_policy.md",
                    "id": "it_security_policy_fixed_0",
                    "distance": 0.1,
                }
            ],
        }
        with patch("server._run_day13_answer_v2", return_value=mock_result):
            result = await server.search_kb_impl("How do I reset my password?")

        self.assertIn("account portal", result["answer"])
        self.assertEqual(
            result["sources"],
            [
                {
                    "source": "it_security_policy.md",
                    "id": "it_security_policy_fixed_0",
                }
            ],
        )


class FakeSession:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def call_tool(self, name: str, arguments: dict) -> CallToolResult:
        self.calls.append((name, arguments))
        return CallToolResult(
            content=[TextContent(type="text", text='{"ticket_id":"TKT-1003"}')],
            isError=False,
        )


class FakeToolCallingModel:
    def __init__(self) -> None:
        self.responses = iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "create_ticket",
                            "args": {
                                "title": "Email access is unavailable",
                                "description": "The web mail application rejects my sign-in.",
                                "category": "software",
                                "priority": "medium",
                                "human_approved": True,
                            },
                            "id": "create-call",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Ticket creation request processed."),
            ]
        )

    async def ainvoke(self, _messages):
        return next(self.responses)


class AgentApprovalTests(unittest.IsolatedAsyncioTestCase):
    async def test_unregistered_tools_are_rejected(self) -> None:
        tools = [
            SimpleNamespace(name=name, description="", inputSchema={})
            for name in (
                "get_ticket",
                "create_ticket",
                "search_kb",
                "delete_ticket",
            )
        ]
        with self.assertRaisesRegex(RuntimeError, "exactly the allowed tools"):
            validate_registered_tools(tools)

    async def test_agent_rejection_does_not_call_create_ticket(self) -> None:
        session = FakeSession()
        graph = build_agent_graph(
            session=session,
            llm=FakeToolCallingModel(),
            approve_ticket=lambda _arguments: asyncio.sleep(0, result=False),
        )

        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="Create an email ticket")], "steps": 0}
        )
        self.assertEqual(session.calls, [])
        self.assertTrue(
            any(
                isinstance(message, ToolMessage)
                and "rejected" in str(message.content).lower()
                for message in result["messages"]
            )
        )

    async def test_agent_passes_approval_only_after_callback_approves(self) -> None:
        session = FakeSession()
        graph = build_agent_graph(
            session=session,
            llm=FakeToolCallingModel(),
            approve_ticket=lambda _arguments: asyncio.sleep(0, result=True),
        )

        await graph.ainvoke(
            {"messages": [HumanMessage(content="Create an email ticket")], "steps": 0}
        )
        self.assertEqual(len(session.calls), 1)
        self.assertTrue(session.calls[0][1]["human_approved"])


class ConversationMemoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_memory_recall_and_llm_based_compaction(self) -> None:
        async def fake_compactor(
            previous_summary: str,
            messages,
        ) -> str:
            new_facts = "\n".join(
                str(message.content)
                for message in messages
                if message.type == "human"
            )
            return f"{previous_summary}\n{new_facts}".strip()

        memory = ConversationMemory(fake_compactor, max_recent_messages=4)
        await memory.add_user_message(
            "Ticket TKT-1001 affects the Atlas migration in North Virginia."
        )
        await memory.add_assistant_message("I will remember the migration details.")
        await memory.add_user_message("The maintenance window is Saturday.")
        await memory.add_assistant_message("Noted.")
        await memory.add_user_message("What details should I include?")

        prompt = memory.messages_for_agent()
        self.assertLessEqual(len(memory.recent_messages), 4)
        self.assertIn("TKT-1001", memory.summary)
        self.assertIn("North Virginia", memory.summary)
        self.assertIn("TKT-1001", str(prompt[0].content))


if __name__ == "__main__":
    unittest.main()
