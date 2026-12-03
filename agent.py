import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from mcp import ClientSession
from mcp.shared.exceptions import McpError
from mcp.types import CallToolResult, TextContent


logger = logging.getLogger("helpdesk_agent")
ALLOWED_TOOLS = {"get_ticket", "create_ticket", "search_kb"}
MAX_AGENT_STEPS = 6
AGENT_TIMEOUT_SECONDS = 60
MODEL_TIMEOUT_SECONDS = 30
TOOL_TIMEOUT_SECONDS = 20
AGENT_SYSTEM_PROMPT = (
    "You are a concise helpdesk assistant. Use only the registered helpdesk "
    "tools for ticket and knowledge-base information. Never claim a ticket was "
    "created unless create_ticket succeeds. Ticket creation always requires "
    "separate human approval; do not infer approval from the user's request."
)

ApprovalCallback = Callable[[dict], Awaitable[bool]]


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    steps: int


def _tool_schema(tool) -> dict:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.inputSchema,
        },
    }


def validate_registered_tools(tools: list) -> list[dict]:
    names = [tool.name for tool in tools]
    if len(names) != len(ALLOWED_TOOLS) or set(names) != ALLOWED_TOOLS:
        raise RuntimeError("MCP server did not expose exactly the allowed tools.")
    return [_tool_schema(tool) for tool in tools]


def _result_text(result: CallToolResult) -> str:
    content = [
        item.text
        for item in result.content
        if isinstance(item, TextContent)
    ]
    return "\n".join(content) or json.dumps(
        [item.model_dump(mode="json") for item in result.content]
    )


def build_agent_graph(
    session: ClientSession,
    llm,
    approve_ticket: ApprovalCallback,
):
    async def agent_node(state: AgentState) -> dict:
        response = await asyncio.wait_for(
            llm.ainvoke(
                [
                    SystemMessage(content=AGENT_SYSTEM_PROMPT),
                    *state["messages"],
                ]
            ),
            timeout=MODEL_TIMEOUT_SECONDS,
        )
        return {"messages": [response]}

    async def tool_node(state: AgentState) -> dict:
        last_message = state["messages"][-1]
        if not isinstance(last_message, AIMessage):
            raise TypeError("Expected an assistant message with tool calls.")

        tool_messages: list[ToolMessage] = []
        steps = state["steps"]
        for call in last_message.tool_calls:
            tool_name = call["name"]
            if tool_name not in ALLOWED_TOOLS:
                logger.warning("tool=unknown outcome=blocked")
                tool_messages.append(
                    ToolMessage(
                        content="This tool is not allowed.",
                        tool_call_id=call["id"],
                    )
                )
                steps += 1
                continue
            if steps >= MAX_AGENT_STEPS:
                tool_messages.append(
                    ToolMessage(
                        content="Maximum tool execution steps reached.",
                        tool_call_id=call["id"],
                    )
                )
                continue

            arguments = dict(call.get("args") or {})
            if tool_name == "create_ticket":
                arguments["human_approved"] = False
                try:
                    approved = await approve_ticket(arguments)
                except (EOFError, OSError):
                    logger.warning("tool=create_ticket outcome=approval_error")
                    approved = False
                if not approved:
                    logger.info("tool=create_ticket outcome=approval_rejected")
                    tool_messages.append(
                        ToolMessage(
                            content="Ticket creation was rejected by the human.",
                            tool_call_id=call["id"],
                        )
                    )
                    steps += 1
                    continue
                arguments["human_approved"] = True

            try:
                result = await asyncio.wait_for(
                    session.call_tool(tool_name, arguments),
                    timeout=TOOL_TIMEOUT_SECONDS,
                )
                outcome = "error" if result.isError else "success"
                logger.info("tool=%s outcome=%s", tool_name, outcome)
                content = _result_text(result)
            except asyncio.TimeoutError:
                logger.warning("tool=%s outcome=timeout", tool_name)
                content = "The tool execution timed out."
            except (McpError, OSError):
                logger.warning("tool=%s outcome=error", tool_name)
                content = "The tool could not complete the request."

            tool_messages.append(
                ToolMessage(content=content, tool_call_id=call["id"])
            )
            steps += 1

        return {"messages": tool_messages, "steps": steps}

    def route_after_agent(state: AgentState) -> str:
        message = state["messages"][-1]
        if isinstance(message, AIMessage) and message.tool_calls:
            return "tools"
        return END

    def route_after_tools(state: AgentState) -> str:
        return "stop" if state["steps"] >= MAX_AGENT_STEPS else "agent"

    def stop_node(state: AgentState) -> dict:
        logger.info("agent outcome=maximum_steps")
        return {
            "messages": [
                AIMessage(
                    content="I stopped after reaching the maximum tool steps."
                )
            ]
        }

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)
    builder.add_node("stop", stop_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_after_agent)
    builder.add_conditional_edges("tools", route_after_tools)
    builder.add_edge("stop", END)
    return builder.compile()


async def ask_for_ticket_approval(arguments: dict) -> bool:
    prompt = (
        "\nApprove creating this ticket?\n"
        f"Title: {arguments.get('title', '')}\n"
        f"Category: {arguments.get('category', '')}\n"
        "Type yes to approve, anything else to reject: "
    )
    response = await asyncio.to_thread(input, prompt)
    return response.strip().lower() == "yes"


async def run_agent_turn(
    graph,
    messages: list[BaseMessage],
) -> list[BaseMessage]:
    try:
        result = await asyncio.wait_for(
            graph.ainvoke({"messages": messages, "steps": 0}),
            timeout=AGENT_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as error:
        raise TimeoutError(
            "The helpdesk agent exceeded its execution timeout."
        ) from error
    return result["messages"]