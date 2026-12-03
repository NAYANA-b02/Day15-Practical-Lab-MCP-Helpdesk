import asyncio
import logging
from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from agent import (
    ask_for_ticket_approval,
    build_agent_graph,
    run_agent_turn,
    validate_registered_tools,
)
from memory import MAX_SUMMARY_CHARS, ConversationMemory
from mcp_client import connect_to_helpdesk_server
from settings import GROQ_API_KEY, GROQ_MODEL


logger = logging.getLogger("helpdesk_main")
logging.basicConfig(level=logging.INFO)


async def compact_conversation(
    llm: ChatGroq,
    previous_summary: str,
    messages: Sequence[BaseMessage],
) -> str:
    conversation_text = "\n".join(
        f"{message.type}: {str(message.content)[:1800]}"
        for message in messages
    )
    prompt = (
        f"Existing summary:\n{previous_summary or '(none)'}\n\n"
        f"Older conversation:\n{conversation_text}\n\n"
        "Update the summary, preserving important user-provided facts, names, "
        "preferences, and decisions. Keep it concise and do not invent facts."
    )
    response = await llm.ainvoke(
        [
            SystemMessage(
                content="Summarize older helpdesk conversation turns accurately."
            ),
            HumanMessage(content=prompt),
        ],
        max_tokens=300,
    )
    if not isinstance(response.content, str) or not response.content.strip():
        raise RuntimeError("The language model returned an empty memory summary.")
    return response.content.strip()[:MAX_SUMMARY_CHARS]


async def run() -> None:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing from the lab .env file.")

    llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=0,
        api_key=GROQ_API_KEY,
        max_tokens=500,
    )
    memory = ConversationMemory(
        compactor=lambda summary, messages: compact_conversation(
            llm,
            summary,
            list(messages),
        )
    )

    print("Day 15 Helpdesk MCP Agent")
    print("Type 'exit' to end the conversation.")

    async with connect_to_helpdesk_server() as session:
        tool_list = await session.list_tools()
        tool_schemas = validate_registered_tools(tool_list.tools)
        agent_llm = llm.bind_tools(tool_schemas)
        graph = build_agent_graph(
            session=session,
            llm=agent_llm,
            approve_ticket=ask_for_ticket_approval,
        )

        while True:
            question = (await asyncio.to_thread(input, "\nYou: ")).strip()
            if question.lower() in {"exit", "quit"}:
                break
            if not question:
                print("Please enter a message.")
                continue

            await memory.add_user_message(question)
            try:
                result_messages = await run_agent_turn(
                    graph,
                    memory.messages_for_agent(),
                )
            except TimeoutError as error:
                logger.warning("agent outcome=timeout")
                print(str(error))
                continue

            final_message = next(
                (
                    message
                    for message in reversed(result_messages)
                    if isinstance(message, AIMessage) and not message.tool_calls
                ),
                None,
            )
            if final_message is None or not isinstance(final_message.content, str):
                raise RuntimeError("The agent did not return a final text response.")

            print(f"\nAssistant: {final_message.content}")
            await memory.add_assistant_message(final_message.content)


if __name__ == "__main__":
    asyncio.run(run())
