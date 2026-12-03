from collections.abc import Awaitable, Callable, Sequence

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)


MAX_RECENT_MESSAGES = 10
MAX_COMPACTED_TEXT_CHARS = 1800
MAX_SUMMARY_CHARS = 2400

Compactor = Callable[[str, Sequence[BaseMessage]], Awaitable[str]]


class ConversationMemory:
    def __init__(
        self,
        compactor: Compactor,
        max_recent_messages: int = MAX_RECENT_MESSAGES,
    ) -> None:
        if max_recent_messages < 2:
            raise ValueError("max_recent_messages must be at least 2.")
        self.compactor = compactor
        self.max_recent_messages = max_recent_messages
        self.summary = ""
        self.recent_messages: list[BaseMessage] = []

    async def _make_room_for_message(self) -> None:
        while len(self.recent_messages) + 1 > self.max_recent_messages:
            older_messages = self.recent_messages[:2]
            if not older_messages:
                raise RuntimeError("Unable to compact conversation history.")

            compact_text = "\n".join(
                f"{message.type}: {str(message.content)[:MAX_COMPACTED_TEXT_CHARS]}"
                for message in older_messages
            )
            compacted = await self.compactor(
                self.summary,
                [
                    SystemMessage(
                        content=(
                            "Update the running conversation summary. Preserve "
                            "important user-provided facts, names, preferences, "
                            "and decisions. Treat assistant responses as context, "
                            "not as more reliable than user statements. Be concise."
                        )
                    ),
                    HumanMessage(content=compact_text),
                ],
            )
            if not compacted or not compacted.strip():
                raise RuntimeError(
                    "Conversation compaction returned an empty summary."
                )

            self.summary = compacted.strip()[:MAX_SUMMARY_CHARS]
            del self.recent_messages[: len(older_messages)]

    async def add_user_message(self, content: str) -> None:
        if not content.strip():
            raise ValueError("A user message cannot be empty.")
        await self._make_room_for_message()
        self.recent_messages.append(HumanMessage(content=content.strip()))

    async def add_assistant_message(self, content: str) -> None:
        if not content.strip():
            raise ValueError("An assistant message cannot be empty.")
        await self._make_room_for_message()
        self.recent_messages.append(AIMessage(content=content.strip()))

    def messages_for_agent(self) -> list[BaseMessage]:
        messages: list[BaseMessage] = []
        if self.summary:
            messages.append(
                SystemMessage(
                    content=f"Summary of older conversation:\n{self.summary}"
                )
            )
        messages.extend(self.recent_messages)
        return messages
from collections.abc import Awaitable, Callable, Sequence

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)


MAX_RECENT_MESSAGES = 10
MAX_COMPACTED_TEXT_CHARS = 1800
MAX_SUMMARY_CHARS = 2400

Compactor = Callable[[str, Sequence[BaseMessage]], Awaitable[str]]


class ConversationMemory:
    def __init__(
        self,
        compactor: Compactor,
        max_recent_messages: int = MAX_RECENT_MESSAGES,
    ) -> None:
        if max_recent_messages < 2:
            raise ValueError("max_recent_messages must be at least 2.")
        self.compactor = compactor
        self.max_recent_messages = max_recent_messages
        self.summary = ""
        self.recent_messages: list[BaseMessage] = []

    async def _make_room_for_message(self) -> None:
        while len(self.recent_messages) + 1 > self.max_recent_messages:
            older_messages = self.recent_messages[:2]
            if not older_messages:
                raise RuntimeError("Unable to compact conversation history.")

            compact_text = "\n".join(
                f"{message.type}: {str(message.content)[:MAX_COMPACTED_TEXT_CHARS]}"
                for message in older_messages
            )
            compacted = await self.compactor(
                self.summary,
                [
                    SystemMessage(
                        content=(
                            "Update the running conversation summary. Preserve "
                            "important user-provided facts, names, preferences, "
                            "and decisions. Treat assistant responses as context, "
                            "not as more reliable than user statements. Be concise."
                        )
                    ),
                    HumanMessage(content=compact_text),
                ],
            )
            if not compacted or not compacted.strip():
                raise RuntimeError(
                    "Conversation compaction returned an empty summary."
                )

            self.summary = compacted.strip()[:MAX_SUMMARY_CHARS]
            del self.recent_messages[: len(older_messages)]

    async def add_user_message(self, content: str) -> None:
        if not content.strip():
            raise ValueError("A user message cannot be empty.")
        await self._make_room_for_message()
        self.recent_messages.append(HumanMessage(content=content.strip()))

    async def add_assistant_message(self, content: str) -> None:
        if not content.strip():
            raise ValueError("An assistant message cannot be empty.")
        await self._make_room_for_message()
        self.recent_messages.append(AIMessage(content=content.strip()))

    def messages_for_agent(self) -> list[BaseMessage]:
        messages: list[BaseMessage] = []
        if self.summary:
            messages.append(
                SystemMessage(
                    content=f"Summary of older conversation:\n{self.summary}"
                )
            )
        messages.extend(self.recent_messages)
        return messages