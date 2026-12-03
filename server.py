import asyncio
import contextlib
import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from typing import Annotated, Literal
from uuid import uuid4

from dotenv import dotenv_values, load_dotenv
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from settings import (
    DAY13_RAG_DIR,
    ENV_FILE,
    TICKET_FILE,
    require_auth_token,
)


logger = logging.getLogger("helpdesk_mcp")
logging.basicConfig(level=logging.INFO, stream=sys.stderr)

load_dotenv(ENV_FILE, override=False)
_configured_token = dotenv_values(ENV_FILE).get("MCP_AUTH_TOKEN")
require_auth_token(os.getenv("MCP_AUTH_TOKEN"), _configured_token)

mcp = FastMCP("Day15-Helpdesk-MCP")

TicketId = Annotated[str, Field(pattern=r"^TKT-\d{4,8}$")]


class TicketLookupInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    ticket_id: TicketId


class TicketCreateInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: Annotated[str, Field(min_length=5, max_length=120)]
    description: Annotated[str, Field(min_length=10, max_length=2000)]
    category: Literal["hardware", "software", "access", "network", "other"]
    priority: Literal["low", "medium", "high"]
    human_approved: bool


class TicketRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: TicketId
    title: str
    description: str
    category: str
    priority: str
    status: str
    created_at: str


def _read_tickets() -> list[TicketRecord]:
    try:
        raw_tickets = json.loads(TICKET_FILE.read_text(encoding="utf-8"))
        if not isinstance(raw_tickets, list):
            raise ValueError("Ticket data must be a JSON list.")
        return [TicketRecord.model_validate(ticket) for ticket in raw_tickets]
    except FileNotFoundError as error:
        raise RuntimeError("The ticket data file was not found.") from error
    except (OSError, json.JSONDecodeError, ValidationError, ValueError) as error:
        raise RuntimeError("The ticket data file is invalid or unreadable.") from error


def _write_tickets(tickets: list[TicketRecord]) -> None:
    temporary_path = TICKET_FILE.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temporary_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path.write_text(
            json.dumps(
                [ticket.model_dump(mode="json") for ticket in tickets],
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(TICKET_FILE)
    except OSError as error:
        raise RuntimeError("Ticket data could not be saved.") from error
    finally:
        temporary_path.unlink(missing_ok=True)


def lookup_ticket(ticket_id: str) -> dict[str, str] | None:
    validated = TicketLookupInput(ticket_id=ticket_id)
    for ticket in _read_tickets():
        if ticket.ticket_id == validated.ticket_id:
            return ticket.model_dump(mode="json")
    return None


def create_ticket_record(
    *,
    title: str,
    description: str,
    category: str,
    priority: str,
    human_approved: bool,
) -> dict[str, str]:
    request = TicketCreateInput(
        title=title,
        description=description,
        category=category,
        priority=priority,
        human_approved=human_approved,
    )
    if not request.human_approved:
        raise PermissionError("Ticket creation was not approved by a human.")

    tickets = _read_tickets()
    existing_numbers = [
        int(match.group(1))
        for ticket in tickets
        if (match := re.fullmatch(r"TKT-(\d+)", ticket.ticket_id))
    ]
    next_number = max(existing_numbers, default=1000) + 1
    ticket = TicketRecord(
        ticket_id=f"TKT-{next_number:04d}",
        title=request.title,
        description=request.description,
        category=request.category,
        priority=request.priority,
        status="open",
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    _write_tickets([*tickets, ticket])
    return ticket.model_dump(mode="json")


def _run_day13_answer_v2(query: str) -> dict:
    rag_file = DAY13_RAG_DIR / "rag_v2.py"
    database_file = DAY13_RAG_DIR / "day13_chroma_db" / "chroma.sqlite3"
    if not rag_file.is_file() or not database_file.is_file():
        raise FileNotFoundError(
            "The existing Day 13 RAG code or ChromaDB knowledge base was not found."
        )

    rag_directory = str(DAY13_RAG_DIR)
    if rag_directory not in sys.path:
        sys.path.insert(0, rag_directory)

    with contextlib.redirect_stdout(sys.stderr):
        from rag_v2 import answer_v2

        return answer_v2(query)


async def search_kb_impl(query: str) -> dict:
    answer_result = await asyncio.to_thread(_run_day13_answer_v2, query)
    sources = [
        {
            "source": chunk.get("source", "Unknown"),
            "id": chunk.get("id", "Unknown"),
        }
        for chunk in answer_result.get("sources", [])
    ]
    return {
        "answer": answer_result.get("answer", ""),
        "sources": sources,
    }


@mcp.tool()
def get_ticket(ticket_id: TicketId) -> dict[str, str]:
    """Get a helpdesk ticket by its ID, including current status."""
    outcome = "error"
    try:
        ticket = lookup_ticket(ticket_id)
        if ticket is None:
            outcome = "not_found"
            raise LookupError("No ticket was found with that ID.")
        outcome = "success"
        return ticket
    finally:
        logger.info("tool=get_ticket outcome=%s", outcome)


@mcp.tool()
def create_ticket(
    title: Annotated[str, Field(min_length=5, max_length=120)],
    description: Annotated[str, Field(min_length=10, max_length=2000)],
    category: Literal["hardware", "software", "access", "network", "other"],
    priority: Literal["low", "medium", "high"],
    human_approved: bool,
) -> dict[str, str]:
    """Create a ticket only when a human explicitly approved the request."""
    outcome = "error"
    try:
        result = create_ticket_record(
            title=title,
            description=description,
            category=category,
            priority=priority,
            human_approved=human_approved,
        )
    except PermissionError:
        outcome = "approval_rejected"
        raise
    else:
        outcome = "success"
        return result
    finally:
        logger.info("tool=create_ticket outcome=%s", outcome)


@mcp.tool()
async def search_kb(
    query: Annotated[str, Field(min_length=3, max_length=500)],
) -> dict:
    """Search the existing Day 13 RAG policy knowledge base."""
    outcome = "error"
    try:
        result = await search_kb_impl(query)
        outcome = "success"
        return result
    finally:
        logger.info("tool=search_kb outcome=%s", outcome)


if __name__ == "__main__":
    mcp.run(transport="stdio")