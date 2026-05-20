from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, EmailStr, Field, ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TICKETS_FILE = PROJECT_ROOT / "data" / "tickets.json"


class ToolName(str, Enum):
    """Deterministic tool identifiers for agent routing."""

    SEARCH_KNOWLEDGE_BASE = "search_knowledge_base"
    CREATE_SUPPORT_TICKET = "create_support_ticket"


class SearchKnowledgeBaseInput(BaseModel):
    """Input schema for knowledge base search."""

    query: str = Field(..., description="User question to search against the KB.")


class CreateTicketInput(BaseModel):
    """Input schema for support ticket creation."""

    name: str = Field(..., min_length=1, description="Customer full name.")
    email: EmailStr = Field(..., description="Customer email address.")
    issue: str = Field(..., min_length=1, description="Description of the issue.")


class TicketCreatedResponse(BaseModel):
    """Successful ticket creation payload."""

    ticket_id: str
    name: str
    email: str
    issue: str
    created_at: str
    message: str = "Ticket created successfully."


class ToolResult(BaseModel):
    """Standardized output from a tool invocation."""

    tool: ToolName
    success: bool
    data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


def _generate_ticket_id() -> str:
    """Generate a unique ticket identifier (e.g. DW-1024)."""
    tickets = _load_tickets()
    next_id = 1000 + len(tickets) + 1
    while any(t.get("ticket_id") == f"DW-{next_id}" for t in tickets):
        next_id += 1
    return f"DW-{next_id}"


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_tickets() -> list[dict[str, Any]]:
    if not TICKETS_FILE.exists():
        return []
    with TICKETS_FILE.open(encoding="utf-8") as file:
        data = json.load(file)
    return data if isinstance(data, list) else []


def _save_ticket(ticket: dict[str, Any]) -> None:
    TICKETS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tickets = _load_tickets()
    tickets.append(ticket)
    with TICKETS_FILE.open("w", encoding="utf-8") as file:
        json.dump(tickets, file, indent=2)


def search_knowledge_base(query: str) -> ToolResult:
    """Search the markdown knowledge base and return ranked sources."""
    raise NotImplementedError


def create_ticket(name: str, email: str, issue: str) -> ToolResult:
    """
    Create a support ticket with validated input and persist to data/tickets.json.

    Required fields: name, email, issue.
    """
    try:
        payload = CreateTicketInput(name=name.strip(), email=email.strip(), issue=issue.strip())
    except ValidationError as exc:
        return ToolResult(
            tool=ToolName.CREATE_SUPPORT_TICKET,
            success=False,
            error=_format_validation_error(exc),
        )

    created_at = _utc_timestamp()
    ticket_id = _generate_ticket_id()

    record = {
        "ticket_id": ticket_id,
        "name": payload.name,
        "email": str(payload.email),
        "issue": payload.issue,
        "created_at": created_at,
    }

    try:
        _save_ticket(record)
    except OSError as exc:
        return ToolResult(
            tool=ToolName.CREATE_SUPPORT_TICKET,
            success=False,
            error=f"Failed to save ticket: {exc}",
        )

    response = TicketCreatedResponse(
        ticket_id=ticket_id,
        name=payload.name,
        email=str(payload.email),
        issue=payload.issue,
        created_at=created_at,
    )

    return ToolResult(
        tool=ToolName.CREATE_SUPPORT_TICKET,
        success=True,
        data=response.model_dump(),
    )


def _format_validation_error(exc: ValidationError) -> str:
    messages: list[str] = []
    for error in exc.errors():
        field = ".".join(str(part) for part in error["loc"])
        messages.append(f"{field}: {error['msg']}")
    return "; ".join(messages)
