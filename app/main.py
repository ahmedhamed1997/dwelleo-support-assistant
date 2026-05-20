from __future__ import annotations

import logging
import traceback
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.agent import AgentResponse, SupportAgent, get_agent
from app.config import get_settings
from app.prompts import NOT_FOUND_ANSWER
from app.tools import ToolName

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    """Incoming support chat message."""

    message: str = Field(..., min_length=1)


class ChatResponse(BaseModel):
    """Chat response with answer, sources, and ticket status."""

    answer: str
    sources: list[str] = Field(default_factory=list)
    ticket_created: bool = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown hooks."""
    settings = get_settings()
    app.state.settings = settings
    agent = get_agent(settings=settings)
    app.state.agent = agent
    try:
        agent._get_kb().ensure_indexed()
        logger.info("Knowledge base indexed at startup")
    except Exception:
        logger.exception("Knowledge base indexing failed at startup")
    yield


def _ticket_was_created(result: AgentResponse) -> bool:
    return any(
        tool_result.success and tool_result.tool == ToolName.CREATE_SUPPORT_TICKET
        for tool_result in result.tool_results
    )


def _format_sources(result: AgentResponse) -> list[str]:
    """Return unique source filenames only (no excerpts or scores)."""
    filenames: list[str] = []
    seen: set[str] = set()
    for source in result.sources:
        name = source.file_path.strip()
        if not name or name in seen:
            continue
        seen.add(name)
        filenames.append(name)
    return filenames


def _safe_chat_response(
    answer: str,
    sources: list[str] | None = None,
    ticket_created: bool = False,
) -> ChatResponse:
    return ChatResponse(
        answer=answer or NOT_FOUND_ANSWER,
        sources=sources or [],
        ticket_created=ticket_created,
    )


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    app = FastAPI(
        title="Dwelleo Support Assistant",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse)
    async def chat(request: ChatRequest) -> ChatResponse:
        message = (request.message or "").strip()
        if not message:
            return _safe_chat_response(NOT_FOUND_ANSWER)

        try:
            agent: SupportAgent = getattr(app.state, "agent", None)
            if agent is None:
                logger.error("Agent not initialized on app.state")
                raise HTTPException(status_code=503, detail="Service not ready")

            result: AgentResponse = agent.run(message=message)
            if result is None:
                logger.error("Agent returned None for message=%r", message)
                return _safe_chat_response(NOT_FOUND_ANSWER)

            return _safe_chat_response(
                answer=result.answer,
                sources=_format_sources(result),
                ticket_created=_ticket_was_created(result),
            )
        except HTTPException:
            raise
        except Exception:
            logger.error(
                "Chat endpoint error for message=%r\n%s",
                message,
                traceback.format_exc(),
            )
            return _safe_chat_response(NOT_FOUND_ANSWER)

    return app


app = create_app()
