from __future__ import annotations

import re
from enum import Enum
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.tools import ToolResult, create_ticket

if TYPE_CHECKING:
    from app.rag import KnowledgeBase

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
EMAIL_IN_TEXT = re.compile(r"[\w.+-]+@[\w.-]+\.\w+", re.IGNORECASE)

GREETINGS = frozenset({"hi", "hello", "hey", "good morning", "good afternoon", "good evening"})

# Short requests that start ticket flow without a described issue yet.
VAGUE_SUPPORT_REQUESTS = frozenset(
    {
        "support",
        "contact support",
        "customer support",
        "need support",
        "get support",
        "talk to support",
        "speak to support",
        "reach support",
        "i want to contact support",
        "i want support",
        "open ticket",
        "create ticket",
        "submit ticket",
        "file a ticket",
        "open a ticket",
        "create a ticket",
    }
)

GENERAL_SUPPORT_PHRASES: tuple[str, ...] = (
    "contact support",
    "customer support",
    "talk to support",
    "speak to support",
    "reach support",
    "need support",
    "get support",
    "open ticket",
    "create ticket",
    "submit ticket",
    "file a ticket",
    "need help",
    "i need help",
    "help me with",
    "report problem",
    "report a problem",
    "report an issue",
    "technical issue",
    "technical problem",
    "tech issue",
    "report bug",
    "found a bug",
    "support team",
    "human support",
)

# (category, trigger phrases) — checked in order; first match wins.
SUPPORT_ISSUE_PHRASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "login",
        (
            "login issue",
            "log in issue",
            "sign in issue",
            "sign-in issue",
            "can't log in",
            "cannot log in",
            "unable to log in",
            "login problem",
            "login error",
            "login failed",
            "locked out",
            "cannot login",
            "can't login",
            "login isn't working",
            "login is not working",
            "login is broken",
            "login broken",
            "my login",
            "not able to log in",
            "forgot password",
            "forgot my password",
            "password issue",
            "password problem",
            "reset password",
            "can't reset password",
            "cannot reset password",
        ),
    ),
    (
        "payment",
        (
            "payment issue",
            "payment problem",
            "payment failed",
            "payment error",
            "billing issue",
            "billing problem",
            "can't pay",
            "cannot pay",
            "card declined",
            "charge failed",
        ),
    ),
    (
        "listing",
        (
            "listing problem",
            "listing issue",
            "listing error",
            "listing failed",
            "property listing issue",
            "property disappeared",
            "listing disappeared",
            "can't list",
            "cannot list",
            "missing listing",
        ),
    ),
    (
        "refund",
        (
            "refund issue",
            "refund problem",
            "refund request",
            "need a refund",
            "want a refund",
            "money back",
            "chargeback",
        ),
    ),
    (
        "account",
        (
            "account issue",
            "account problem",
            "account error",
            "account locked",
            "can't access account",
            "cannot access account",
            "delete my account",
            "deactivate account",
        ),
    ),
    (
        "general",
        (
            "bug",
            "report bug",
            "technical issue",
            "technical problem",
            "report problem",
        ),
    ),
)


class Route(str, Enum):
    """Deterministic routing destinations for incoming requests."""

    ANSWER_FROM_KB = "answer_from_kb"
    CREATE_TICKET = "create_ticket"
    CLARIFY = "clarify"
    ESCALATE = "escalate"


class SourceCitation(BaseModel):
    """A knowledge base source used in the response (API metadata only)."""

    file_path: str
    chunk_id: str | None = None
    excerpt: str | None = None
    score: float | None = None


class SessionState(BaseModel):
    """Per-session state for multi-turn ticket collection."""

    awaiting_field: str | None = None
    ticket_draft: dict[str, str] = Field(default_factory=dict)
    issue_category: str | None = None
    collecting_ticket: bool = False


class AgentResponse(BaseModel):
    """Structured response from the support agent."""

    answer: str
    route: Route
    sources: list[SourceCitation] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    confidence: float | None = None


class SupportAgent:
    """Deterministic router between KB answers and support ticket workflows."""

    def __init__(
        self,
        settings: Settings | None = None,
        knowledge_base: KnowledgeBase | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._kb = knowledge_base
        self._sessions: dict[str, SessionState] = {}

    def _get_kb(self) -> KnowledgeBase:
        if self._kb is None:
            from app.rag import get_knowledge_base

            self._kb = get_knowledge_base(self._settings)
        return self._kb

    def _session_key(self, session_id: str | None) -> str:
        return session_id or "default"

    def _get_session(self, session_id: str | None) -> SessionState:
        key = self._session_key(session_id)
        if key not in self._sessions:
            self._sessions[key] = SessionState()
        return self._sessions[key]

    def _reset_ticket_flow(self, session: SessionState) -> None:
        session.awaiting_field = None
        session.ticket_draft = {}
        session.issue_category = None
        session.collecting_ticket = False

    @staticmethod
    def _normalize(message: str) -> str:
        return " ".join(message.lower().strip().split())

    @staticmethod
    def _contains_phrase(normalized: str, phrase: str) -> bool:
        return phrase in normalized

    @classmethod
    def detect_support_category(cls, message: str) -> str | None:
        """Return support issue category if message matches a known issue type."""
        normalized = cls._normalize(message)
        for category, phrases in SUPPORT_ISSUE_PHRASES:
            if any(cls._contains_phrase(normalized, phrase) for phrase in phrases):
                return category
        return None

    @classmethod
    def is_support_intent(cls, message: str) -> bool:
        """True when the message should start support flow (never RAG first)."""
        normalized = cls._normalize(message)
        if normalized in VAGUE_SUPPORT_REQUESTS:
            return True
        if any(cls._contains_phrase(normalized, phrase) for phrase in GENERAL_SUPPORT_PHRASES):
            return True
        if cls.detect_support_category(message):
            return True
        if normalized == "support" or normalized.endswith(" support"):
            return True
        return False

    @classmethod
    def _is_vague_support_request(cls, normalized: str) -> bool:
        if normalized in VAGUE_SUPPORT_REQUESTS:
            return True
        return any(
            normalized == phrase or normalized.startswith(f"{phrase}")
            for phrase in (
                "contact support",
                "open ticket",
                "create ticket",
                "i want to contact support",
            )
        )

    @classmethod
    def _message_describes_issue(cls, message: str, category: str | None) -> bool:
        normalized = cls._normalize(message)
        if cls._is_vague_support_request(normalized):
            return False
        if len(normalized) < 12:
            return False
        if category and category != "general":
            return True
        return len(message.split()) >= 4

    def route(self, message: str, context: dict[str, Any] | None = None) -> Route:
        """Deterministically classify the user message into a route."""
        session: SessionState | None = None
        if context and "session" in context:
            session = context["session"]

        if session and session.collecting_ticket:
            return Route.CREATE_TICKET

        if self.is_support_intent(message):
            return Route.CREATE_TICKET

        normalized = self._normalize(message)
        if normalized in GREETINGS or normalized == "help":
            return Route.CLARIFY

        return Route.ANSWER_FROM_KB

    @staticmethod
    def _is_valid_email(value: str) -> bool:
        return bool(EMAIL_PATTERN.match(value.strip()))

    @staticmethod
    def _next_missing_field(draft: dict[str, str]) -> str | None:
        issue = draft.get("issue", "").strip()
        if len(issue) < 5:
            return "issue"
        if not draft.get("email", "").strip():
            return "email"
        if not draft.get("name", "").strip():
            return "name"
        return None

    def _try_extract_fields(self, message: str, session: SessionState) -> None:
        text = message.strip()
        if not text:
            return

        email_match = EMAIL_IN_TEXT.search(text)
        if email_match and not session.ticket_draft.get("email"):
            candidate = email_match.group(0)
            if self._is_valid_email(candidate):
                session.ticket_draft["email"] = candidate

        normalized = self._normalize(text)
        if session.awaiting_field == "name" and "@" not in text:
            if 2 <= len(text.split()) <= 5 and not self.is_support_intent(text):
                session.ticket_draft["name"] = text
        elif session.awaiting_field == "issue" or not session.ticket_draft.get("issue"):
            if self._message_describes_issue(text, session.issue_category):
                session.ticket_draft["issue"] = text
        elif session.awaiting_field == "email" and "@" in text and not session.ticket_draft.get("email"):
            if self._is_valid_email(text):
                session.ticket_draft["email"] = text

    def _opening_message(self, session: SessionState, missing_field: str) -> str:
        category = session.issue_category or "support"
        if missing_field == "issue":
            return (
                "I can help create a support ticket. "
                "Could you briefly describe the issue you're facing?"
            )
        if missing_field == "email" and category in {"login", "account", "payment"}:
            return (
                "I'm sorry you're facing this issue. I can create a support ticket for you. "
                "Could you share your email address?"
            )
        if missing_field == "email":
            return "What email address should we use to follow up with you?"
        if missing_field == "name":
            return "May I have your full name for the ticket?"
        return "Could you share a few more details so I can complete your support ticket?"

    def _follow_up_prompt(self, field: str) -> str:
        prompts = {
            "issue": "Could you briefly describe the issue you're facing?",
            "email": "What email address should we use to follow up with you?",
            "name": "May I have your full name for the ticket?",
        }
        return prompts[field]

    def _submit_ticket(self, session: SessionState) -> AgentResponse:
        draft = session.ticket_draft
        result = create_ticket(
            name=draft.get("name", ""),
            email=draft.get("email", ""),
            issue=draft.get("issue", ""),
        )
        self._reset_ticket_flow(session)

        if result.success:
            ticket_id = result.data["ticket_id"]
            return AgentResponse(
                answer=(
                    f"Your support ticket has been created successfully. "
                    f"Ticket ID: {ticket_id}. Our team will contact you soon."
                ),
                route=Route.CREATE_TICKET,
                tool_results=[result],
            )

        return AgentResponse(
            answer=(
                "I wasn't able to create your ticket. "
                f"{result.error} Please check your details and try again."
            ),
            route=Route.CREATE_TICKET,
            tool_results=[result],
        )

    def _handle_ticket_collection(
        self, message: str, session: SessionState, *, is_new: bool = False
    ) -> AgentResponse:
        if not session.collecting_ticket:
            session.collecting_ticket = True

        self._try_extract_fields(message, session)
        missing = self._next_missing_field(session.ticket_draft)

        if missing is None:
            return self._submit_ticket(session)

        session.awaiting_field = missing
        if is_new:
            answer = self._opening_message(session, missing)
        elif missing == "email" and not self._is_valid_email(message) and "@" in message:
            answer = "That doesn't look like a valid email address. Please provide a valid email."
        elif (
            missing == "email"
            and session.issue_category in {"login", "account", "payment"}
            and session.ticket_draft.get("issue")
        ):
            answer = (
                "I'm sorry you're facing this issue. I can create a support ticket for you. "
                "Could you share your email address?"
            )
        else:
            answer = self._follow_up_prompt(missing)

        return AgentResponse(answer=answer, route=Route.CREATE_TICKET)

    def _handle_support_intent(self, message: str, session: SessionState) -> AgentResponse:
        category = self.detect_support_category(message) or "general"
        session.issue_category = category

        if self._message_describes_issue(message, category):
            session.ticket_draft["issue"] = message.strip()

        return self._handle_ticket_collection(message, session, is_new=True)

    @staticmethod
    def _sanitize_kb_answer(text: str) -> str:
        """Remove citations and markdown from user-facing KB answers."""
        cleaned = text
        cleaned = re.sub(r"\[Source\s*\d+[^\]]*\]", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\[Source:\s*[^\]]+\]", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
        cleaned = re.sub(r"\*([^*]+)\*", r"\1", cleaned)
        cleaned = re.sub(r"^#+\s*", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"^[-*]\s+", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    def _handle_kb(self, message: str) -> AgentResponse:
        from app.prompts import NOT_FOUND_ANSWER

        result = self._get_kb().answer(message) or {}
        answer = self._sanitize_kb_answer(result.get("answer") or NOT_FOUND_ANSWER)
        sources = [
            SourceCitation(
                file_path=source.get("filename") or source.get("source_path", ""),
                excerpt=source.get("excerpt"),
                score=source.get("score"),
            )
            for source in result.get("sources") or []
        ]
        return AgentResponse(
            answer=answer,
            route=Route.ANSWER_FROM_KB,
            sources=sources,
        )

    def _handle_clarify(self, session: SessionState) -> AgentResponse:
        self._reset_ticket_flow(session)
        return AgentResponse(
            answer=(
                "Hello! I'm the Dwelleo support assistant. I can answer questions about "
                "Dwelleo from our help center, or help you open a support ticket for login, "
                "billing, listings, and account issues. How can I help you today?"
            ),
            route=Route.CLARIFY,
        )

    def run(self, message: str, session_id: str | None = None) -> AgentResponse:
        """Execute the routed workflow and return an answer with sources."""
        session = self._get_session(session_id)
        chosen_route = self.route(message, context={"session": session})

        if session.collecting_ticket:
            return self._handle_ticket_collection(message, session)

        if chosen_route == Route.CREATE_TICKET or self.is_support_intent(message):
            return self._handle_support_intent(message, session)

        if chosen_route == Route.CLARIFY:
            return self._handle_clarify(session)

        return self._handle_kb(message)


def get_agent(settings: Settings | None = None) -> SupportAgent:
    """Factory for a configured support agent instance."""
    return SupportAgent(settings=settings)
