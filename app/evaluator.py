from typing import Any

from pydantic import BaseModel, Field

from app.agent import AgentResponse


class EvaluationResult(BaseModel):
    """Scores and flags from an offline or CI evaluation run."""

    passed: bool
    hallucination_risk: float = Field(ge=0.0, le=1.0)
    source_coverage: float = Field(ge=0.0, le=1.0)
    notes: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ResponseEvaluator:
    """Evaluate agent responses for grounding, citations, and policy compliance."""

    def evaluate(
        self,
        question: str,
        response: AgentResponse,
        retrieved_chunks: list[dict[str, Any]] | None = None,
    ) -> EvaluationResult:
        """Score a single agent response against retrieval context."""
        raise NotImplementedError

    def evaluate_batch(
        self,
        cases: list[dict[str, Any]],
    ) -> list[EvaluationResult]:
        """Run evaluation over a batch of test cases."""
        raise NotImplementedError
