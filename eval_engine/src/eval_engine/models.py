"""Pydantic schemas for evaluation data. No logic, no LangChain/YAML imports."""

from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field


class ModelName(str, Enum):
    """Supported LLM model names for evaluation engine components."""
    GEMINI_FLASH = "gemini-2.0-flash"
    GEMINI_1_5_FLASH = "gemini-1.5-flash"
    GEMINI_1_5_PRO = "gemini-1.5-pro"
    GEMINI_2_0_FLASH = "gemini-2.0-flash"
    GEMINI_PRO = "gemini-pro"
    GEMMA_4_31B = 'gemma-4-31b-it'
    GEMINI_3_5_FLASH = "gemini-3.5-flash"
    GEMINI_3_1_FLASH_LITE = "gemini-3.1-flash-lite"
    GEMMA_4_26B = "gemma-4-26b-a4b-it"


class Claim(BaseModel):
    id: str
    text: str


class ClaimVerdict(BaseModel):
    claim_id: str
    claim_text: str
    supported: bool
    evidence: str | None


class AnswerClaimAssessment(BaseModel):
    answer_claim_id: str
    category: Literal["matched", "contradicted", "irrelevant", "unverified"]
    matched_reference_claim_id: str | None = None
    explanation: str | None = None


class ClaimIntersection(BaseModel):
    assessments: list[AnswerClaimAssessment]


class RubricScore(BaseModel):
    reasoning: str = Field(description="step-by-step justification written before the score")
    score: float = Field(description="score from 1 to 5 per the rubric anchors")


class ClaimBasedScore(BaseModel):
    score: float
    reasoning: str
    details: list[AnswerClaimAssessment] | list[ClaimVerdict] | list[Any] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    question: str
    ground_truth: str
    answer: str
    results: dict[str, RubricScore | ClaimBasedScore]

    def overall(self, weights: dict[str, float] | None = None) -> float:
        """Weighted (or simple) average of all criterion scores."""
        if weights is None:
            scores = [r.score for r in self.results.values()]
            return sum(scores) / len(scores) if scores else 0.0

        total_weight = sum(weights.get(k, 0.0) for k in self.results)
        if total_weight == 0:
            return 0.0
        return sum(
            self.results[k].score * weights.get(k, 0.0)
            for k in self.results
        ) / total_weight
