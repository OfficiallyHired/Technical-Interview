"""Pydantic schemas for evaluation data. No logic, no LangChain/YAML imports."""

from pydantic import BaseModel, Field


class Claim(BaseModel):
    id: str
    text: str


class ClaimVerdict(BaseModel):
    claim_id: str
    claim_text: str
    supported: bool
    evidence: str | None


class RubricScore(BaseModel):
    reasoning: str = Field(description="step-by-step justification written before the score")
    score: float = Field(description="score from 1 to 5 per the rubric anchors")


class ClaimBasedScore(BaseModel):
    score: float
    reasoning: str
    details: list[ClaimVerdict]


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
