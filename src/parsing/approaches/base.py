from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from core import CVAnalysis, JDRequirements, MatchStatus


class Approach(Protocol):
    name: str
    """
    Approach Name:
    1. "keyword": KeywordApproach(),
    2. "fuzzy": FuzzyApproach(),
    3. "bm25": BM25Approach(),
    4. "embedding": EmbeddingApproach(),
    5. "embedding_document": DocumentEmbeddingApproach(),
    6. "llm_judge": LLMJudgeApproach(),
    7. "ontology": OntologyApproach(),
    """

    def run(
        self, cv: CVAnalysis, jd: JDRequirements, cv_text: str = ""
    ) -> ApproachResult: ...


@dataclass(frozen=True)
class ApproachResult:
    overall_score: float | None
    statuses: dict[str, MatchStatus] = field(default_factory=dict)
    """
    {
    "skill_name" : "matched",
    "skill_name" : "partial",
    "skill_name" : "gap",
    ....
    }
    """

    @property
    def scores_requirements(self) -> bool:
        """Approach has details(statuses) or not"""
        return bool(self.statuses)


@runtime_checkable
class ScoredApproach(Protocol):
    name: str
    matched_at: float
    partial_at: float

    def raw_scores(
        self, cv: CVAnalysis, jd: JDRequirements, cv_text: str = ""
    ) -> dict[str, float]: ...

    """
    Get Scores To Align it with Match & Partial Thresholds for numerical approaches.
    """


__all__ = ["Approach", "ApproachResult", "ScoredApproach"]
