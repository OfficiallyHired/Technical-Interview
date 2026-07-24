"""The interface every scoring technique presents to the evaluation harness.

One interface for the ontology engine and every baseline means the confusion matrix,
the false-MATCHED rate and the rank correlation are computed by identical code for all
of them. No per-approach branching in the metrics is what makes the comparison fair --
a baseline cannot be scored more harshly than the system it is a baseline for.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from core import CVAnalysis, JDRequirements, MatchStatus


@dataclass(frozen=True)
class ApproachResult:
    """One technique's output for one CV x JD pair.

    `statuses` maps requirement topic to verdict, and is EMPTY when the technique
    produces no per-requirement verdict at all. Whole-document embedding cosine is the
    case that matters: it returns a single scalar, so it cannot enter a confusion
    matrix under any amount of post-processing. That is a property of the technique
    rather than a gap in the harness, so the interface records it instead of hiding it
    behind a fabricated per-row projection.
    """

    overall_score: float | None
    statuses: dict[str, MatchStatus] = field(default_factory=dict)

    @property
    def scores_requirements(self) -> bool:
        return bool(self.statuses)


class Approach(Protocol):
    name: str

    def run(
        self, cv: CVAnalysis, jd: JDRequirements, cv_text: str = ""
    ) -> ApproachResult: ...


@runtime_checkable
class ScoredApproach(Protocol):
    """An approach whose verdicts come from cutting a continuous score.

    Everything except keyword and llm_judge works this way, and where the cut falls
    decides the entire comparison -- so the cut points are swept rather than chosen.
    Exposing the raw scores lets the sweep evaluate hundreds of candidate thresholds
    against one computation of the expensive part, instead of re-running the approach
    (and, for the embedding baseline, re-reading the vector cache) per candidate.
    """

    name: str
    matched_at: float
    partial_at: float

    def raw_scores(
        self, cv: CVAnalysis, jd: JDRequirements, cv_text: str = ""
    ) -> dict[str, float]: ...


__all__ = ["Approach", "ApproachResult", "ScoredApproach"]
