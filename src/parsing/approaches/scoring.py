"""One scoring rule for every approach.

Each baseline decides its own statuses; none of them decides how a status becomes a
score. That arithmetic is the engine's -- must-have weighting and STATUS_CREDIT, reused
from parsing.alignment.scoring -- so a difference in the comparison table reflects a
difference in classification and never a difference in how the total was totted up.
"""

from __future__ import annotations

from core import JDRequirements, MatchStatus, Settings, get_settings
from core.schemas.constants import STATUS_CREDIT
from parsing.alignment.scoring import _effective_weight
from parsing.approaches._text import requirement_text
from parsing.approaches.base import ApproachResult


def weighted_score(
    statuses: dict[str, MatchStatus],
    jd: JDRequirements,
    settings: Settings | None = None,
) -> float:
    """100 * sum(weight * credit) / sum(weight), exactly as the engine computes it."""
    settings = settings or get_settings()
    total = earned = 0.0
    for requirement in jd.requirements:
        status = statuses.get(requirement_text(requirement))
        if status is None:
            continue
        weight = _effective_weight(requirement, settings)
        total += weight
        earned += weight * STATUS_CREDIT[status]
    return 100.0 * earned / total if total else 0.0


def statuses_to_result(
    statuses: dict[str, MatchStatus],
    jd: JDRequirements,
    settings: Settings | None = None,
) -> ApproachResult:
    return ApproachResult(
        overall_score=weighted_score(statuses, jd, settings), statuses=statuses
    )


def threshold_status(
    score: float, matched_at: float, partial_at: float
) -> MatchStatus:
    """The two-threshold rule every similarity baseline shares.

    A continuous score has to be cut into the engine's three statuses somewhere, and
    where it is cut decides the whole comparison -- which is why the cut points are
    swept per approach rather than chosen by hand. See the sweep objective in
    scripts/evaluate.py.
    """
    if score >= matched_at:
        return MatchStatus.MATCHED
    if score >= partial_at:
        return MatchStatus.PARTIAL
    return MatchStatus.GAP


__all__ = ["statuses_to_result", "threshold_status", "weighted_score"]
