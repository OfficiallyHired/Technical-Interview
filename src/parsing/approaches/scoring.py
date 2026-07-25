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
        """
        if status of JD requirement Matched for user he earn the same weight.
        if its partial he earned 0.5 from the weight.
        if its GAP he earned 0 (nothing).
        """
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
    if score >= matched_at:
        return MatchStatus.MATCHED
    if score >= partial_at:
        return MatchStatus.PARTIAL
    return MatchStatus.GAP


__all__ = ["statuses_to_result", "threshold_status", "weighted_score"]
