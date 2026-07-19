"""Weighted scoring over a table of requirement matches.

Lifted verbatim out of `alignment.py` so the embedding engine and the graph engine can
share it during the migration. The arithmetic was never the problem -- what a MATCHED
row is worth, and how must-haves are weighted, is unaffected by how the status was
decided -- so it is moved rather than rewritten.

Deliberately a step function (1.0 / 0.5 / 0.0) rather than a continuous score scaled by
confidence: a continuous score is harder to explain, drifts under small ontology edits,
and would make every golden test brittle against changes that alter no status.
"""

from __future__ import annotations

from core import JDRequirement, MatchStatus, RequirementMatch, Settings

_CREDIT: dict[MatchStatus, float] = {
    MatchStatus.MATCHED: 1.0,
    MatchStatus.PARTIAL: 0.5,
    MatchStatus.GAP: 0.0,
}


def overall_score(matches: list[RequirementMatch], settings: Settings) -> float:
    total_weight = 0.0
    earned = 0.0
    for match in matches:
        weight = _effective_weight(match.requirement, settings)
        total_weight += weight
        earned += weight * _CREDIT[match.status]

    if total_weight == 0.0:
        return 0.0
    return 100.0 * earned / total_weight


def coverage(matches: list[RequirementMatch], *, must_have: bool) -> float:
    relevant = [m for m in matches if m.requirement.must_have is must_have]
    if not relevant:
        return 1.0
    matched = sum(1 for m in relevant if m.status is MatchStatus.MATCHED)
    return matched / len(relevant)


def _effective_weight(requirement: JDRequirement, settings: Settings) -> float:
    if requirement.must_have:
        return requirement.weight * settings.must_have_multiplier
    return requirement.weight


__all__ = ["_CREDIT", "_effective_weight", "coverage", "overall_score"]
