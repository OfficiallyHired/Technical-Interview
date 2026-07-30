from __future__ import annotations

from core import (
    AlignmentAnalysis,
    MatchStatus,
    ScreeningDecision,
    ScreeningOutcome,
    Settings,
)

_UNASSESSABLE = (
    "The provided profile or job description falls outside the assessable technical "
    "boundaries of our ML/DL matrix. Reason: {scope_note}. Consequently, a fair automated "
    "technical evaluation cannot be conducted."
)
_REJECT = (
    "Based on the deterministic technical alignment against the job requirements, the "
    "profile did not meet the screening threshold. Score: {score:.1f}/100 (Threshold: "
    "{min_score}). Core requirements met: {coverage_pct:.0f}% (Threshold: "
    "{min_coverage_pct:.0f}%). {gap_clause}"
)
_PROCEED = "Candidate meets the technical screening bar and is approved for the mock interview."


def decide_screening(
    alignment: AlignmentAnalysis, settings: Settings
) -> ScreeningDecision:
    """Gate the candidate on the alignment. See the module docstring for the policy."""
    if alignment.overall_score is None:
        return ScreeningDecision(
            outcome=ScreeningOutcome.UNASSESSABLE,
            reason=_UNASSESSABLE.format(scope_note=alignment.scope_note),
            unmet_must_haves=[],
        )
    
    must_have_matches = [m for m in alignment.matches if m.requirement.must_have]
    has_must_haves = bool(must_have_matches)
    unmet_must_haves = [
        m.requirement.topic or m.requirement.text
        for m in must_have_matches
        if m.status is MatchStatus.GAP
    ]
    coverage_pct = 100.0 if not has_must_haves else alignment.must_have_coverage * 100.0

    below_score = alignment.overall_score < settings.screening_min_score
    below_coverage = (
        has_must_haves
        and alignment.must_have_coverage < settings.screening_min_must_have_coverage
    )
    if below_score or below_coverage:
        if unmet_must_haves:
            gap_clause = (
                "Specifically, the following mandatory requirements were not demonstrated "
                f"in the profile: {', '.join(unmet_must_haves)}."
            )
        else:
            gap_clause = (
                "No individual mandatory requirement was left undemonstrated; the shortfall "
                "is in the overall alignment score."
            )
        return ScreeningDecision(
            outcome=ScreeningOutcome.REJECT,
            reason=_REJECT.format(
                score=alignment.overall_score,
                min_score=settings.screening_min_score,
                coverage_pct=coverage_pct,
                min_coverage_pct=settings.screening_min_must_have_coverage * 100.0,
                gap_clause=gap_clause,
            ),
            unmet_must_haves=unmet_must_haves,
        )

    return ScreeningDecision(
        outcome=ScreeningOutcome.PROCEED, reason=_PROCEED, unmet_must_haves=[]
    )


__all__ = ["decide_screening"]