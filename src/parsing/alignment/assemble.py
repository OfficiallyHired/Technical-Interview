from __future__ import annotations

from core import AlignmentAnalysis, ScoreTable, Settings, get_settings
from logs.logger import get_logger

logger = get_logger("alignment_assemble")


def build_alignment(
    table: ScoreTable,
    seniority_note: str | None = None,
    ontology_coverage: float = 0.0,
    settings: Settings | None = None,
) -> AlignmentAnalysis:
    settings = settings or get_settings()
    in_scope = ontology_coverage >= settings.min_ontology_coverage
    scope_note = (
        None
        if in_scope
        else (
            f"Out of scope: the skill graph recognised {ontology_coverage:.0%} of this "
            f"role's requirements, below the {settings.min_ontology_coverage:.0%} "
            "needed to score it. The requirement rows below still stand, but no "
            "overall score is reported -- this role sits outside the domain the "
            "ontology covers, which is not the same as the candidate being unqualified."
        )
    )
    if not in_scope:
        logger.warning(
            "alignment out of scope: ontology_coverage=%.2f < %.2f; withholding score",
            ontology_coverage,
            settings.min_ontology_coverage,
        )
    return AlignmentAnalysis(
        matches=table.matches,
        overall_score=table.overall_score if in_scope else None,
        must_have_coverage=table.must_have_coverage,
        nice_to_have_coverage=table.nice_to_have_coverage,
        seniority_note=seniority_note,
        ontology_coverage=ontology_coverage,
        scope_note=scope_note,
    )


__all__ = ["build_alignment"]
