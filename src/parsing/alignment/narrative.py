from __future__ import annotations

from core import (
    NARRATIVE_SYSTEM_PROMPT,
    NARRATIVE_USER_PREFIX,
    AlignmentAnalysis,
    ChatModel,
    MatchStatus,
    NarrativeResponse,
    RequirementMatch,
    ScoreTable,
    Settings,
    get_settings,
    structured_completion,
)
from logs.logger import get_logger
from parsing.alignment.requirement_types import RequirementKind, requirement_kind

logger = get_logger("narrative")


def _metric(match: RequirementMatch) -> str:
    if requirement_kind(match.requirement.text) is RequirementKind.DURATION:
        return f"years_ratio={match.confidence:.2f}"
    return f"evidence={match.provenance.explanation}"


def _best_match(match: RequirementMatch) -> str:
    if match.matched_evidence is not None:
        claimed = ", claimed only" if match.matched_evidence.claimed_only else ""
        return (
            f"{match.matched_evidence.name} "
            f"(depth={match.matched_evidence.depth.value}{claimed})"
        )
    if requirement_kind(match.requirement.text) is RequirementKind.DURATION:
        return "the years of experience stated in the CV"
    if match.status is MatchStatus.GAP:
        return "none"
    return "a project or education entry (not a listed skill)"


def render_score_table(matches: list[RequirementMatch]) -> str:
    lines: list[str] = []
    for index, match in enumerate(matches, start=1):
        kind = "must-have" if match.requirement.must_have else "nice-to-have"
        block = (
            f"{index}. [{kind}] status={match.status.value} "
            f"{_metric(match)} best_match={_best_match(match)}\n"
            f"   requirement: {match.requirement.text}"
        )
        if match.provenance.note and match.status is not MatchStatus.MATCHED:
            block += (
                f"\n   why not a full match: {match.provenance.note}\n"
                f"   -> this is the reason for the status. Use it. Do not invent another."
            )
        lines.append(block)
    return "\n".join(lines)


def explain(
    table: ScoreTable,
    settings: Settings | None = None,
    chat_model: ChatModel | None = None,
    seniority_note: str | None = None,
) -> NarrativeResponse:
    settings = settings or get_settings()
    if not table.matches:
        logger.warning("empty score table; skipping the narrative call")
        return NarrativeResponse()
    logger.info(
        "explaining score table: rows=%d seniority_note=%s",
        len(table.matches),
        seniority_note is not None,
    )
    rendered = render_score_table(table.matches)
    context = f"{seniority_note}\n\n" if seniority_note else ""
    return structured_completion(
        system=NARRATIVE_SYSTEM_PROMPT,
        user_content=f"{NARRATIVE_USER_PREFIX}\n\n{context}{rendered}",
        response_model=NarrativeResponse,
        call_name="alignment_narrative",
        settings=settings,
        chat_model=chat_model,
    )


def build_alignment(
    table: ScoreTable,
    prose: NarrativeResponse,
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
        strengths=prose.strengths,
        gaps=prose.gaps,
        recommendations=prose.recommendations,
        seniority_note=seniority_note,
        ontology_coverage=ontology_coverage,
        scope_note=scope_note,
    )


__all__ = ["build_alignment", "explain", "render_score_table"]
