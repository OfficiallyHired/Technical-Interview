from __future__ import annotations

from collections.abc import Mapping

from parsing.alignment.alignment import ScoreTable
from parsing.alignment.requirement_types import RequirementKind, requirement_kind

from core import (
    Settings,
    get_settings,
    structured_completion,
    ChatModel,
    AlignmentAnalysis,
    MatchStatus,
    RequirementMatch,
    NarrativeResponse,
    NARRATIVE_SYSTEM_PROMPT,
    NARRATIVE_USER_PREFIX,
)

from logs.logger import get_logger
logger = get_logger("narrative")


def _metric(match: RequirementMatch) -> str:
    """How this row was decided, in words the model can actually use.

    The old form fed the LLM `similarity=0.42`, which is meaningless to it and which
    the prompt then had to spend paragraphs telling it not to reinterpret. A traversal
    path is self-explanatory: "matched via pytorch -> python (prereq_implied, 1 hop)"
    says what happened and needs no calibration to read.
    """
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
    # Not a skill and not a gap: only the corroborating pool can have answered it.
    return "a project or education entry (not a listed skill)"


def render_score_table(
    matches: list[RequirementMatch],
    verification_reasons: Mapping[str, str] | None = None,
) -> str:
    reasons = verification_reasons or {}
    lines: list[str] = []
    for index, match in enumerate(matches, start=1):
        kind = "must-have" if match.requirement.must_have else "nice-to-have"
        block = (
            f"{index}. [{kind}] status={match.status.value} "
            f"{_metric(match)} best_match={_best_match(match)}\n"
            f"   requirement: {match.requirement.text}"
        )
        # Two sources, one slot. The legacy engine records its LLM review verdict in a
        # side map; the graph engine writes its reason onto provenance. Both answer the
        # same question, and the prompt should not have to know which engine ran.
        reason = reasons.get(match.requirement.text) or match.provenance.note
        if reason and match.status is not MatchStatus.MATCHED:
            block += (
                f"\n   why not a full match: {reason}\n"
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
        # Nothing to explain, and no way to explain it honestly. Skip the call.
        logger.warning("empty score table; skipping the narrative call")
        return NarrativeResponse()

    logger.info(
        "explaining score table: rows=%d demoted=%d seniority_note=%s",
        len(table.matches),
        len(table.verification_reasons),
        seniority_note is not None,
    )
    rendered = render_score_table(table.matches, table.verification_reasons)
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
) -> AlignmentAnalysis:
    """Assemble the final analysis. Pure merge -- it computes nothing.

    `seniority_note` and `ontology_coverage` were previously computed and then dropped
    at this boundary: the note only ever reached the narrative prompt, and coverage had
    nowhere to go. Both are now part of the response.
    """
    return AlignmentAnalysis(
        matches=table.matches,
        overall_score=table.overall_score,
        must_have_coverage=table.must_have_coverage,
        nice_to_have_coverage=table.nice_to_have_coverage,
        strengths=prose.strengths,
        gaps=prose.gaps,
        recommendations=prose.recommendations,
        seniority_note=seniority_note,
        ontology_coverage=ontology_coverage,
    )


__all__ = [
    "NarrativeResponse",
    "build_alignment",
    "explain",
    "render_score_table",
]
