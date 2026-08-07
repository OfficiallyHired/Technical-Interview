"""Core chains: build_rubric_chain for rubric criteria, plus
claim-based scoring helpers for correctness/completeness."""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from evaluation.engine.logger import get_logger
from evaluation.engine.models import (
    AnswerClaimAssessment,
    Claim,
    ClaimBasedScore,
    ClaimIntersection,
    ClaimVerdict,
    CombinedRubricScore,
    RubricScore,
)
from evaluation.engine.rubrics import load_rubric

logger = get_logger(__name__)

UNVERIFIED_COUNTS_AS_INCORRECT: bool = False  # policy flag, see docstring


def build_rubric_chain(criterion_name: str, llm) -> Runnable:
    """Build a prompt | llm.with_structured_output(RubricScore) chain for any rubric."""
    rubric = load_rubric(criterion_name)

    # -- System message ------------------------------------------------------
    anchors_text = "\n".join(
        f"  {level}: {desc}" for level, desc in rubric["anchors"].items()
    )
    system_parts = [
        rubric["instructions"].strip(),
        "",
        "Scoring anchors:",
        anchors_text,
    ]

    # Include stages checklist if present
    if "stages" in rubric:
        system_parts.append("")
        system_parts.append("Reason through each of these stages explicitly:")
        for stage in rubric["stages"]:
            system_parts.append(f"  - {stage}")

    system_parts.append("")
    system_parts.append(
        "Reason step by step in `reasoning` before assigning `score`. "
        "Do not let answer length influence the score. "
        "Score strictly per the anchors given."
    )
    system_msg = "\n".join(system_parts)

    # -- Human message (conditionally includes ground_truth) -----------------
    if rubric.get("uses_ground_truth", False):
        human_template = (
            "Question: {question}\n\n"
            "Reference answer: {ground_truth}\n\n"
            "Candidate answer: {answer}"
        )
    else:
        human_template = (
            "Question: {question}\n\n"
            "Candidate answer: {answer}"
        )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_msg),
        ("human", human_template),
    ])

    return prompt | llm.with_structured_output(RubricScore)

def _rubric_section(criterion_name: str) -> str:
    rubric = load_rubric(criterion_name)
    anchors_text = "\n".join(
        f"    {level}: {desc}" for level, desc in rubric["anchors"].items()
    )
    parts = [
        f"### {criterion_name.upper()}",
        rubric["instructions"].strip(),
        "",
        "  Scoring anchors:",
        anchors_text,
    ]
    if "stages" in rubric:
        parts.append("  Reason through each of these stages explicitly:")
        parts.extend(f"    - {stage}" for stage in rubric["stages"])
    return "\n".join(parts)


def build_combined_rubric_chain(llm) -> Runnable:
    criteria = ["clarity", "coherence", "depth"]
    sections = "\n\n".join(_rubric_section(name) for name in criteria)

    system_msg = (
        "You are a strict technical answer evaluator. Score the candidate answer on "
        "THREE criteria, each defined below with its own anchors.\n\n"
        f"{sections}\n\n"
        "CRITICAL RULE: You MUST evaluate each criterion completely independently. A "
        "poorly worded answer can still have perfect depth. A shallow answer can still "
        "be perfectly clear and coherent. Do not let one criterion's weakness bleed "
        "into another's score. Only the DEPTH criterion compares against the reference "
        "answer; CLARITY and COHERENCE judge the candidate answer on its own terms.\n\n"
        "For each criterion, reason step by step in `reasoning` before assigning `score`. "
        "Do not let answer length influence any score. Score strictly per each criterion's "
        "anchors."
    )
    human_template = (
        "Question: {question}\n\n"
        "Reference answer (for DEPTH comparison only): {ground_truth}\n\n"
        "Candidate answer: {answer}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_msg),
        ("human", human_template),
    ])
    return prompt | llm.with_structured_output(CombinedRubricScore)

# -- Claim-based scoring (no LLM calls -- pure aggregation) -----------------

async def score_correctness_from_intersection(
    answer_claims: list[Claim],
    intersection: ClaimIntersection,
    unverified_counts_as_incorrect: bool | None = None,
) -> ClaimBasedScore:
    """
    Precision, with relevance filtering:
    - 'irrelevant' claims are excluded from both numerator and denominator.
    - 'matched' claims count toward the numerator and denominator.
    - 'contradicted' claims count toward the denominator only.
    - 'unverified' claims are excluded from both numerator and denominator
      (like 'irrelevant') UNLESS UNVERIFIED_COUNTS_AS_INCORRECT is True, in
      which case they count toward the denominator only (like 'contradicted').
    """
    if unverified_counts_as_incorrect is None:
        unverified_counts_as_incorrect = UNVERIFIED_COUNTS_AS_INCORRECT

    matched = sum(1 for a in intersection.assessments if a.category == "matched")
    contradicted = sum(1 for a in intersection.assessments if a.category == "contradicted")
    irrelevant = sum(1 for a in intersection.assessments if a.category == "irrelevant")
    unverified = sum(1 for a in intersection.assessments if a.category == "unverified")

    if unverified_counts_as_incorrect:
        total = matched + contradicted + unverified
        unverified_tag = "(counted as incorrect)"
    else:
        total = matched + contradicted
        unverified_tag = "(excluded)"

    logger.result("correctness.matched", matched)
    logger.result("correctness.contradicted", contradicted)
    logger.result("correctness.irrelevant", irrelevant)
    logger.result("correctness.unverified", unverified)
    logger.result("correctness.total", total)

    if total == 0:
        logger.result("correctness.score", 0.0)
        return ClaimBasedScore(
            score=0.0,
            reasoning="No factual claims in candidate answer to verify correctness.",
            details=intersection.assessments,
        )

    precision = matched / total
    score = round(precision * 5, 2)
    logger.result("correctness.score", score)

    reasoning = (
        f"{matched} matched, {contradicted} contradicted, "
        f"{unverified} unverified {unverified_tag}, {irrelevant} irrelevant (excluded) — "
        f"correctness = {precision:.2%}."
    )

    return ClaimBasedScore(
        score=score,
        reasoning=reasoning,
        details=intersection.assessments,
    )


async def score_completeness_from_intersection(
    ref_claims: list[Claim],
    intersection: ClaimIntersection,
) -> ClaimBasedScore:
    """Recall framing: fraction of reference claims covered by matched answer claims."""
    total = len(ref_claims)
    if total == 0:
        return ClaimBasedScore(
            score=1.0,
            reasoning="No claims in the reference -- treating as fully complete.",
            details=intersection.assessments,
        )

    matched_ref_ids = {
        a.matched_reference_claim_id
        for a in intersection.assessments
        if a.category == "matched" and a.matched_reference_claim_id is not None
    }
    covered = sum(1 for c in ref_claims if c.id in matched_ref_ids)
    recall = covered / total
    score = round(recall * 5, 2)

    return ClaimBasedScore(
        score=score,
        reasoning=f"{covered} of {total} reference claims covered (recall = {recall:.2%}).",
        details=intersection.assessments,
    )


async def score_correctness(
    claims: list[Claim], verdicts: list[ClaimVerdict]
) -> ClaimBasedScore:
    """Precision framing: fraction of claims that the answer correctly supports."""
    total = len(claims)
    if total == 0:
        return ClaimBasedScore(
            score=1.0,
            reasoning="No claims to verify -- treating as fully correct.",
            details=verdicts,
        )
    supported = sum(1 for v in verdicts if v.supported)
    score = supported / total
    return ClaimBasedScore(
        score=round(score * 5, 2),
        reasoning=f"{supported} of {total} claims supported (precision = {score:.2%}).",
        details=verdicts,
    )


async def score_completeness(
    claims: list[Claim], verdicts: list[ClaimVerdict]
) -> ClaimBasedScore:
    """Recall framing: fraction of reference claims covered by the answer."""
    total = len(claims)
    if total == 0:
        return ClaimBasedScore(
            score=1.0,
            reasoning="No claims in the reference -- treating as fully complete.",
            details=verdicts,
        )
    supported = sum(1 for v in verdicts if v.supported)
    score = supported / total
    return ClaimBasedScore(
        score=round(score * 5, 2),
        reasoning=f"{supported} of {total} reference claims covered (recall = {score:.2%}).",
        details=verdicts,
    )
