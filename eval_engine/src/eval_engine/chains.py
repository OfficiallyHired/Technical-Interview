"""Core chains: build_rubric_chain for all four rubric criteria, plus
claim-based scoring helpers for correctness/completeness."""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from eval_engine.models import Claim, ClaimBasedScore, ClaimVerdict, RubricScore
from eval_engine.rubrics import load_rubric


def build_rubric_chain(criterion_name: str, llm) -> Runnable:
    """Build a prompt | llm.with_structured_output(RubricScore) chain for any rubric."""
    rubric = load_rubric(criterion_name)

    # ── System message ──────────────────────────────────────────────────
    anchors_text = "\n".join(
        f"  {level}: {desc}" for level, desc in rubric["anchors"].items()
    )
    system_parts = [
        rubric["instructions"].strip(),
        "",
        "Scoring anchors:",
        anchors_text,
    ]

    # Include stages checklist if present (problem_solving)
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

    # ── Human message (conditionally includes ground_truth) ─────────────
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


# ── Claim-based scoring (no LLM calls — pure aggregation) ──────────────────

async def score_correctness(
    claims: list[Claim], verdicts: list[ClaimVerdict]
) -> ClaimBasedScore:
    """Precision framing: fraction of claims that the answer correctly supports."""
    total = len(claims)
    if total == 0:
        return ClaimBasedScore(
            score=1.0,
            reasoning="No claims to verify — treating as fully correct.",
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
            reasoning="No claims in the reference — treating as fully complete.",
            details=verdicts,
        )
    supported = sum(1 for v in verdicts if v.supported)
    score = supported / total
    return ClaimBasedScore(
        score=round(score * 5, 2),
        reasoning=f"{supported} of {total} reference claims covered (recall = {score:.2%}).",
        details=verdicts,
    )
