"""Top-level evaluator -- knows all five criteria and orchestrates them."""

import asyncio
from typing import Any

from core.llm import resolve_resilient_llm
from core.schemas.evaluation_models import Claim, EvaluationReport, ModelName
from evaluation import claims
from evaluation.chains import (
    build_combined_rubric_chain,
    score_completeness_from_intersection,
    score_correctness_from_intersection,
)
from evaluation.logger import get_logger

logger = get_logger(__name__)


async def run_evaluation(
    main_question: str,
    ground_truth: str,
    combined_answer: str,
    llm: ModelName | str | Any | None = None,
    model_decomposing: ModelName | str | Any | None = None,
    model_correctness_completeness: ModelName | str | Any | None = None,
    model_rubrics: ModelName | str | Any | None = None,
    precomputed_claims: list[Claim] | list[dict] | None = None,
    temperature: float = 0.0,
) -> EvaluationReport:
    """Score a candidate answer against ground truth on all five criteria.

    All five criteria read ``combined_answer`` -- every answer the candidate has
    given for this question so far, joined with blank lines by the caller.

    Cumulative is right for correctness and completeness: a follow-up exists to
    pull out facts the first answer missed, so recall must be measured over the
    whole exchange. It is also right for the rubric, provided the join keeps
    paragraph boundaries intact -- the evaluator then reads a structured
    multi-paragraph response and credits the candidate's strongest explanation,
    instead of scoring communication on whichever short utterance happened to
    land last.
    """
    logger.step("run_evaluation", f"Question: {main_question[:60]}")

    default_llm = (
        resolve_resilient_llm(llm, temperature=temperature)
        if llm is not None
        else resolve_resilient_llm(
            ModelName.INCEPTION_MERCURY_2, temperature=temperature
        )
    )

    llm_decomposing = (
        resolve_resilient_llm(model_decomposing, temperature=temperature)
        if model_decomposing is not None
        else default_llm
    )
    llm_claim_verify = (
        resolve_resilient_llm(model_correctness_completeness, temperature=temperature)
        if model_correctness_completeness is not None
        else default_llm
    )
    llm_rubrics = (
        resolve_resilient_llm(model_rubrics, temperature=temperature)
        if model_rubrics is not None
        else default_llm
    )

    invoke_input = {
        "question": main_question,
        "answer": combined_answer,
        "ground_truth": ground_truth,
    }

    async def _reference_claims() -> list[Claim]:
        if precomputed_claims is not None:
            ref = [Claim(**c) if isinstance(c, dict) else c for c in precomputed_claims]
            logger.info(f"Using {len(ref)} precomputed claims for reference")
            return ref
        ref = await claims.decompose(ground_truth, llm_decomposing)
        logger.result("claims_decomposed", len(ref))
        return ref

    async def _claim_pipeline() -> tuple[list[Claim], list[Claim], Any]:
        # Reference and answer claims are independent -> decompose them in parallel,
        # then intersect (which needs both).
        ref_claims, answer_claims = await asyncio.gather(
            _reference_claims(),
            # use_cache=False: a candidate answer is unique to one turn, so a
            # stored decomposition could never be read again -- it would only
            # grow the ground-truth claim collection with dead rows.
            claims.decompose(combined_answer, llm_claim_verify, use_cache=False),
        )
        intersection = await claims.intersect(
            main_question, ref_claims, answer_claims, llm_claim_verify
        )
        return ref_claims, answer_claims, intersection

    # -- Merged rubric call runs concurrently with the whole claim pipeline --
    rubric, (ref_claims, answer_claims, intersection) = await asyncio.gather(
        build_combined_rubric_chain(llm_rubrics).ainvoke(invoke_input),
        _claim_pipeline(),
    )

    # correctness/completeness are pure-Python counts over the intersection (no LLM)
    correctness = await score_correctness_from_intersection(answer_claims, intersection)
    completeness = await score_completeness_from_intersection(ref_claims, intersection)

    # -- assemble report -------------------------------------------------
    results = {
        "correctness": correctness,
        "completeness": completeness,
        "clarity": rubric.clarity,
        "coherence": rubric.coherence,
        "depth": rubric.depth,
    }

    report = EvaluationReport(
        question=main_question,
        ground_truth=ground_truth,
        answer=combined_answer,
        results=results,
    )

    logger.result("overall_score", f"{report.overall():.2f}")
    return report
