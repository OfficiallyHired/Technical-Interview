"""Top-level evaluator -- knows all five criteria and orchestrates them."""

import asyncio

from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import RunnableParallel

from eval_engine import claims
from eval_engine.chains import (
    build_rubric_chain,
    score_completeness_from_intersection,
    score_correctness_from_intersection,
)
from eval_engine.logger import get_logger
from eval_engine.models import Claim, EvaluationReport, ModelName

logger = get_logger(__name__)


def resolve_llm(model: ModelName | str | Any = ModelName.GEMINI_FLASH) -> Any:
    """Resolve ModelName enum, string model name, or LLM instance to a Chat model."""
    if model is None:
        model = ModelName.GEMINI_FLASH

    if isinstance(model, ModelName):
        return ChatGoogleGenerativeAI(model=model.value, temperature=0, max_retries=6)
    elif isinstance(model, str):
        return ChatGoogleGenerativeAI(model=model, temperature=0, max_retries=6)
    return model


async def run_evaluation(
    question: str,
    ground_truth: str,
    answer: str,
    llm: ModelName | str | Any | None = None,
    model_decomposing: ModelName | str | Any | None = None,
    model_correctness_completeness: ModelName | str | Any | None = None,
    model_rubrics: ModelName | str | Any | None = None,
    precomputed_claims: list[Claim] | list[dict] | None = None,
) -> EvaluationReport:
    """Score a candidate answer against ground truth on all five criteria.
    
    Model selection can be controlled per component category via ModelName enum or string:
    - model_decomposing: LLM used for facts decomposing.
    - model_correctness_completeness: LLM used for correctness & completeness (claim verification).
    - model_rubrics: LLM used for clarity, depth, and coherence rubrics.

    If precomputed_claims is provided, decomposition of ground truth is skipped.
    """
    logger.step("run_evaluation", f"Question: {question[:60]}")

    default_llm = resolve_llm(llm) if llm is not None else resolve_llm(ModelName.GEMINI_FLASH)

    llm_decomposing = resolve_llm(model_decomposing) if model_decomposing is not None else default_llm
    llm_claim_verify = resolve_llm(model_correctness_completeness) if model_correctness_completeness is not None else default_llm
    llm_rubrics = resolve_llm(model_rubrics) if model_rubrics is not None else default_llm

    # -- Step 1: claim decomposition + intersection --
    if precomputed_claims is not None:
        ref_claims = [
            Claim(**c) if isinstance(c, dict) else c
            for c in precomputed_claims
        ]
        logger.info(f"Using {len(ref_claims)} precomputed claims for reference")
    else:
        ref_claims = await claims.decompose(ground_truth, llm_decomposing)
        logger.result("claims_decomposed", len(ref_claims))

    answer_claims = await claims.decompose(answer, llm_claim_verify)
    intersection = await claims.intersect(question, ref_claims, answer_claims, llm_claim_verify)

    # -- Step 2: run rubric chains + claim-based scores concurrently -----
    rubric_parallel = RunnableParallel(
        clarity=build_rubric_chain("clarity", llm_rubrics),
        coherence=build_rubric_chain("coherence", llm_rubrics),
        depth=build_rubric_chain("depth", llm_rubrics),
    )

    invoke_input = {
        "question": question,
        "answer": answer,
        "ground_truth": ground_truth,
    }

    rubric_results, correctness, completeness = await asyncio.gather(
        rubric_parallel.ainvoke(invoke_input),
        score_correctness_from_intersection(answer_claims, intersection),
        score_completeness_from_intersection(ref_claims, intersection),
    )

    # -- Step 3: assemble report -----------------------------------------
    results = {
        "correctness": correctness,
        "completeness": completeness,
        **rubric_results,
    }

    report = EvaluationReport(
        question=question,
        ground_truth=ground_truth,
        answer=answer,
        results=results,
    )

    logger.result("overall_score", f"{report.overall():.2f}")
    return report
