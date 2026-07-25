"""Top-level evaluator — knows all six criteria and orchestrates them."""

import asyncio

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import RunnableParallel

from eval_engine import claims
from eval_engine.chains import build_rubric_chain, score_completeness, score_correctness
from eval_engine.models import EvaluationReport


async def run_evaluation(
    question: str,
    ground_truth: str,
    answer: str,
    llm=None,
) -> EvaluationReport:
    """Score a candidate answer against ground truth on all six criteria."""
    if llm is None:
        llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0)

    # ── Step 1: claim decomposition + verification (sequential) ─────────
    claim_list = await claims.decompose(ground_truth, llm)
    verdicts = await claims.verify(claim_list, answer, llm)

    # ── Step 2: run rubric chains + claim-based scores concurrently ─────
    rubric_parallel = RunnableParallel(
        clarity=build_rubric_chain("clarity", llm),
        coherence=build_rubric_chain("coherence", llm),
        depth=build_rubric_chain("depth", llm),
        problem_solving=build_rubric_chain("problem_solving", llm),
    )

    invoke_input = {
        "question": question,
        "answer": answer,
        "ground_truth": ground_truth,
    }

    rubric_results, correctness, completeness = await asyncio.gather(
        rubric_parallel.ainvoke(invoke_input),
        score_correctness(claim_list, verdicts),
        score_completeness(claim_list, verdicts),
    )

    # ── Step 3: assemble report ─────────────────────────────────────────
    results = {
        "correctness": correctness,
        "completeness": completeness,
        **rubric_results,
    }

    return EvaluationReport(
        question=question,
        ground_truth=ground_truth,
        answer=answer,
        results=results,
    )
