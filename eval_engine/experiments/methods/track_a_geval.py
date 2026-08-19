"""A2 — G-Eval style scoring.

LLM first generates its own chain-of-thought evaluation steps, then scores
using those self-generated steps. Attempts probability-weighted scoring over
{1..5} token logprobs if available, falls back to sampled score otherwise.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from eval_engine.experiments.methods.base import BaseMethod, MethodResult, normalize_score

logger = logging.getLogger("experiments.methods.A2")

_CRITERION_DEFINITIONS = {
    "depth": (
        "How deeply the candidate answer explains the topic compared to the reference. "
        "1 = surface-level fact only, 5 = fully matches or exceeds reference depth with "
        "mechanisms, examples, and trade-offs."
    ),
    "coherence": (
        "How logically organized the candidate answer is. "
        "1 = disorganized jumps and erratic flow, 5 = flawless logical structure."
    ),
    "clarity": (
        "How clearly the candidate communicated. The answer was spoken and transcribed — "
        "ignore formatting. 1 = extremely vague/rambling, 5 = crystal clear and precise."
    ),
}


class EvalSteps(BaseModel):
    """Auto-generated evaluation steps for G-Eval."""
    steps: list[str] = Field(description="3-5 evaluation steps to assess the criterion")


class GEvalScore(BaseModel):
    """Score using self-generated evaluation steps."""
    step_evaluations: list[str] = Field(description="Assessment for each evaluation step")
    score: float = Field(description="Final score from 1 to 5")
    reasoning: str = Field(description="Overall reasoning for the score")


class GEvalMethod(BaseMethod):
    method_id = "A2"
    applicable_criteria = ["depth", "coherence", "clarity"]

    def __init__(self, llm: Any = None) -> None:
        """llm should be an Ollama-backed ChatOpenAI instance for qwen2.5:7b."""
        self._llm = llm
        self._logprobs_available: bool | None = None

    def _ensure_imports(self) -> None:
        repo_root = Path(__file__).resolve().parents[3]
        src_path = str(repo_root / "src")
        if src_path not in sys.path:
            sys.path.insert(0, src_path)

    async def score(
        self,
        question: str,
        ground_truth: str,
        answer: str,
        criterion: str,
        **kwargs: Any,
    ) -> MethodResult:
        self._ensure_imports()

        from langchain_core.prompts import ChatPromptTemplate

        llm = self._llm
        if llm is None:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(
                model="qwen2.5:7b",
                base_url="http://localhost:11434/v1",
                api_key="ollama",
                temperature=0.0,
            )

        criterion_def = _CRITERION_DEFINITIONS.get(criterion, criterion)
        start = time.perf_counter()

        # Step 1: Generate evaluation steps (auto-CoT)
        step_gen_prompt = ChatPromptTemplate.from_messages([
            ("system",
             f"You are an evaluation methodology expert. Given the criterion "
             f"'{criterion}' with definition:\n\n{criterion_def}\n\n"
             f"Generate 3-5 specific, actionable evaluation steps that a judge "
             f"should follow to assess a candidate's answer on this criterion."),
            ("human", "Generate the evaluation steps."),
        ])

        step_chain = step_gen_prompt | llm.with_structured_output(EvalSteps)
        eval_steps = await step_chain.ainvoke({})
        steps_text = "\n".join(f"{i+1}. {s}" for i, s in enumerate(eval_steps.steps))

        # Step 2: Score using the generated steps
        scoring_prompt = ChatPromptTemplate.from_messages([
            ("system",
             f"You are a strict technical answer evaluator. Score the candidate answer "
             f"on '{criterion}' using the following evaluation steps:\n\n{steps_text}\n\n"
             f"For each step, write your assessment. Then provide a final score from 1 to 5.\n\n"
             f"Criterion definition: {criterion_def}"),
            ("human",
             "Question: {question}\n\n"
             "Reference answer (for comparison): {ground_truth}\n\n"
             "Candidate answer: {answer}"),
        ])

        score_chain = scoring_prompt | llm.with_structured_output(GEvalScore)
        geval_result = await score_chain.ainvoke({
            "question": question,
            "ground_truth": ground_truth,
            "answer": answer,
        })

        elapsed_ms = (time.perf_counter() - start) * 1000

        # Note: Ollama + langchain_openai doesn't reliably expose logprobs for
        # structured output. We log the fallback.
        logprobs_used = False
        if self._logprobs_available is None:
            self._logprobs_available = False
            logger.info("Logprobs not available via Ollama structured output — using sampled score")

        raw = geval_result.score
        return MethodResult(
            score_raw=round(raw, 4),
            score_normalized=round(normalize_score(raw, 0.0, 5.0), 4),
            raw_output=geval_result.reasoning,
            intermediate={
                "eval_steps": eval_steps.steps,
                "step_evaluations": geval_result.step_evaluations,
                "logprobs_used": logprobs_used,
                "logprobs_fallback_reason": "Ollama structured output does not expose token logprobs",
            },
            model_name="qwen2.5:7b",
            temperature=0.0,
            latency_ms=round(elapsed_ms, 2),
        )
