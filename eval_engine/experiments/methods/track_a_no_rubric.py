"""A1 — No-rubric direct scoring.

Same LLM, same criterion name, but the prompt just asks for a 1–5 score with
one sentence of justification. No step-by-step rubric. Cheapest ablation.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from eval_engine.experiments.methods.base import BaseMethod, MethodResult, normalize_score


class DirectScore(BaseModel):
    """Minimal structured output for no-rubric direct scoring."""
    score: float = Field(description="Score from 1 to 5")
    justification: str = Field(description="One-sentence justification for the score")


class NoRubricMethod(BaseMethod):
    method_id = "A1"
    applicable_criteria = ["depth", "coherence", "clarity"]

    def __init__(self, llm: Any = None) -> None:
        self._llm = llm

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
            from core.llm import resolve_resilient_llm
            from core.schemas.evaluation_models import ModelName
            llm = resolve_resilient_llm(ModelName.INCEPTION_MERCURY_2, temperature=0.0)

        system_msg = (
            f"You are a technical answer evaluator. Score the candidate answer on "
            f"'{criterion}' from 1 to 5. Provide a one-sentence justification."
        )
        if criterion == "depth":
            system_msg += " Compare depth against the reference answer."
        elif criterion == "clarity":
            system_msg += " Judge how clearly the candidate communicated."
        elif criterion == "coherence":
            system_msg += " Judge the logical progression and organization of ideas."

        human_template = (
            "Question: {question}\n\n"
            "Reference answer: {ground_truth}\n\n"
            "Candidate answer: {answer}"
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_msg),
            ("human", human_template),
        ])

        from eval_engine.experiments.methods.base import TokenHandler
        cb = TokenHandler()
        llm_with_cb = llm.with_config({"callbacks": [cb]})
        chain = prompt | llm_with_cb.with_structured_output(DirectScore)

        start = time.perf_counter()
        result = await chain.ainvoke({
            "question": question,
            "ground_truth": ground_truth,
            "answer": answer,
        })
        elapsed_ms = (time.perf_counter() - start) * 1000

        raw = result.score
        return MethodResult(
            score_raw=round(raw, 4),
            score_normalized=round(normalize_score(raw, 0.0, 5.0), 4),
            raw_output=result.justification,
            intermediate={"prompt_type": "no_rubric_direct"},
            model_name=str(getattr(llm, "model_name", "mercury-2")),
            temperature=0.0,
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens=cb.prompt_tokens,
            completion_tokens=cb.completion_tokens,
        )
