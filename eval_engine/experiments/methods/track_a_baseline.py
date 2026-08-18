"""A0 — Existing rubric-guided LLM baseline.

Calls the production build_combined_rubric_chain() with the production judge
model (mercury-2 with resilient fallback).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

from eval_engine.experiments.methods.base import BaseMethod, MethodResult, normalize_score


class RubricBaselineMethod(BaseMethod):
    method_id = "A0"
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

        from evaluation.chains import build_combined_rubric_chain

        llm = self._llm
        if llm is None:
            from core.llm import resolve_resilient_llm
            from core.schemas.evaluation_models import ModelName
            llm = resolve_resilient_llm(ModelName.INCEPTION_MERCURY_2, temperature=0.0)

        start = time.perf_counter()

        invoke_input = {
            "question": question,
            "answer": answer,
            "ground_truth": ground_truth,
        }

        from eval_engine.experiments.methods.base import TokenHandler
        cb = TokenHandler()
        llm_with_cb = llm.with_config({"callbacks": [cb]})
        combined = await build_combined_rubric_chain(llm_with_cb).ainvoke(invoke_input)
        elapsed_ms = (time.perf_counter() - start) * 1000

        # Extract the score for the requested criterion
        criterion_result = getattr(combined, criterion, None)
        if criterion_result is None:
            return MethodResult(
                error=f"Criterion '{criterion}' not in CombinedRubricScore",
                latency_ms=round(elapsed_ms, 2),
            )

        raw = criterion_result.score
        return MethodResult(
            score_raw=round(raw, 4),
            score_normalized=round(normalize_score(raw, 0.0, 5.0), 4),
            raw_output=criterion_result.reasoning,
            intermediate={
                "all_scores": {
                    "clarity": {"score": combined.clarity.score, "reasoning": combined.clarity.reasoning},
                    "coherence": {"score": combined.coherence.score, "reasoning": combined.coherence.reasoning},
                    "depth": {"score": combined.depth.score, "reasoning": combined.depth.reasoning},
                },
            },
            model_name=str(getattr(llm, "model_name", getattr(llm, "_primary", {}))),
            temperature=0.0,
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens=cb.prompt_tokens,
            completion_tokens=cb.completion_tokens,
        )
