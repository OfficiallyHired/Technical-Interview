"""B0 — Existing claim-decomposition + LLM intersect() baseline.

Calls the production pipeline as-is: decompose() + intersect() +
score_correctness/completeness_from_intersection().
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

from eval_engine.experiments.methods.base import BaseMethod, MethodResult, normalize_score


class ClaimBaselineMethod(BaseMethod):
    method_id = "B0"
    applicable_criteria = ["correctness", "completeness"]

    def __init__(self, llm: Any = None) -> None:
        self._llm = llm

    def _ensure_imports(self) -> None:
        """Ensure production src is on path."""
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

        from evaluation.claims import decompose, intersect
        from evaluation.chains import (
            score_correctness_from_intersection,
            score_completeness_from_intersection,
        )

        start = time.perf_counter()

        from eval_engine.experiments.methods.base import TokenHandler
        cb = TokenHandler()

        gt_claims = kwargs.get("gt_claims")
        answer_claims = kwargs.get("answer_claims")
        
        # Decompose both texts if not provided
        llm = self._llm
        if gt_claims is None or answer_claims is None:
            if llm is not None:
                llm_with_cb = llm.with_config({"callbacks": [cb]})
                gt_claims = await decompose(ground_truth, llm_with_cb)
                answer_claims = await decompose(answer, llm_with_cb)
            else:
                gt_claims = await decompose(ground_truth)
                answer_claims = await decompose(answer)
        else:
            # We must convert dicts back into Claim objects if they were loaded from JSON
            from core.schemas.evaluation_models import Claim
            gt_claims = [Claim(**c) if isinstance(c, dict) else c for c in gt_claims]
            answer_claims = [Claim(**c) if isinstance(c, dict) else c for c in answer_claims]

        # Intersect
        if llm is not None:
            llm_with_cb = llm.with_config({"callbacks": [cb]})
            intersection = await intersect(question, gt_claims, answer_claims, llm_with_cb)
        else:
            intersection = await intersect(question, gt_claims, answer_claims)

        # Score
        if criterion == "correctness":
            result = await score_correctness_from_intersection(answer_claims, intersection)
        elif criterion == "completeness":
            result = await score_completeness_from_intersection(gt_claims, intersection)
        else:
            elapsed_ms = (time.perf_counter() - start) * 1000
            return MethodResult(
                error=f"Unsupported criterion for B0: {criterion}",
                latency_ms=round(elapsed_ms, 2),
            )

        elapsed_ms = (time.perf_counter() - start) * 1000

        raw = result.score
        return MethodResult(
            score_raw=round(raw, 4),
            score_normalized=round(normalize_score(raw, 0.0, 5.0), 4),
            raw_output=result.reasoning,
            intermediate={
                "gt_claims": [{"id": c.id, "text": c.text} for c in gt_claims],
                "answer_claims": [{"id": c.id, "text": c.text} for c in answer_claims],
                "assessments": [a.model_dump() for a in intersection.assessments],
            },
            model_name=str(getattr(self._llm, "model_name", "mercury-2")),
            temperature=0.0,
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens=cb.prompt_tokens,
            completion_tokens=cb.completion_tokens,
        )
