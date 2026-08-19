"""B4 — ROUGE-L floor baseline.

Pure lexical overlap. No model required.
Precision → correctness, Recall → completeness (rescaled 0–5).
"""

from __future__ import annotations

import time
from typing import Any

from rouge_score import rouge_scorer

from eval_engine.experiments.methods.base import BaseMethod, MethodResult, normalize_score


class RougeMethod(BaseMethod):
    method_id = "B4"
    applicable_criteria = ["correctness", "completeness"]

    def __init__(self) -> None:
        self._scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    async def score(
        self,
        question: str,
        ground_truth: str,
        answer: str,
        criterion: str,
        **kwargs: Any,
    ) -> MethodResult:
        start = time.perf_counter()
        scores = self._scorer.score(ground_truth, answer)
        rouge_l = scores["rougeL"]
        elapsed_ms = (time.perf_counter() - start) * 1000

        if criterion == "correctness":
            raw = rouge_l.precision * 5.0
        elif criterion == "completeness":
            raw = rouge_l.recall * 5.0
        else:
            raw = rouge_l.fmeasure * 5.0

        return MethodResult(
            score_raw=round(raw, 4),
            score_normalized=round(normalize_score(raw, 0.0, 5.0), 4),
            raw_output=f"ROUGE-L precision={rouge_l.precision:.4f} recall={rouge_l.recall:.4f} f1={rouge_l.fmeasure:.4f}",
            intermediate={
                "rouge_l_precision": rouge_l.precision,
                "rouge_l_recall": rouge_l.recall,
                "rouge_l_fmeasure": rouge_l.fmeasure,
            },
            model_name="rouge-score/rougeL",
            temperature=0.0,
            prompt_tokens=None,
            completion_tokens=None,
            estimated_cost_usd=None,
            latency_ms=round(elapsed_ms, 2),
        )
