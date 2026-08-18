"""B3 — BERTScore.

Token-level contextual embedding precision/recall/F1 between candidate answer
and ground truth using roberta-large backbone.
Precision → correctness, Recall → completeness (rescaled 0–5).
"""

from __future__ import annotations

import hashlib
import time
from typing import Any

from eval_engine.experiments.methods.base import BaseMethod, MethodResult, normalize_score


class BERTScoreMethod(BaseMethod):
    method_id = "B3"
    applicable_criteria = ["correctness", "completeness"]

    def __init__(self, model_type: str = "D:/models/roberta-base-squad2") -> None:
        self._model_type = model_type
        # Lazy-load the scorer to avoid heavy import at module level
        self._scorer = None
        self._model_hash: str | None = None

    def _ensure_scorer(self) -> None:
        if self._scorer is not None:
            return
        from bert_score import BERTScorer
        # rescale_with_baseline=False because local paths don't have baseline files
        # num_layers=12 prevents KeyError lookup in bert_score's internal mapping
        self._scorer = BERTScorer(model_type=self._model_type, rescale_with_baseline=False, num_layers=12)
        # Log model hash for reproducibility
        self._model_hash = hashlib.md5(self._model_type.encode()).hexdigest()[:8]

    async def score(
        self,
        question: str,
        ground_truth: str,
        answer: str,
        criterion: str,
        **kwargs: Any,
    ) -> MethodResult:
        self._ensure_scorer()
        assert self._scorer is not None

        start = time.perf_counter()
        # BERTScorer expects lists
        P, R, F1 = self._scorer.score([answer], [ground_truth])
        elapsed_ms = (time.perf_counter() - start) * 1000

        precision = P.item()
        recall = R.item()
        f1 = F1.item()

        # Clamp to [0,1] — rescaled BERTScore can occasionally go slightly negative
        precision = max(0.0, min(1.0, precision))
        recall = max(0.0, min(1.0, recall))
        f1 = max(0.0, min(1.0, f1))

        if criterion == "correctness":
            raw = precision * 5.0
        elif criterion == "completeness":
            raw = recall * 5.0
        else:
            raw = f1 * 5.0

        return MethodResult(
            score_raw=round(raw, 4),
            score_normalized=round(normalize_score(raw, 0.0, 5.0), 4),
            raw_output=f"BERTScore({self._model_type}) P={precision:.4f} R={recall:.4f} F1={f1:.4f}",
            intermediate={
                "bertscore_precision": round(precision, 4),
                "bertscore_recall": round(recall, 4),
                "bertscore_f1": round(f1, 4),
                "model_type": self._model_type,
                "model_hash": self._model_hash,
            },
            model_name=f"bert-score/{self._model_type}",
            temperature=0.0,
            prompt_tokens=None,
            completion_tokens=None,
            estimated_cost_usd=None,
            latency_ms=round(elapsed_ms, 2),
        )
