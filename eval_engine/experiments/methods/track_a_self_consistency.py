"""A3 — Self-consistency ensemble of A0's rubric prompt.

Runs the production rubric prompt N=5 times at temperature 0.7, returns
mean and stddev. Uses local qwen2.5:7b via Ollama to avoid cloud API budget.
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path
from typing import Any

from eval_engine.experiments.methods.base import BaseMethod, MethodResult, normalize_score


class SelfConsistencyMethod(BaseMethod):
    method_id = "A3"
    applicable_criteria = ["depth", "coherence", "clarity"]

    def __init__(
        self,
        llm: Any = None,
        n_repeats: int = 5,
        temperature: float = 0.7,
    ) -> None:
        """llm should be an Ollama-backed ChatOpenAI for qwen2.5:7b."""
        self._llm = llm
        self._n_repeats = n_repeats
        self._temperature = temperature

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
        repeat_index: int = 0,
        **kwargs: Any,
    ) -> MethodResult:
        """Score a single repeat. The runner calls this N times with repeat_index=0..N-1.

        Each call is a single run at temperature 0.7. The runner aggregates
        mean/stddev across all repeats for the same (example, criterion).
        """
        self._ensure_imports()

        from evaluation.chains import build_combined_rubric_chain

        llm = self._llm
        if llm is None:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(
                model="qwen2.5:7b",
                base_url="http://localhost:11434/v1",
                api_key="ollama",
                temperature=self._temperature,
            )

        invoke_input = {
            "question": question,
            "answer": answer,
            "ground_truth": ground_truth,
        }

        start = time.perf_counter()
        combined = await build_combined_rubric_chain(llm).ainvoke(invoke_input)
        elapsed_ms = (time.perf_counter() - start) * 1000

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
                "repeat_index": repeat_index,
                "all_scores": {
                    "clarity": combined.clarity.score,
                    "coherence": combined.coherence.score,
                    "depth": combined.depth.score,
                },
            },
            model_name="qwen2.5:7b",
            temperature=self._temperature,
            latency_ms=round(elapsed_ms, 2),
        )
