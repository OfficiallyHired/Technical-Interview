from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from question_bank.evaluation.metrics import scored_metrics


def threshold_experiment(
    labels: Sequence[int], scores: Sequence[float], *, max_breakpoints: int = 500
) -> list[dict[str, Any]]:
    if len(labels) != len(scores):
        raise ValueError("Labels and scores must have equal length")
    distinct = sorted({float(score) for score in scores}, reverse=True)
    if len(distinct) > max_breakpoints:
        indexes = sorted(
            {round(index * (len(distinct) - 1) / (max_breakpoints - 1)) for index in range(max_breakpoints)}
        )
        distinct = [distinct[index] for index in indexes]
    return [scored_metrics(labels, scores, threshold) for threshold in distinct]


def select_precision_constrained_threshold(
    rows: Sequence[dict[str, Any]],
    *,
    minimum_precision: float = 0.98,
    minimum_wilson_lower: float = 0.95,
) -> dict[str, Any] | None:
    eligible = [
        row
        for row in rows
        if row["precision"] >= minimum_precision
        and row["precision_wilson_lower_95"] >= minimum_wilson_lower
    ]
    if not eligible:
        return None
    return max(eligible, key=lambda row: (row["recall"], row["precision"], row["threshold"]))


__all__ = ["select_precision_constrained_threshold", "threshold_experiment"]
