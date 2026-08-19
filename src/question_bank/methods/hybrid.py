from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from question_bank.models import PairEvidence, ReviewLabel


@dataclass(frozen=True, slots=True)
class CascadeThresholds:
    fuzzy_min: float
    tfidf_min: float
    embedding_min: float
    cross_encoder_min: float


def cascade_decision(item: PairEvidence, thresholds: CascadeThresholds) -> ReviewLabel:
    if item.exact_match:
        return ReviewLabel.DUPLICATE
    if item.guards:
        return ReviewLabel.UNCERTAIN
    features = item.features
    tfidf_values = [
        value for name, value in features.items() if name.startswith("tfidf_")
    ]
    embedding_values = [
        value for name, value in features.items() if name.startswith("embedding_")
    ]
    required = (
        features.get("fuzzy_ratio"),
        max((value or 0.0 for value in tfidf_values), default=None),
        max((value or 0.0 for value in embedding_values), default=None),
        features.get("cross_encoder_quora"),
    )
    if any(value is None for value in required):
        return ReviewLabel.UNCERTAIN
    fuzzy_score, tfidf_score, embedding_score, cross_encoder_score = required
    assert fuzzy_score is not None
    assert tfidf_score is not None
    assert embedding_score is not None
    assert cross_encoder_score is not None
    accepted = (
        fuzzy_score >= thresholds.fuzzy_min
        and tfidf_score >= thresholds.tfidf_min
        and embedding_score >= thresholds.embedding_min
        and cross_encoder_score >= thresholds.cross_encoder_min
    )
    # Semantic output is still a review recommendation, never merge authority.
    return ReviewLabel.DUPLICATE if accepted else ReviewLabel.UNCERTAIN


class LogisticDuplicateExperiment:
    def __init__(self, *, random_state: int = 20260806) -> None:
        self.random_state = random_state
        self.feature_names: tuple[str, ...] = ()
        self.model: LogisticRegression | None = None

    def fit(
        self, evidence: Sequence[PairEvidence], labels: Mapping[str, ReviewLabel]
    ) -> LogisticDuplicateExperiment:
        counts = {
            label: sum(value is label for value in labels.values())
            for label in (ReviewLabel.DUPLICATE, ReviewLabel.NOT_DUPLICATE)
        }
        if min(counts.values()) < 100:
            raise ValueError("Logistic experiment requires 100 adjudicated examples per class")
        self.feature_names = tuple(sorted({key for item in evidence for key in item.features}))
        rows: list[list[float]] = []
        targets: list[int] = []
        for item in evidence:
            label = labels.get(item.pair_id)
            if label not in {ReviewLabel.DUPLICATE, ReviewLabel.NOT_DUPLICATE}:
                continue
            rows.append([float(item.features.get(name) or 0.0) for name in self.feature_names])
            targets.append(int(label is ReviewLabel.DUPLICATE))
        self.model = LogisticRegression(
            class_weight="balanced", max_iter=2_000, random_state=self.random_state
        ).fit(np.asarray(rows), np.asarray(targets))
        return self

    def score(self, evidence: Sequence[PairEvidence]) -> dict[str, float]:
        if self.model is None:
            raise RuntimeError("Fit the logistic experiment before scoring")
        rows = np.asarray(
            [
                [float(item.features.get(name) or 0.0) for name in self.feature_names]
                for item in evidence
            ]
        )
        probabilities = self.model.predict_proba(rows)[:, 1]
        return {
            item.pair_id: float(score)
            for item, score in zip(evidence, probabilities, strict=True)
        }


__all__ = ["CascadeThresholds", "LogisticDuplicateExperiment", "cascade_decision"]
