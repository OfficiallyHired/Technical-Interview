from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict

from retrieval.evaluation.schemas import BOOTSTRAP_SAMPLES, EVALUATION_SEED


def ndcg_at_k(ranking: list[str], grades: dict[str, int], k: int = 10) -> float:
    gains = [grades.get(identifier, 0) for identifier in ranking[:k]]
    dcg = sum(
        (2**grade - 1) / math.log2(position + 2) for position, grade in enumerate(gains)
    )
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(
        (2**grade - 1) / math.log2(position + 2) for position, grade in enumerate(ideal)
    )
    return dcg / idcg if idcg else 0.0


def mrr_at_k(ranking: list[str], grades: dict[str, int], k: int = 10) -> float:
    for position, identifier in enumerate(ranking[:k], start=1):
        if grades.get(identifier, 0) >= 2:
            return 1.0 / position
    return 0.0


def precision_at_k(ranking: list[str], grades: dict[str, int], k: int = 10) -> float:
    if k <= 0:
        return 0.0
    relevant = sum(grades.get(identifier, 0) >= 2 for identifier in ranking[:k])
    return relevant / k


def recall_at_k(ranking: list[str], grades: dict[str, int], k: int = 40) -> float:
    total = sum(grade >= 2 for grade in grades.values())
    if total == 0:
        return 0.0
    found = sum(grades.get(identifier, 0) >= 2 for identifier in ranking[:k])
    return found / total


def paired_cluster_bootstrap(
    left: dict[str, float],
    right: dict[str, float],
    query_profiles: dict[str, str],
    *,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = EVALUATION_SEED,
) -> tuple[float, float]:
    query_ids = sorted(set(left) & set(right))
    profiles: dict[str, list[str]] = defaultdict(list)
    for query_id in query_ids:
        profiles[query_profiles[query_id]].append(query_id)
    profile_ids = sorted(profiles)
    if not profile_ids:
        return 0.0, 0.0
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(samples):
        sampled_queries: list[str] = []
        for _position in profile_ids:
            sampled = rng.choice(profile_ids)
            sampled_queries.extend(profiles[sampled])
        delta = statistics.fmean(
            left[query_id] - right[query_id] for query_id in sampled_queries
        )
        deltas.append(delta)
    deltas.sort()
    lower = deltas[int(0.025 * (samples - 1))]
    upper = deltas[int(0.975 * (samples - 1))]
    return lower, upper


__all__ = [
    "mrr_at_k",
    "ndcg_at_k",
    "paired_cluster_bootstrap",
    "precision_at_k",
    "recall_at_k",
]
