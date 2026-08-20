from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from sklearn.metrics import average_precision_score


def wilson_lower_bound(successes: int, total: int, *, z: float = 1.959963984540054) -> float:
    if total <= 0:
        return 0.0
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = proportion + z * z / (2 * total)
    adjustment = z * math.sqrt(
        proportion * (1 - proportion) / total + z * z / (4 * total * total)
    )
    return (center - adjustment) / denominator


def binary_metrics(labels: Sequence[int], predictions: Sequence[int]) -> dict[str, float | int]:
    if len(labels) != len(predictions):
        raise ValueError("Labels and predictions must have equal length")
    tp = sum(label == prediction == 1 for label, prediction in zip(labels, predictions))
    fp = sum(label == 0 and prediction == 1 for label, prediction in zip(labels, predictions))
    fn = sum(label == 1 and prediction == 0 for label, prediction in zip(labels, predictions))
    tn = sum(label == prediction == 0 for label, prediction in zip(labels, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    beta2 = 0.25
    f05 = (
        (1 + beta2) * precision * recall / (beta2 * precision + recall)
        if beta2 * precision + recall
        else 0.0
    )
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f0_5": f05,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "precision_wilson_lower_95": wilson_lower_bound(tp, tp + fp),
    }


def scored_metrics(labels: Sequence[int], scores: Sequence[float], threshold: float) -> dict[str, Any]:
    predictions = [int(score >= threshold) for score in scores]
    result: dict[str, Any] = binary_metrics(labels, predictions)
    result["threshold"] = threshold
    result["pr_auc"] = (
        float(average_precision_score(labels, scores)) if len(set(labels)) > 1 else 0.0
    )
    return result


def candidate_generation_recall(gold_duplicate_pair_ids: set[str], candidate_pair_ids: set[str]) -> float:
    if not gold_duplicate_pair_ids:
        return 0.0
    return len(gold_duplicate_pair_ids & candidate_pair_ids) / len(gold_duplicate_pair_ids)


def pairwise_cluster_metrics(
    gold: Mapping[str, str], predicted: Mapping[str, str]
) -> dict[str, float | int]:
    common = sorted(set(gold) & set(predicted))
    gold_pairs: set[tuple[str, str]] = set()
    predicted_pairs: set[tuple[str, str]] = set()
    for index, left in enumerate(common):
        for right in common[index + 1 :]:
            if gold[left] == gold[right]:
                gold_pairs.add((left, right))
            if predicted[left] == predicted[right]:
                predicted_pairs.add((left, right))
    values = binary_metrics(
        [int(pair in gold_pairs) for pair in sorted(gold_pairs | predicted_pairs)],
        [int(pair in predicted_pairs) for pair in sorted(gold_pairs | predicted_pairs)],
    )
    return values


def bcubed_metrics(gold: Mapping[str, str], predicted: Mapping[str, str]) -> dict[str, float]:
    common = sorted(set(gold) & set(predicted))
    if not common:
        return {"bcubed_precision": 0.0, "bcubed_recall": 0.0, "bcubed_f1": 0.0}
    gold_members: dict[str, set[str]] = defaultdict(set)
    predicted_members: dict[str, set[str]] = defaultdict(set)
    for key in common:
        gold_members[gold[key]].add(key)
        predicted_members[predicted[key]].add(key)
    precisions: list[float] = []
    recalls: list[float] = []
    for key in common:
        overlap = gold_members[gold[key]] & predicted_members[predicted[key]]
        precisions.append(len(overlap) / len(predicted_members[predicted[key]]))
        recalls.append(len(overlap) / len(gold_members[gold[key]]))
    precision = sum(precisions) / len(precisions)
    recall = sum(recalls) / len(recalls)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"bcubed_precision": precision, "bcubed_recall": recall, "bcubed_f1": f1}


def cluster_purity(gold: Mapping[str, str], predicted: Mapping[str, str]) -> float:
    clusters: dict[str, list[str]] = defaultdict(list)
    for key in set(gold) & set(predicted):
        clusters[predicted[key]].append(key)
    total = sum(len(members) for members in clusters.values())
    if not total:
        return 0.0
    correct = sum(
        max(Counter(gold[key] for key in members).values()) for members in clusters.values()
    )
    return correct / total


__all__ = [
    "bcubed_metrics",
    "binary_metrics",
    "candidate_generation_recall",
    "cluster_purity",
    "pairwise_cluster_metrics",
    "scored_metrics",
    "wilson_lower_bound",
]
