from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from question_bank.evaluation.metrics import (
    bcubed_metrics,
    candidate_generation_recall,
    cluster_purity,
    pairwise_cluster_metrics,
    scored_metrics,
)
from question_bank.evaluation.thresholds import (
    select_precision_constrained_threshold,
    threshold_experiment,
)
from question_bank.io import read_jsonl, write_immutable_bytes, write_immutable_json
from question_bank.models import PairEvidence, ReviewLabel


class _DSU:
    def __init__(self, keys: Sequence[str]) -> None:
        self.parent = {key: key for key in keys}

    def find(self, key: str) -> str:
        if self.parent[key] != key:
            self.parent[key] = self.find(self.parent[key])
        return self.parent[key]

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)


def _clusters(
    rows: Sequence[dict[str, Any]], predictions: Mapping[str, bool]
) -> tuple[dict[str, str], dict[str, str]]:
    keys = sorted(
        {key for row in rows for key in (row["left_record_key"], row["right_record_key"])}
    )
    gold = _DSU(keys)
    predicted = _DSU(keys)
    for row in rows:
        if row["label"] == ReviewLabel.DUPLICATE.value:
            gold.union(row["left_record_key"], row["right_record_key"])
        if predictions.get(row["pair_id"], False):
            predicted.union(row["left_record_key"], row["right_record_key"])
    return (
        {key: gold.find(key) for key in keys},
        {key: predicted.find(key) for key in keys},
    )


def evaluate_evidence(
    evidence: Sequence[PairEvidence],
    gold_rows: Sequence[dict[str, Any]],
    *,
    score_feature: str,
) -> dict[str, Any]:
    evidence_by_id = {item.pair_id: item for item in evidence}

    def score(pair_id: str) -> float:
        item = evidence_by_id.get(pair_id)
        if item is None:
            return -1.0
        if score_feature == "exact_match":
            return float(item.exact_match)
        value = item.features.get(score_feature)
        return float(value) if value is not None else -1.0

    development = [row for row in gold_rows if row["split"] == "development"]
    test = [row for row in gold_rows if row["split"] == "test"]
    if not development or not test:
        raise ValueError(
            "Held-out evaluation requires both development and test pairs; "
            "use calibration evaluation for a development-only gold file"
        )
    development_labels = [int(row["label"] == ReviewLabel.DUPLICATE.value) for row in development]
    development_scores = [score(row["pair_id"]) for row in development]
    threshold_rows = threshold_experiment(development_labels, development_scores)
    selected = select_precision_constrained_threshold(threshold_rows)
    gold_duplicates = {
        row["pair_id"]
        for row in gold_rows
        if row["label"] == ReviewLabel.DUPLICATE.value
    }
    result: dict[str, Any] = {
        "schema_version": "dedup-evaluation-v1",
        "score_feature": score_feature,
        "gold_pair_count": len(gold_rows),
        "review_workload_pairs": len(gold_rows),
        "development_pair_count": len(development),
        "test_pair_count": len(test),
        "candidate_pair_count": len(evidence),
        "candidate_generation_recall": candidate_generation_recall(
            gold_duplicates, set(evidence_by_id)
        ),
        "threshold_experiments": threshold_rows,
        "selected_operating_point": selected,
        "semantic_merge_authority": "HUMAN_REVIEW_ONLY",
    }
    if selected is None:
        result.update({"status": "REVIEW_ONLY", "test_metrics": None})
        return result
    threshold = float(selected["threshold"])
    test_labels = [int(row["label"] == ReviewLabel.DUPLICATE.value) for row in test]
    test_scores = [score(row["pair_id"]) for row in test]
    test_metrics = scored_metrics(test_labels, test_scores, threshold)
    predictions = {row["pair_id"]: score(row["pair_id"]) >= threshold for row in gold_rows}
    gold_clusters, predicted_clusters = _clusters(gold_rows, predictions)
    pairwise = pairwise_cluster_metrics(gold_clusters, predicted_clusters)
    test_metrics.update({f"pairwise_{key}": value for key, value in pairwise.items()})
    test_metrics.update(bcubed_metrics(gold_clusters, predicted_clusters))
    test_metrics["cluster_purity"] = cluster_purity(gold_clusters, predicted_clusters)
    result.update({"status": "EVALUATED", "test_metrics": test_metrics})
    return result


def evaluate_calibration_evidence(
    evidence: Sequence[PairEvidence],
    gold_rows: Sequence[dict[str, Any]],
    *,
    score_feature: str,
) -> dict[str, Any]:
    if not gold_rows:
        raise ValueError("Calibration gold cannot be empty")
    if any(row.get("split") != "development" for row in gold_rows):
        raise ValueError("Calibration evaluation accepts development pairs only")

    evidence_by_id = {item.pair_id: item for item in evidence}

    def score(pair_id: str) -> float:
        item = evidence_by_id.get(pair_id)
        if item is None:
            return -1.0
        if score_feature == "exact_match":
            return float(item.exact_match)
        value = item.features.get(score_feature)
        return float(value) if value is not None else -1.0

    labels = [int(row["label"] == ReviewLabel.DUPLICATE.value) for row in gold_rows]
    scores = [score(row["pair_id"]) for row in gold_rows]
    threshold_rows = threshold_experiment(labels, scores)
    selected = select_precision_constrained_threshold(threshold_rows)
    gold_duplicates = {
        row["pair_id"]
        for row in gold_rows
        if row["label"] == ReviewLabel.DUPLICATE.value
    }
    return {
        "schema_version": "dedup-calibration-evaluation-v1",
        "evaluation_scope": "DEVELOPMENT_ONLY",
        "score_feature": score_feature,
        "gold_pair_count": len(gold_rows),
        "review_workload_pairs": len(gold_rows),
        "development_pair_count": len(gold_rows),
        "test_pair_count": 0,
        "candidate_pair_count": len(evidence),
        "candidate_generation_recall": candidate_generation_recall(
            gold_duplicates, set(evidence_by_id)
        ),
        "threshold_experiments": threshold_rows,
        "selected_operating_point": selected,
        "semantic_merge_authority": "HUMAN_REVIEW_ONLY",
        "status": "CALIBRATED" if selected is not None else "REVIEW_ONLY",
        "test_metrics": None,
    }


def write_evaluation_report(directory: Path, metrics: dict[str, Any]) -> None:
    write_immutable_json(directory / "metrics.json", metrics)
    selected = metrics.get("selected_operating_point")
    test = metrics.get("test_metrics")
    lines = [
        "# Deduplication experiment report",
        "",
        f"- Score feature: `{metrics['score_feature']}`",
        f"- Status: `{metrics['status']}`",
        f"- Candidate pairs: {metrics['candidate_pair_count']}",
        f"- Candidate-generation recall: {metrics['candidate_generation_recall']:.4f}",
        "- Semantic merge authority: human review only",
        "",
        "## Selected development operating point",
        "",
    ]
    if selected is None:
        lines.append("No threshold satisfied precision >= 0.98 and Wilson lower bound >= 0.95.")
    else:
        lines.extend(
            [
                "| Threshold | Precision | Recall | F1 | Wilson lower 95% |",
                "|---:|---:|---:|---:|---:|",
                (
                    f"| {selected['threshold']:.6f} | {selected['precision']:.4f} | "
                    f"{selected['recall']:.4f} | {selected['f1']:.4f} | "
                    f"{selected['precision_wilson_lower_95']:.4f} |"
                ),
            ]
        )
    lines.extend(["", "## Held-out test", ""])
    if test is None:
        lines.append("Not evaluated because no qualifying development threshold exists.")
    else:
        lines.extend(
            [
                "| Precision | Recall | F1 | F0.5 | PR-AUC | False positives | False negatives |",
                "|---:|---:|---:|---:|---:|---:|---:|",
                (
                    f"| {test['precision']:.4f} | {test['recall']:.4f} | "
                    f"{test['f1']:.4f} | {test['f0_5']:.4f} | "
                    f"{test['pr_auc']:.4f} | {test['false_positives']} | "
                    f"{test['false_negatives']} |"
                ),
            ]
        )
    write_immutable_bytes(directory / "report.md", ("\n".join(lines) + "\n").encode("utf-8"))


def write_calibration_report(directory: Path, metrics: dict[str, Any]) -> None:
    write_immutable_json(directory / "metrics.json", metrics)
    selected = metrics.get("selected_operating_point")
    lines = [
        "# Deduplication calibration report",
        "",
        "- Evaluation scope: `DEVELOPMENT_ONLY`",
        f"- Score feature: `{metrics['score_feature']}`",
        f"- Status: `{metrics['status']}`",
        f"- Calibration pairs: {metrics['development_pair_count']}",
        f"- Candidate pairs: {metrics['candidate_pair_count']}",
        f"- Candidate-generation recall: {metrics['candidate_generation_recall']:.4f}",
        "- Semantic merge authority: human review only",
        "- Held-out test metrics: intentionally unavailable",
        "",
        "## Selected calibration operating point",
        "",
    ]
    if selected is None:
        lines.append("No threshold satisfied precision >= 0.98 and Wilson lower bound >= 0.95.")
    else:
        lines.extend(
            [
                "| Threshold | Precision | Recall | F1 | Wilson lower 95% |",
                "|---:|---:|---:|---:|---:|",
                (
                    f"| {selected['threshold']:.6f} | {selected['precision']:.4f} | "
                    f"{selected['recall']:.4f} | {selected['f1']:.4f} | "
                    f"{selected['precision_wilson_lower_95']:.4f} |"
                ),
            ]
        )
    lines.extend(
        [
            "",
            "## Held-out test",
            "",
            "Not evaluated. Complete the preserved source benchmark before reporting final test performance.",
        ]
    )
    write_immutable_bytes(directory / "report.md", ("\n".join(lines) + "\n").encode("utf-8"))


def load_gold(path: Path) -> list[dict[str, Any]]:
    rows = list(read_jsonl(path))
    if any(row.get("label") == ReviewLabel.UNCERTAIN.value for row in rows):
        raise ValueError("A frozen benchmark cannot contain UNCERTAIN labels")
    return rows


def load_calibration_gold(path: Path) -> list[dict[str, Any]]:
    rows = load_gold(path)
    if any(row.get("split") != "development" for row in rows):
        raise ValueError("Calibration gold must contain development pairs only")
    return rows


__all__ = [
    "evaluate_calibration_evidence",
    "evaluate_evidence",
    "load_calibration_gold",
    "load_gold",
    "write_calibration_report",
    "write_evaluation_report",
]
