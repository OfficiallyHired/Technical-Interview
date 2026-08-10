from __future__ import annotations  # noqa: EXE002

import os
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

from retrieval.evaluation.metrics import (
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from retrieval.evaluation.schemas import (
    METRIC_DEPTH,
    POOL_DEPTH,
    EncoderJudgments,
    EvaluationCase,
)


def _judgment_maps(
    judgments: EncoderJudgments,
) -> tuple[
    dict[str, dict[str, int]],
    dict[str, dict[str, bool]],
    dict[str, dict[str, bool]],
]:
    grades: dict[str, dict[str, int]] = {}
    seniority: dict[str, dict[str, bool]] = {}
    usable: dict[str, dict[str, bool]] = {}
    for case in judgments.cases:
        grades[case.query_id] = {
            item.question_id: int(item.relevance)
            for item in case.candidates
            if item.relevance is not None
        }
        seniority[case.query_id] = {
            item.question_id: bool(item.seniority_appropriate)
            for item in case.candidates
            if item.seniority_appropriate is not None
        }
        usable[case.query_id] = {
            item.question_id: bool(item.answer_usable)
            for item in case.candidates
            if item.answer_usable is not None
        }
    return grades, seniority, usable


def _query_metrics(
    rankings: dict[str, list[str]], judgments: EncoderJudgments
) -> dict[str, dict[str, float]]:
    grades, seniority, usable = _judgment_maps(judgments)
    metrics: dict[str, dict[str, float]] = {}
    for query_id, ranking in rankings.items():
        top = ranking[:METRIC_DEPTH]
        metrics[query_id] = {
            "ndcg_at_10": ndcg_at_k(ranking, grades[query_id], METRIC_DEPTH),
            "mrr_at_10": mrr_at_k(ranking, grades[query_id], METRIC_DEPTH),
            "precision_at_10": precision_at_k(ranking, grades[query_id], METRIC_DEPTH),
            "recall_at_40_pool_relative": recall_at_k(
                ranking, grades[query_id], POOL_DEPTH
            ),
            "seniority_appropriate_at_10": (
                sum(seniority[query_id].get(identifier, False) for identifier in top)
                / METRIC_DEPTH
            ),
            "usable_answer_at_10": (
                sum(usable[query_id].get(identifier, False) for identifier in top)
                / METRIC_DEPTH
            ),
            "focus_coverage_at_10": float(
                any(grades[query_id].get(identifier, 0) >= 2 for identifier in top)
            ),
            "zero_result": float(not ranking),
        }
    return metrics


def _aggregate_metrics(
    per_query: dict[str, dict[str, float]], query_ids: list[str]
) -> dict[str, float]:
    keys = next(iter(per_query.values())).keys() if per_query else []
    return {
        key: statistics.fmean(per_query[query_id][key] for query_id in query_ids)
        for key in keys
    }


def _system_report(
    rankings: dict[str, list[str]],
    judgments: EncoderJudgments,
    cases_by_id: dict[str, EvaluationCase],
    *,
    split: Literal["dev", "test"],
) -> dict[str, Any]:
    per_query = _query_metrics(rankings, judgments)
    query_ids = [
        query_id
        for query_id in sorted(per_query)
        if cases_by_id[query_id].split == split
    ]
    subgroup_ids: dict[str, list[str]] = defaultdict(list)
    judgment_by_id = {case.query_id: case for case in judgments.cases}
    for query_id in query_ids:
        case = judgment_by_id[query_id]
        subgroup_ids[f"domain:{case.domain}"].append(query_id)
        subgroup_ids[f"seniority:{case.seniority}"].append(query_id)
        subgroup_ids[f"focus_source:{case.focus_source}"].append(query_id)
        words = len(case.query.split())
        bucket = "short" if words < 25 else "medium" if words < 50 else "long"
        subgroup_ids[f"query_length:{bucket}"].append(query_id)
    return {
        "aggregate": _aggregate_metrics(per_query, query_ids),
        "per_query": {query_id: per_query[query_id] for query_id in query_ids},
        "subgroups": {
            subgroup: {
                "query_count": len(ids),
                "metrics": _aggregate_metrics(per_query, ids),
            }
            for subgroup, ids in sorted(subgroup_ids.items())
        },
        "unique_questions_at_10": len(
            {
                identifier
                for query_id in query_ids
                for identifier in rankings[query_id][:METRIC_DEPTH]
            }
        ),
    }


def _write_markdown_report(path: Path, report: dict[str, Any]) -> None:
    winner = report["winner"] or "inconclusive"
    snow = report["production_test"]["snowflake-native"]["aggregate"]
    qwen = report["production_test"]["qwen-native"]["aggregate"]
    lines = [
        "# Encoder Benchmark",
        "",
        f"Outcome: **{winner}**",
        "",
        (
            f"| Model | tuned alpha | nDCG@{METRIC_DEPTH} | MRR@{METRIC_DEPTH} "
            "| p95 latency (ms) | peak RSS (MiB) |"
        ),
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| Snowflake native | {report['selected_alphas']['snowflake-native']:.2f} "
            f"| {snow['ndcg_at_10']:.4f} | {snow['mrr_at_10']:.4f} "
            f"| {report['resources']['snowflake-native']['end_to_end_p95_ms']:.2f} "
            f"| {report['resources']['snowflake-native']['peak_rss_mb']:.1f} |"
        ),
        (
            f"| Qwen native | {report['selected_alphas']['qwen-native']:.2f} "
            f"| {qwen['ndcg_at_10']:.4f} | {qwen['mrr_at_10']:.4f} "
            f"| {report['resources']['qwen-native']['end_to_end_p95_ms']:.2f} "
            f"| {report['resources']['qwen-native']['peak_rss_mb']:.1f} |"
        ),
        "",
        f"Decision reason: {report['decision_reason']}",
        "",
        (
            f"Recall@{POOL_DEPTH} is pool-relative. The 768-dimensional diagnostic is "
            "reported separately and is not used to substitute Qwen-native resources."
        ),
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    os.replace(temporary, path)


__all__ = [
    "_aggregate_metrics",
    "_judgment_maps",
    "_query_metrics",
    "_system_report",
    "_write_markdown_report",
]
