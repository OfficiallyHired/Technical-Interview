from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from core import CandidateProfile
from retrieval.search.service import RetrievalService

EvaluationMode = Literal["metadata", "bm25", "dense", "hybrid", "hybrid_rerank"]
MODES: tuple[EvaluationMode, ...] = (
    "metadata",
    "bm25",
    "dense",
    "hybrid",
    "hybrid_rerank",
)


@dataclass
class _Totals:
    relevant: int = 0
    retrieved: int = 0
    ndcg: list[float] = field(default_factory=list)


class RetrievalJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent_position: int = Field(ge=0)
    question_id: str
    relevance: int = Field(ge=0, le=3)
    seniority_appropriate: bool
    gap_suitable: bool
    note: str = ""


class EvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    profile_path: Path
    judgments: list[RetrievalJudgment]


class EvaluationSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cases: list[EvaluationCase]


def load_evaluation_set(path: Path) -> EvaluationSet:
    value = EvaluationSet.model_validate_json(path.read_text(encoding="utf-8"))
    base = path.parent
    for case in value.cases:
        if not case.profile_path.is_absolute():
            case.profile_path = (base / case.profile_path).resolve()
    return value


def _dcg(grades: list[int]) -> float:
    return sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(grades, start=1)
    )


def _ndcg(ranked: list[str], relevance: dict[str, int], k: int) -> float:
    grades = [relevance.get(identifier, 0) for identifier in ranked[:k]]
    ideal = sorted(relevance.values(), reverse=True)[:k]
    denominator = _dcg(ideal)
    return _dcg(grades) / denominator if denominator else 0.0


def evaluate(service: RetrievalService, evaluation: EvaluationSet) -> dict[str, object]:
    totals: dict[EvaluationMode, _Totals] = {mode: _Totals() for mode in MODES}
    case_results: list[dict[str, object]] = []
    for case in evaluation.cases:
        profile = CandidateProfile.model_validate_json(
            case.profile_path.read_text(encoding="utf-8")
        )
        by_intent: dict[int, dict[str, int]] = {}
        for judgment in case.judgments:
            by_intent.setdefault(judgment.intent_position, {})[
                judgment.question_id
            ] = judgment.relevance
        modes: dict[str, object] = {}
        for mode in MODES:
            rankings = service.evaluation_rankings(profile, mode=mode, limit=40)
            recalls: list[float] = []
            ndcgs: list[float] = []
            for position, relevance in by_intent.items():
                relevant = {identifier for identifier, grade in relevance.items() if grade > 0}
                ranked = rankings.get(position, [])
                found = len(relevant.intersection(ranked[:40]))
                if relevant:
                    recalls.append(found / len(relevant))
                    totals[mode].relevant += len(relevant)
                    totals[mode].retrieved += found
                ndcgs.append(_ndcg(ranked, relevance, 10))
            mean_ndcg = sum(ndcgs) / len(ndcgs) if ndcgs else 0.0
            totals[mode].ndcg.append(mean_ndcg)
            modes[mode] = {
                "recall_at_40": sum(recalls) / len(recalls) if recalls else 0.0,
                "ndcg_at_10": mean_ndcg,
            }
        case_results.append({"id": case.id, "modes": modes})
    summary: dict[str, dict[str, float]] = {}
    for mode, values in totals.items():
        relevant_count = values.relevant
        retrieved_count = values.retrieved
        ndcg_values = values.ndcg
        summary[mode] = {
            "recall_at_40": (
                retrieved_count / relevant_count if relevant_count else 0.0
            ),
            "ndcg_at_10": sum(ndcg_values) / len(ndcg_values) if ndcg_values else 0.0,
        }
    hybrid = summary["hybrid"]
    reranked = summary["hybrid_rerank"]
    gates = {
        "candidate_recall": hybrid["recall_at_40"] >= 0.95,
        "hybrid_not_worse_than_single": hybrid["ndcg_at_10"]
        >= max(summary["bm25"]["ndcg_at_10"], summary["dense"]["ndcg_at_10"]),
        "reranker_not_worse_than_hybrid": reranked["ndcg_at_10"]
        >= hybrid["ndcg_at_10"],
    }
    return {"summary": summary, "gates": gates, "cases": case_results}


__all__ = [
    "EvaluationCase",
    "EvaluationMode",
    "EvaluationSet",
    "RetrievalJudgment",
    "evaluate",
    "load_evaluation_set",
]
