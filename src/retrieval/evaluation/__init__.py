"""Encoder evaluation: schemas, metrics, and the preparation/benchmark flows."""

from retrieval.evaluation.metrics import (
    mrr_at_k,
    ndcg_at_k,
    paired_cluster_bootstrap,
    precision_at_k,
    recall_at_k,
)
from retrieval.evaluation.pipeline import (
    load_cases,
    load_judgments,
    prepare_encoder_judgments,
    run_encoder_benchmark,
)
from retrieval.evaluation.preparation import exact_rankings
from retrieval.evaluation.schemas import (
    ALPHA_GRID,
    EncoderCases,
    EncoderJudgments,
    EvaluationCase,
    JudgmentCandidate,
    JudgmentCase,
)

__all__ = [
    "ALPHA_GRID",
    "EncoderCases",
    "EncoderJudgments",
    "EvaluationCase",
    "JudgmentCandidate",
    "JudgmentCase",
    "exact_rankings",
    "load_cases",
    "load_judgments",
    "mrr_at_k",
    "ndcg_at_k",
    "paired_cluster_bootstrap",
    "precision_at_k",
    "prepare_encoder_judgments",
    "recall_at_k",
    "run_encoder_benchmark",
]
