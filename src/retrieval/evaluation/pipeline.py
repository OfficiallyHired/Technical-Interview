"""Central orchestrator for the evaluation package.

Re-exports the two top-level evaluation flows so external callers can import
them from a single stable path (`retrieval.evaluation.pipeline`).
"""

from retrieval.evaluation.benchmark import load_judgments, run_encoder_benchmark
from retrieval.evaluation.preparation import load_cases, prepare_encoder_judgments

__all__ = [
    "load_cases",
    "load_judgments",
    "prepare_encoder_judgments",
    "run_encoder_benchmark",
]
