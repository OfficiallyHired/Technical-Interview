"""Incremental, human-reviewed question-bank deduplication."""

from retrieval.dedup.config import DedupConfig, DedupPaths
from retrieval.dedup.models import CandidatePair, Decision, QuestionRecord

__all__ = [
    "CandidatePair",
    "Decision",
    "DedupConfig",
    "DedupPaths",
    "QuestionRecord",
]
