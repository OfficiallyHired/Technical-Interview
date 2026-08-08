from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from core.schemas.constants import REPO_ROOT

DEFAULT_STATE_DIR = REPO_ROOT / "data" / "AI_QA_DS" / "AI_QA" / "retrieval_state"
_CORPUS_ROOT = REPO_ROOT / "data" / "AI_QA_DS" / "AI_QA"
_CORPUS_CANDIDATES = (
    _CORPUS_ROOT / "Ready DS" / "ai_interview_questions_production.json",
    _CORPUS_ROOT / "ai_interview_questions_production.json",
)
DEFAULT_CORPUS = next(
    (candidate for candidate in _CORPUS_CANDIDATES if candidate.exists()),
    _CORPUS_CANDIDATES[0],
)


class SearchSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RETRIEVAL_",
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    state_dir: Path = DEFAULT_STATE_DIR
    embedding_model: str = "sentence-transformers/multi-qa-mpnet-base-dot-v1"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    embedding_dimension: int = 768
    embedding_batch_size: int = Field(default=32, ge=1)
    reranker_batch_size: int = Field(default=32, ge=1)
    enable_reranker: bool = True
    metadata_candidates: int = Field(default=40, ge=1)
    lexical_candidates: int = Field(default=40, ge=1)
    dense_candidates: int = Field(default=40, ge=1)
    # Six candidates per intent keeps the CPU cross-encoder inside the warm
    # latency budget while candidate generation itself still evaluates 40.
    rerank_candidates: int = Field(default=30, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    metadata_weight: float = Field(default=1.25, gt=0)
    lexical_weight: float = Field(default=1.0, gt=0)
    dense_weight: float = Field(default=1.0, gt=0)
    semantic_duplicate_threshold: float = Field(default=0.94, ge=0, le=1)
    default_limit: int = Field(default=10, ge=1, le=30)
    max_limit: int = Field(default=30, ge=1, le=100)
    model_threads: int = Field(default=8, ge=1)


class SearchPaths:
    def __init__(self, root: Path) -> None:
        self.root = root

    @property
    def generations(self) -> Path:
        return self.root / "generations"

    @property
    def current(self) -> Path:
        return self.root / "CURRENT.json"

    def generation(self, name: str) -> Path:
        return self.generations / name


__all__ = [
    "DEFAULT_CORPUS",
    "DEFAULT_STATE_DIR",
    "SearchPaths",
    "SearchSettings",
]
