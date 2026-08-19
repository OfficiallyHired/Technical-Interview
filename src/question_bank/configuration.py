from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from question_bank.io import sha256_json

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


class EmbeddingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    model_id: str
    revision: str = "main"
    batch_size: int = Field(default=32, ge=1)
    trust_remote_code: bool = False
    config_overrides: dict[str, Any] = Field(default_factory=dict)


class BenchmarkStrata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exact_control: int = Field(default=100, ge=0)
    high_consensus: int = Field(default=200, ge=0)
    semantic_only: int = Field(default=150, ge=0)
    lexical_only: int = Field(default=150, ge=0)
    guarded_hard_negative: int = Field(default=250, ge=0)
    boundary_disagreement: int = Field(default=250, ge=0)
    random_negative: int = Field(default=100, ge=0)

    @property
    def total(self) -> int:
        return sum(self.model_dump().values())


class DeduplicationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repository_root: Path = REPOSITORY_ROOT
    source_directories: list[Path] = Field(
        default_factory=lambda: [
            Path("data/AI_QA_DS/AI_QA/by_source"),
            Path("data/AI_QA_DS/AI_QA/hama_yassen"),
            Path("data/AI_QA_DS/AI_QA/Ready DS"),
        ]
    )
    artifact_root: Path = Path("data/deduplication")
    processed_root: Path = Path("data/processed/question_bank")
    seed: int = 20260806
    fuzzy_top_k: int = Field(default=25, ge=1)
    fuzzy_score_cutoff: float = Field(default=70.0, ge=0.0, le=100.0)
    tfidf_top_k: int = Field(default=40, ge=1)
    embedding_top_k: int = Field(default=50, ge=1)
    cross_encoder_top_k: int = Field(default=50, ge=1)
    cross_encoder_model: str = "cross-encoder/quora-roberta-base"
    cross_encoder_revision: str = "86e2599701ff4f66fba25493db9602f884f73f16"
    cross_encoder_device: Literal["cpu", "cuda", "auto"] = "cuda"
    cross_encoder_batch_size: int = Field(default=8, ge=1)
    cross_encoder_score_chunk_size: int = Field(default=5_000, ge=1)
    answer_min_chars: int = Field(default=120, ge=1)
    answer_max_chars: int = Field(default=3_000, ge=1)
    answer_feature_prefix_chars: int = Field(default=1_000, ge=1)
    review_batch_size: int = Field(default=100, ge=1, le=100)
    double_review_fraction: float = Field(default=0.25, ge=0.0, le=1.0)
    calibration_hard_audit_pairs: int = Field(default=100, ge=0)
    benchmark_max_pairs_per_record: int = Field(default=5, ge=1)
    reviewers: list[str] = Field(
        default_factory=lambda: ["reviewer-01", "reviewer-02"]
    )
    benchmark: BenchmarkStrata = Field(default_factory=BenchmarkStrata)
    source_priority: dict[str, int] = Field(default_factory=dict)
    embedding_models: list[EmbeddingSpec] = Field(
        default_factory=lambda: [
            EmbeddingSpec(
                key="minilm",
                model_id="sentence-transformers/all-MiniLM-L6-v2",
                revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
                batch_size=64,
            ),
            EmbeddingSpec(
                key="mpnet",
                model_id="sentence-transformers/all-mpnet-base-v2",
                revision="e8c3b32edf5434bc2275fc9bab85f82640a19130",
                batch_size=32,
            ),
            EmbeddingSpec(
                key="snowflake",
                model_id="Snowflake/snowflake-arctic-embed-m-v2.0",
                revision="95c2741",
                batch_size=32,
                trust_remote_code=True,
                config_overrides={
                    "use_memory_efficient_attention": False,
                    "unpad_inputs": False,
                },
            ),
        ]
    )

    def resolve(self, value: Path) -> Path:
        return value if value.is_absolute() else (self.repository_root / value).resolve()

    @property
    def source_paths(self) -> list[Path]:
        return [self.resolve(path) for path in self.source_directories]

    @property
    def artifacts_path(self) -> Path:
        return self.resolve(self.artifact_root)

    @property
    def processed_path(self) -> Path:
        return self.resolve(self.processed_root)

    @property
    def fingerprint(self) -> str:
        payload = self.model_dump(mode="json")
        payload["repository_root"] = "."
        return sha256_json(payload)

    def embedding_spec(self, key: str) -> EmbeddingSpec:
        for spec in self.embedding_models:
            if spec.key == key:
                return spec
        choices = ", ".join(spec.key for spec in self.embedding_models)
        raise ValueError(f"Unknown embedding model {key!r}; choose one of {choices}")


def load_config(path: Path | None = None) -> DeduplicationConfig:
    if path is None:
        return DeduplicationConfig()
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        payload = json.loads(text)
    else:
        payload = yaml.safe_load(text)
    if not isinstance(payload, dict):
        raise TypeError(f"Configuration must be a JSON/YAML object: {path}")
    return DeduplicationConfig.model_validate(payload)


__all__ = [
    "REPOSITORY_ROOT",
    "BenchmarkStrata",
    "DeduplicationConfig",
    "EmbeddingSpec",
    "load_config",
]
