from __future__ import annotations

import re
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from core.schemas.constants import REPO_ROOT

_COLLECTION_NAME = re.compile(r"^[A-Z][A-Za-z0-9_]*$")


class RetrievalSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RETRIEVAL_",
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    repository_root: Path = REPO_ROOT
    weaviate_version: str = "1.38.3"
    weaviate_binary_path: Path = Path(".weaviate/bin")
    weaviate_data_path: Path = Path(".weaviate/data")
    instance_lock_path: Path = Path(".weaviate/instance.lock")
    evaluation_cache_path: Path = Path("data/eval/retrieval/cache")
    weaviate_http_port: int = Field(default=8079, ge=1, le=65535)
    weaviate_grpc_port: int = Field(default=50050, ge=1, le=65535)
    collection_alias: str = "InterviewQuestions"
    generation_collection: str = "InterviewQuestionGenerations"
    question_bank_dir: Path = Path("data/AI_QA_DS/AI_QA/Ready DS")
    max_sequence_length: int = Field(default=512, ge=32)
    embedding_dtype: str = "float32"
    snowflake_batch_size: int = Field(default=32, ge=1)
    qwen_batch_size: int = Field(default=8, ge=1)
    hybrid_alpha: float = Field(default=0.65, ge=0.0, le=1.0)
    candidate_count: int = Field(default=40, ge=1)
    default_limit: int = Field(default=10, ge=1, le=30)
    max_limit: int = Field(default=30, ge=1, le=100)
    model_threads: int = Field(default=8, ge=1)
    connect_timeout_seconds: int = Field(default=30, ge=1)
    query_timeout_seconds: int = Field(default=60, ge=1)
    insert_timeout_seconds: int = Field(default=180, ge=1)

    @model_validator(mode="after")
    def validate_settings(self) -> RetrievalSettings:
        if self.weaviate_http_port == self.weaviate_grpc_port:
            raise ValueError("Weaviate HTTP and gRPC ports must differ")
        if self.default_limit > self.max_limit:
            raise ValueError("default_limit cannot exceed max_limit")
        for value in (self.collection_alias, self.generation_collection):
            if not _COLLECTION_NAME.fullmatch(value):
                raise ValueError(f"Invalid Weaviate collection name: {value}")
        if self.embedding_dtype != "float32":
            raise ValueError("The encoder comparison requires float32")
        return self

    def resolve(self, path: Path) -> Path:
        return path if path.is_absolute() else (self.repository_root / path).resolve()

    @property
    def binary_path(self) -> Path:
        return self.resolve(self.weaviate_binary_path)

    @property
    def data_path(self) -> Path:
        return self.resolve(self.weaviate_data_path)

    @property
    def lock_path(self) -> Path:
        return self.resolve(self.instance_lock_path)

    @property
    def corpus_path(self) -> Path:
        return self.resolve(self.question_bank_dir)

    @property
    def evaluation_cache_dir(self) -> Path:
        return self.resolve(self.evaluation_cache_path)


__all__ = ["RetrievalSettings"]
