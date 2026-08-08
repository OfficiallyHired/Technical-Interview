from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

INDEX_SCHEMA_VERSION = "retrieval-index-v1"
PREPROCESSING_VERSION = "question-only-v1"


class IndexManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = INDEX_SCHEMA_VERSION
    preprocessing_version: str = PREPROCESSING_VERSION
    generation: str
    corpus_fingerprint: str
    record_count: int
    embedding_model: str
    reranker_model: str
    embedding_dimension: int
    normalized_embeddings: bool = True
    catalog_sha256: str
    embeddings_sha256: str
    created_at: str


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def read_manifest(path: Path) -> IndexManifest:
    return IndexManifest.model_validate_json(path.read_text(encoding="utf-8"))


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


__all__ = [
    "INDEX_SCHEMA_VERSION",
    "PREPROCESSING_VERSION",
    "IndexManifest",
    "atomic_json",
    "file_sha256",
    "read_manifest",
    "utc_now",
]
