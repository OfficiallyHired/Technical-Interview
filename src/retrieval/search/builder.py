from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from retrieval.search.catalog import SearchCatalog, build_catalog
from retrieval.search.config import SearchPaths, SearchSettings
from retrieval.search.encoders import (
    RetrievalEncoder,
    SentenceTransformerRetrievalEncoder,
)
from retrieval.search.manifest import (
    INDEX_SCHEMA_VERSION,
    IndexManifest,
    atomic_json,
    file_sha256,
    read_manifest,
    utc_now,
)
from retrieval.search.models import QuestionDocument, VALID_SENIORITY
from retrieval.text import input_fingerprint, normalize_text


class CorpusValidationError(ValueError):
    pass


class IndexVerificationError(RuntimeError):
    pass


def load_corpus(paths: Sequence[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            raise CorpusValidationError(f"Question corpus does not exist: {path}")
        if path.suffix.lower() == ".jsonl":
            values = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            value = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(value, list):
                raise CorpusValidationError(
                    f"{path} is not a canonical JSON array; preprocess it before indexing"
                )
            values = value
        if not all(isinstance(value, dict) for value in values):
            raise CorpusValidationError(f"{path} contains a non-object record")
        records.extend(values)
    validate_records(records)
    return sorted(records, key=lambda record: str(record["id"]))


def validate_records(records: Sequence[dict[str, Any]]) -> None:
    if not records:
        raise CorpusValidationError("The question corpus is empty")
    seen: set[str] = set()
    for position, record in enumerate(records):
        missing = [
            field
            for field in ("id", "question", "answer", "primary_topic", "topics", "seniority")
            if field not in record
        ]
        if missing:
            raise CorpusValidationError(
                f"Record {position} is missing required fields: {', '.join(missing)}"
            )
        identifier = str(record["id"]).strip()
        if not identifier:
            raise CorpusValidationError(f"Record {position} has a blank id")
        if identifier in seen:
            raise CorpusValidationError(f"Duplicate record id: {identifier}")
        seen.add(identifier)
        if not str(record["question"]).strip() or not str(record["answer"]).strip():
            raise CorpusValidationError(f"Record {identifier} has a blank question or answer")
        topics = record["topics"]
        if not isinstance(topics, list) or not topics or not all(
            isinstance(topic, str) and topic.strip() for topic in topics
        ):
            raise CorpusValidationError(f"Record {identifier} has an invalid topics list")
        if not str(record["primary_topic"]).strip():
            raise CorpusValidationError(f"Record {identifier} has a blank primary topic")
        seniority = record["seniority"]
        if not isinstance(seniority, list) or not all(
            isinstance(level, str) and level in VALID_SENIORITY for level in seniority
        ):
            raise CorpusValidationError(f"Record {identifier} has invalid seniority values")


def duplicate_question_count(records: Sequence[dict[str, Any]]) -> int:
    counts = Counter(normalize_text(str(record["question"])) for record in records)
    return sum(1 for count in counts.values() if count > 1)


def build_index(
    inputs: Sequence[Path],
    *,
    settings: SearchSettings | None = None,
    encoder: RetrievalEncoder | None = None,
) -> dict[str, Any]:
    settings = settings or SearchSettings()
    search_paths = SearchPaths(settings.state_dir.resolve())
    records = load_corpus(inputs)
    fingerprint = input_fingerprint(records)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    generation = f"{fingerprint[:16]}-{timestamp}"
    search_paths.generations.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=".building-", dir=search_paths.generations)
    )
    final = search_paths.generation(generation)
    encoder = encoder or SentenceTransformerRetrievalEncoder(
        settings.embedding_model,
        dimension=settings.embedding_dimension,
        batch_size=settings.embedding_batch_size,
    )
    try:
        documents = [
            QuestionDocument.from_raw(record, vector_row)
            for vector_row, record in enumerate(records)
        ]
        embeddings = encoder.encode_documents([document.question for document in documents])
        expected_shape = (len(documents), settings.embedding_dimension)
        if embeddings.shape != expected_shape:
            raise RuntimeError(
                f"Encoder returned {embeddings.shape}; expected {expected_shape}"
            )
        embeddings = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.where(norms == 0.0, 1.0, norms)
        catalog_path = temporary / "catalog.sqlite3"
        embeddings_path = temporary / "question_embeddings.npy"
        build_catalog(catalog_path, documents)
        np.save(embeddings_path, embeddings, allow_pickle=False)
        manifest = IndexManifest(
            generation=generation,
            corpus_fingerprint=fingerprint,
            record_count=len(documents),
            embedding_model=settings.embedding_model,
            reranker_model=settings.reranker_model,
            embedding_dimension=settings.embedding_dimension,
            catalog_sha256=file_sha256(catalog_path),
            embeddings_sha256=file_sha256(embeddings_path),
            created_at=utc_now(),
        )
        (temporary / "manifest.json").write_text(
            manifest.model_dump_json(indent=2), encoding="utf-8"
        )
        verify_generation(temporary, expected_settings=settings)
        os.replace(temporary, final)
        atomic_json(search_paths.current, {"generation": generation})
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return {
        "generation": generation,
        "corpus_fingerprint": fingerprint,
        "record_count": len(records),
        "duplicate_question_groups": duplicate_question_count(records),
        "state_dir": str(search_paths.root),
    }


def current_generation(paths: SearchPaths) -> Path:
    if not paths.current.exists():
        raise IndexVerificationError(f"Retrieval pointer is missing: {paths.current}")
    try:
        pointer = json.loads(paths.current.read_text(encoding="utf-8"))
        generation = str(pointer["generation"])
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise IndexVerificationError("Retrieval pointer is invalid") from exc
    path = paths.generation(generation)
    if not path.is_dir():
        raise IndexVerificationError(f"Retrieval generation is missing: {path}")
    return path


def verify_generation(
    generation_path: Path,
    *,
    expected_settings: SearchSettings | None = None,
) -> IndexManifest:
    manifest_path = generation_path / "manifest.json"
    catalog_path = generation_path / "catalog.sqlite3"
    embeddings_path = generation_path / "question_embeddings.npy"
    try:
        manifest = read_manifest(manifest_path)
    except (OSError, ValueError) as exc:
        raise IndexVerificationError(f"Invalid retrieval manifest: {exc}") from exc
    if manifest.schema_version != INDEX_SCHEMA_VERSION:
        raise IndexVerificationError(
            f"Unsupported retrieval schema {manifest.schema_version!r}"
        )
    for path in (catalog_path, embeddings_path):
        if not path.is_file():
            raise IndexVerificationError(f"Retrieval artifact is missing: {path}")
    if file_sha256(catalog_path) != manifest.catalog_sha256:
        raise IndexVerificationError("Retrieval catalog checksum mismatch")
    if file_sha256(embeddings_path) != manifest.embeddings_sha256:
        raise IndexVerificationError("Retrieval embedding checksum mismatch")
    matrix = np.load(embeddings_path, allow_pickle=False, mmap_mode="r")
    if matrix.shape != (manifest.record_count, manifest.embedding_dimension):
        raise IndexVerificationError(
            f"Embedding matrix shape {matrix.shape} does not match the manifest"
        )
    catalog = SearchCatalog(catalog_path)
    try:
        integrity = catalog.integrity()
        expected_max = manifest.record_count - 1 if manifest.record_count else 0
        if (
            integrity["records"] != manifest.record_count
            or integrity["vector_rows"] != manifest.record_count
            or integrity["min_row"] != 0
            or integrity["max_row"] != expected_max
        ):
            raise IndexVerificationError(
                f"Catalog/vector row mapping is inconsistent: {integrity}"
            )
    finally:
        catalog.close()
    if expected_settings is not None:
        if manifest.embedding_model != expected_settings.embedding_model:
            raise IndexVerificationError("Configured embedding model does not match the index")
        if manifest.reranker_model != expected_settings.reranker_model:
            raise IndexVerificationError("Configured reranker model does not match the index")
        if manifest.embedding_dimension != expected_settings.embedding_dimension:
            raise IndexVerificationError("Configured embedding dimension does not match the index")
    return manifest


def verify_current(settings: SearchSettings | None = None) -> dict[str, Any]:
    settings = settings or SearchSettings()
    path = current_generation(SearchPaths(settings.state_dir.resolve()))
    manifest = verify_generation(path, expected_settings=settings)
    return manifest.model_dump(mode="json")


__all__ = [
    "CorpusValidationError",
    "IndexVerificationError",
    "build_index",
    "current_generation",
    "duplicate_question_count",
    "load_corpus",
    "validate_records",
    "verify_current",
    "verify_generation",
]
