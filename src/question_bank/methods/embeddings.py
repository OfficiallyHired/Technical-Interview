from __future__ import annotations

import io
import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from question_bank.candidates import CandidateAccumulator
from question_bank.configuration import EmbeddingSpec
from question_bank.io import (
    read_json,
    sha256_json,
    write_immutable_bytes,
    write_immutable_json,
)
from question_bank.models import CandidatePair, PreparedRecord

_PINNED_REVISION = re.compile(r"^[0-9a-f]{7,40}$")


class TextEncoder(Protocol):
    def __call__(self, texts: Sequence[str]) -> np.ndarray: ...


def resolve_model_revision(model_id: str, revision: str) -> str:
    """Resolve aliases such as ``main`` before they become artifact identity."""
    if _PINNED_REVISION.fullmatch(revision):
        return revision
    try:
        from huggingface_hub import model_info

        resolved = model_info(model_id, revision=revision).sha
    except Exception as exc:
        raise RuntimeError(
            f"Could not resolve immutable revision for {model_id}@{revision}. "
            "Connect once or configure a commit hash."
        ) from exc
    if not resolved or not _PINNED_REVISION.fullmatch(resolved):
        raise RuntimeError(f"Hugging Face returned an invalid revision for {model_id}")
    return resolved


class SentenceTransformerEncoder:
    def __init__(self, spec: EmbeddingSpec, revision: str) -> None:
        self.spec = spec
        self.revision = revision
        self._model: Any | None = None

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            torch.manual_seed(42)
            self._model = SentenceTransformer(
                self.spec.model_id,
                revision=self.revision,
                trust_remote_code=self.spec.trust_remote_code,
                device="cpu",
                model_kwargs={"torch_dtype": torch.float32},
                config_kwargs=dict(self.spec.config_overrides),
            )
            if hasattr(self._model, "eval"):
                self._model.eval()
        model = self._model
        assert model is not None
        raw = model.encode(
            list(texts),
            batch_size=self.spec.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        vectors = np.asarray(raw, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise RuntimeError(f"Unexpected embedding shape: {vectors.shape}")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(vectors).all() or np.any(norms <= 0):
            raise RuntimeError("Embedding model returned invalid vectors")
        return np.asarray(vectors / norms, dtype=np.float32)


def _npy_bytes(vectors: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, vectors, allow_pickle=False)
    return buffer.getvalue()


class EmbeddingCandidateGenerator:
    def __init__(
        self,
        spec: EmbeddingSpec,
        *,
        dataset_fingerprint: str,
        preprocessing_fingerprint: str,
        cache_root: Path,
        top_k: int = 50,
        block_size: int = 256,
        encoder_factory: Callable[[EmbeddingSpec, str], TextEncoder] | None = None,
    ) -> None:
        self.spec = spec
        self.top_k = top_k
        self.block_size = block_size
        self.dataset_fingerprint = dataset_fingerprint
        self.preprocessing_fingerprint = preprocessing_fingerprint
        self.revision = resolve_model_revision(spec.model_id, spec.revision)
        self.model_fingerprint = sha256_json(
            {
                "model_id": spec.model_id,
                "revision": self.revision,
                "symmetric_question_encoding": True,
                "normalization": "l2",
            }
        )
        self.name = f"embedding_{spec.key}_cosine"
        self.cache_directory = (
            cache_root / dataset_fingerprint[:16] / self.model_fingerprint[:16]
        )
        self._encoder_factory = encoder_factory or SentenceTransformerEncoder

    def _vectors(self, records: Sequence[PreparedRecord]) -> np.ndarray:
        vectors_path = self.cache_directory / "question_vectors.npy"
        manifest_path = self.cache_directory / "manifest.json"
        expected = {
            "schema_version": "question-embedding-cache-v1",
            "dataset_fingerprint": self.dataset_fingerprint,
            "preprocessing_fingerprint": self.preprocessing_fingerprint,
            "model_id": self.spec.model_id,
            "resolved_revision": self.revision,
            "model_fingerprint": self.model_fingerprint,
            "record_keys": [record.record_key for record in records],
        }
        if vectors_path.exists() or manifest_path.exists():
            if not vectors_path.exists() or not manifest_path.exists():
                raise RuntimeError(f"Incomplete embedding cache: {self.cache_directory}")
            if read_json(manifest_path) != expected:
                raise RuntimeError(f"Embedding cache manifest mismatch: {manifest_path}")
            vectors = np.load(vectors_path, allow_pickle=False)
        else:
            encoder = self._encoder_factory(self.spec, self.revision)
            vectors = np.asarray(
                encoder([record.display_question for record in records]), dtype=np.float32
            )
            write_immutable_bytes(vectors_path, _npy_bytes(vectors))
            write_immutable_json(manifest_path, expected)
        if vectors.ndim != 2 or vectors.shape[0] != len(records):
            raise RuntimeError("Cached embedding matrix does not match the record catalog")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms <= 0) or not np.isfinite(vectors).all():
            raise RuntimeError("Cached embedding matrix contains invalid vectors")
        return np.asarray(vectors / norms, dtype=np.float32)

    def generate(self, records: Sequence[PreparedRecord]) -> Iterable[CandidatePair]:
        if len(records) < 2:
            return []
        vectors = self._vectors(records)
        accumulator = CandidateAccumulator()
        neighbor_count = min(self.top_k, len(records) - 1)
        for start in range(0, len(records), self.block_size):
            end = min(start + self.block_size, len(records))
            scores = vectors[start:end] @ vectors.T
            for local_index, row in enumerate(scores):
                source_index = start + local_index
                row[source_index] = -np.inf
                partition = np.argpartition(row, -neighbor_count)[-neighbor_count:]
                ordered = sorted(
                    partition.tolist(),
                    key=lambda index: (-float(row[index]), records[index].record_key),
                )
                for rank, target_index in enumerate(ordered, start=1):
                    accumulator.add(
                        records[source_index].record_key,
                        records[target_index].record_key,
                        method=self.name,
                        rank=rank,
                        score=float(row[target_index]),
                    )
        return accumulator.pairs()


__all__ = [
    "EmbeddingCandidateGenerator",
    "SentenceTransformerEncoder",
    "TextEncoder",
    "resolve_model_revision",
]
