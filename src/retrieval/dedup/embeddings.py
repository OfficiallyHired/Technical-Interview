from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol

import numpy as np

from retrieval.dedup.catalog import RecordCatalog
from retrieval.dedup.config import DedupConfig, DedupPaths
from retrieval.dedup.models import QuestionRecord


class TextEncoder(Protocol):
    @property
    def dimension(self) -> int: ...

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerEncoder:
    def __init__(self, config: DedupConfig) -> None:
        self._config = config
        self._model = None
        self._dimension = config.embedding_dimension
        self._batch_size = config.embedding_batch_size

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for semantic deduplication. "
                "Run `uv sync` before initializing the question bank."
            ) from exc
        self._model = SentenceTransformer(self._config.model_name, device="cpu")
        dimension_getter = getattr(self._model, "get_embedding_dimension", None)
        if dimension_getter is None:
            dimension_getter = self._model.get_sentence_embedding_dimension
        dimension = dimension_getter()
        if dimension is None:
            raise RuntimeError(
                f"Embedding model {self._config.model_name!r} did not report a dimension"
            )
        self._dimension = int(dimension)
        if self._dimension != self._config.embedding_dimension:
            raise RuntimeError(
                f"Embedding model {self._config.model_name!r} produced {self._dimension} "
                f"dimensions; expected {self._config.embedding_dimension}"
            )

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        self._load()
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        assert self._model is not None
        vectors = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        return np.asarray(vectors, dtype=np.float32)


class EmbeddingStore:
    def __init__(
        self,
        paths: DedupPaths,
        config: DedupConfig,
        catalog: RecordCatalog,
        encoder: TextEncoder,
    ) -> None:
        self.paths = paths
        self.config = config
        self.catalog = catalog
        self.encoder = encoder
        if encoder.dimension != config.embedding_dimension:
            raise ValueError(
                f"Encoder dimension {encoder.dimension} does not match configured "
                f"dimension {config.embedding_dimension}"
            )

    def get_or_encode(self, records: Sequence[QuestionRecord]) -> None:
        pending: list[QuestionRecord] = []
        for record in records:
            if (
                record.embedding_file is not None
                and record.embedding_model == self.config.model_name
                and record.embedding_preprocessing == self.config.preprocessing_version
                and record.embedding_dimension == self.config.embedding_dimension
            ):
                continue
            cached = self.catalog.cached_embedding(
                record.content_hash,
                self.config.model_name,
                self.config.preprocessing_version,
                self.config.embedding_dimension,
            )
            if cached:
                self.catalog.attach_embedding(
                    record.id,
                    embedding_file=str(cached["embedding_file"]),
                    embedding_row=int(cached["embedding_row"]),
                    model_name=self.config.model_name,
                    preprocessing_version=self.config.preprocessing_version,
                    dimension=self.config.embedding_dimension,
                )
                continue
            pending.append(record)
        if not pending:
            return

        question_vectors = self.encoder.encode([record.question for record in pending])
        answer_vectors = self.encoder.encode(
            [record.answer[: self.config.answer_prefix_chars] for record in pending]
        )
        if question_vectors.shape != (
            len(pending),
            self.config.embedding_dimension,
        ):
            raise RuntimeError(
                f"Unexpected question embedding shape {question_vectors.shape}"
            )
        if answer_vectors.shape != question_vectors.shape:
            raise RuntimeError(
                f"Unexpected answer embedding shape {answer_vectors.shape}"
            )

        batch_ids = sorted({record.batch_id for record in pending})
        shard_name = batch_ids[0] if len(batch_ids) == 1 else "mixed-" + batch_ids[0]
        path = self.paths.embeddings / f"{shard_name}.npz"
        if path.exists():
            suffix = 2
            while path.with_stem(f"{path.stem}-{suffix}").exists():
                suffix += 1
            path = path.with_stem(f"{path.stem}-{suffix}")
        np.savez(
            path,
            ids=np.asarray([record.id for record in pending]),
            question=question_vectors,
            answer=answer_vectors,
        )
        relative = path.relative_to(self.paths.root).as_posix()
        self._load_shard.cache_clear()
        for row, record in enumerate(pending):
            self.catalog.attach_embedding(
                record.id,
                embedding_file=relative,
                embedding_row=row,
                model_name=self.config.model_name,
                preprocessing_version=self.config.preprocessing_version,
                dimension=self.config.embedding_dimension,
            )

    @lru_cache(maxsize=8)
    def _load_shard(self, relative_path: str) -> tuple[np.ndarray, np.ndarray]:
        path = self.paths.root / relative_path
        if not path.exists():
            raise RuntimeError(f"Embedding shard is missing: {path}")
        with np.load(path, allow_pickle=False) as shard:
            question = np.asarray(shard["question"], dtype=np.float32)
            answer = np.asarray(shard["answer"], dtype=np.float32)
        return question, answer

    def vector(self, record: QuestionRecord, *, answer: bool = False) -> np.ndarray:
        if record.embedding_file is None or record.embedding_row is None:
            raise RuntimeError(f"Record {record.id!r} does not have an embedding")
        question_vectors, answer_vectors = self._load_shard(record.embedding_file)
        vectors = answer_vectors if answer else question_vectors
        return vectors[record.embedding_row]

    def vectors(
        self, records: Sequence[QuestionRecord], *, answer: bool = False
    ) -> np.ndarray:
        if not records:
            return np.zeros((0, self.config.embedding_dimension), dtype=np.float32)
        return np.vstack([self.vector(record, answer=answer) for record in records])


class HashingTestEncoder:
    """Small deterministic encoder used by tests and local dry runs."""

    def __init__(self, dimension: int) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        import hashlib

        from retrieval.dedup.normalization import normalized_tokens

        result = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in normalized_tokens(text):
                index = (
                    int.from_bytes(
                        hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(),
                        "big",
                    )
                    % self.dimension
                )
                result[row, index] += 1.0
            norm = float(np.linalg.norm(result[row]))
            if norm:
                result[row] /= norm
        return result
