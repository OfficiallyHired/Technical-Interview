from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from retrieval.dedup.config import DedupConfig


class SemanticIndex(Protocol):
    @property
    def size(self) -> int: ...

    def add(self, keys: Sequence[int], vectors: np.ndarray) -> None: ...

    def search(
        self, vectors: np.ndarray, count: int
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def remove(self, keys: Sequence[int]) -> None: ...

    def save(self, path: Path) -> None: ...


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


class USearchSemanticIndex:
    def __init__(
        self,
        config: DedupConfig,
        *,
        path: Path | None = None,
    ) -> None:
        try:
            from usearch.index import Index
        except ImportError as exc:
            raise RuntimeError(
                "usearch is required for the persistent semantic index. "
                "Run `uv sync` before initializing the question bank."
            ) from exc
        self.config = config
        self._index = Index(
            ndim=config.embedding_dimension,
            metric="cos",
            dtype="f32",
            connectivity=config.index_connectivity,
            expansion_add=config.index_expansion_add,
            expansion_search=config.index_expansion_search,
        )
        if path is not None and path.exists() and path.stat().st_size:
            self._index.load(str(path))

    @property
    def size(self) -> int:
        return int(len(self._index))

    def add(self, keys: Sequence[int], vectors: np.ndarray) -> None:
        if not keys:
            return
        self._index.add(
            np.asarray(keys, dtype=np.uint64),
            np.asarray(vectors, dtype=np.float32),
            copy=True,
        )

    def search(self, vectors: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
        if self.size == 0 or len(vectors) == 0 or count <= 0:
            rows = len(vectors)
            return (
                np.zeros((rows, 0), dtype=np.uint64),
                np.zeros((rows, 0), dtype=np.float32),
            )
        matches = self._index.search(
            np.asarray(vectors, dtype=np.float32), min(count, self.size)
        )
        keys = np.asarray(matches.keys, dtype=np.uint64)
        distances = np.asarray(matches.distances, dtype=np.float32)
        if keys.ndim == 1:
            keys = keys.reshape(1, -1)
            distances = distances.reshape(1, -1)
        return keys, distances

    def remove(self, keys: Sequence[int]) -> None:
        if keys:
            self._index.remove(np.asarray(keys, dtype=np.uint64))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._index.save(str(path))


class NumpySemanticIndex:
    """Exact in-memory implementation for tests and recall verification."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self._keys = np.zeros((0,), dtype=np.uint64)
        self._vectors = np.zeros((0, dimension), dtype=np.float32)

    @property
    def size(self) -> int:
        return len(self._keys)

    def add(self, keys: Sequence[int], vectors: np.ndarray) -> None:
        incoming_keys = np.asarray(keys, dtype=np.uint64)
        incoming_vectors = np.asarray(vectors, dtype=np.float32)
        if incoming_vectors.shape != (len(incoming_keys), self.dimension):
            raise ValueError("Unexpected vector matrix shape")
        if set(incoming_keys.tolist()) & set(self._keys.tolist()):
            raise ValueError("Duplicate vector key")
        self._keys = np.concatenate((self._keys, incoming_keys))
        self._vectors = np.vstack((self._vectors, incoming_vectors))

    def search(self, vectors: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
        query = np.asarray(vectors, dtype=np.float32)
        if self.size == 0 or count <= 0:
            return (
                np.zeros((len(query), 0), dtype=np.uint64),
                np.zeros((len(query), 0), dtype=np.float32),
            )
        similarities = query @ self._vectors.T
        count = min(count, self.size)
        positions = np.argsort(-similarities, axis=1)[:, :count]
        keys = self._keys[positions]
        distances = 1.0 - np.take_along_axis(similarities, positions, axis=1)
        return keys, distances.astype(np.float32)

    def remove(self, keys: Sequence[int]) -> None:
        removed = set(int(key) for key in keys)
        mask = np.asarray([int(key) not in removed for key in self._keys], dtype=bool)
        self._keys = self._keys[mask]
        self._vectors = self._vectors[mask]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            np.savez(handle, keys=self._keys, vectors=self._vectors)

    @classmethod
    def load(cls, path: Path, dimension: int) -> NumpySemanticIndex:
        instance = cls(dimension)
        with np.load(path, allow_pickle=False) as data:
            instance._keys = np.asarray(data["keys"], dtype=np.uint64)
            instance._vectors = np.asarray(data["vectors"], dtype=np.float32)
        return instance
