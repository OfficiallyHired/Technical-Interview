from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np


class RetrievalEncoder(Protocol):
    @property
    def dimension(self) -> int: ...

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerRetrievalEncoder:
    def __init__(self, model_name: str, *, dimension: int, batch_size: int) -> None:
        self.model_name = model_name
        self._dimension = dimension
        self.batch_size = batch_size
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(self.model_name, device="cpu")
        dimension_getter = getattr(model, "get_embedding_dimension", None)
        if dimension_getter is None:
            dimension_getter = model.get_sentence_embedding_dimension
        found = dimension_getter()
        if found != self._dimension:
            raise RuntimeError(
                f"Embedding model {self.model_name!r} has dimension {found}; "
                f"expected {self._dimension}"
            )
        self._model = model

    @property
    def dimension(self) -> int:
        return self._dimension

    def _encode(self, texts: Sequence[str], *, query: bool) -> np.ndarray:
        self.load()
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        assert self._model is not None
        method_name = "encode_query" if query else "encode_document"
        method = getattr(self._model, method_name, self._model.encode)
        vectors = method(
            list(texts),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=not query,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, query=False)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, query=True)


__all__ = ["RetrievalEncoder", "SentenceTransformerRetrievalEncoder"]
