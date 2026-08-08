from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np


class RelevanceReranker(Protocol):
    def score(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str, *, batch_size: int) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(self.model_name, device="cpu")

    def score(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        self.load()
        if not pairs:
            return np.zeros((0,), dtype=np.float32)
        assert self._model is not None
        values = self._model.predict(
            list(pairs),
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(values, dtype=np.float32).reshape(-1)


__all__ = ["CrossEncoderReranker", "RelevanceReranker"]
