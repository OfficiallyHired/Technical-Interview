from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Protocol

import numpy as np

from retrieval.search.models import SearchHit


class VectorSearchBackend(Protocol):
    def search(
        self,
        queries: np.ndarray,
        count: int,
        *,
        allowed_ids: Collection[str] | None = None,
    ) -> list[list[SearchHit]]: ...


class ExactMatrixSearch:
    def __init__(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or len(ids) != matrix.shape[0]:
            raise ValueError("Vector IDs and matrix rows must have the same length")
        self.ids = np.asarray(list(ids), dtype=object)
        self.vectors = np.ascontiguousarray(matrix)
        self._position_by_id = {
            str(identifier): position for position, identifier in enumerate(self.ids)
        }

    def search(
        self,
        queries: np.ndarray,
        count: int,
        *,
        allowed_ids: Collection[str] | None = None,
    ) -> list[list[SearchHit]]:
        query_matrix = np.asarray(queries, dtype=np.float32)
        if query_matrix.ndim == 1:
            query_matrix = query_matrix.reshape(1, -1)
        if query_matrix.shape[1] != self.vectors.shape[1]:
            raise ValueError("Query and corpus embedding dimensions do not match")
        if allowed_ids is None:
            eligible_positions = np.arange(len(self.ids), dtype=np.int64)
        else:
            eligible_positions = np.asarray(
                sorted(
                    self._position_by_id[identifier]
                    for identifier in allowed_ids
                    if identifier in self._position_by_id
                ),
                dtype=np.int64,
            )
        if not len(eligible_positions) or count <= 0:
            return [[] for _ in query_matrix]
        count = min(count, len(eligible_positions))
        scores = query_matrix @ self.vectors.T
        rows: list[list[SearchHit]] = []
        for score_row in scores:
            eligible_scores = score_row[eligible_positions]
            local_positions = np.argpartition(-eligible_scores, count - 1)[:count]
            positions = eligible_positions[local_positions]
            ordered_positions = sorted(
                positions.tolist(),
                key=lambda position: (-float(score_row[position]), str(self.ids[position])),
            )
            rows.append(
                [
                    SearchHit(str(self.ids[position]), float(score_row[position]))
                    for position in ordered_positions
                ]
            )
        return rows


__all__ = ["ExactMatrixSearch", "VectorSearchBackend"]
