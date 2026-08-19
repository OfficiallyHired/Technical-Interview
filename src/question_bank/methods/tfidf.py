from __future__ import annotations

from collections.abc import Iterable, Sequence
from math import sqrt
from typing import Literal

from question_bank.candidates import CandidateAccumulator
from question_bank.models import CandidatePair, PreparedRecord

TfidfMode = Literal["word", "char", "combined"]


class TfidfCandidateGenerator:
    def __init__(self, mode: TfidfMode, *, top_k: int = 40, min_df: int = 2) -> None:
        self.mode = mode
        self.name = f"tfidf_{mode}_cosine"
        self.top_k = top_k
        self.min_df = min_df

    def _matrix(self, texts: list[str]):
        from scipy.sparse import hstack
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize

        word = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=self.min_df,
            sublinear_tf=True,
            norm="l2",
            lowercase=False,
            token_pattern=r"(?u)\b\w[\w+.#/-]*\b",
        )
        char = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=self.min_df,
            sublinear_tf=True,
            norm="l2",
            lowercase=False,
        )
        if self.mode == "word":
            return word.fit_transform(texts)
        if self.mode == "char":
            return char.fit_transform(texts)
        if self.mode == "combined":
            word_matrix = word.fit_transform(texts)
            char_matrix = char.fit_transform(texts)
            return normalize(
                hstack((word_matrix * sqrt(0.5), char_matrix * sqrt(0.5)), format="csr")
            )
        raise ValueError(f"Unsupported TF-IDF mode: {self.mode}")

    def generate(self, records: Sequence[PreparedRecord]) -> Iterable[CandidatePair]:
        from sklearn.neighbors import NearestNeighbors

        if len(records) < 2:
            return []
        texts = [record.matching_question for record in records]
        matrix = self._matrix(texts)
        neighbour_count = min(self.top_k + 1, len(records))
        neighbours = NearestNeighbors(
            n_neighbors=neighbour_count,
            metric="cosine",
            algorithm="brute",
            n_jobs=1,
        ).fit(matrix)
        distances, indices = neighbours.kneighbors(matrix, return_distance=True)
        accumulator = CandidateAccumulator()
        for position, record in enumerate(records):
            ranked = sorted(
                (
                    (1.0 - float(distance), records[int(index)].record_key, int(index))
                    for distance, index in zip(distances[position], indices[position], strict=True)
                    if int(index) != position
                ),
                key=lambda item: (-item[0], item[1]),
            )[: self.top_k]
            for rank, (score, _key, index) in enumerate(ranked, start=1):
                accumulator.add(
                    record.record_key,
                    records[index].record_key,
                    method=self.name,
                    rank=rank,
                    score=max(0.0, score),
                )
        return accumulator.pairs()


__all__ = ["TfidfCandidateGenerator", "TfidfMode"]
