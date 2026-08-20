from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from typing import Protocol

from question_bank.io import sha256_text
from question_bank.models import CandidatePair, CandidateSource, PreparedRecord


def ordered_pair(left_record_key: str, right_record_key: str) -> tuple[str, str]:
    if left_record_key == right_record_key:
        raise ValueError("A candidate pair cannot compare a record with itself")
    return tuple(sorted((left_record_key, right_record_key)))  # type: ignore[return-value]


def pair_id(left_record_key: str, right_record_key: str) -> str:
    left, right = ordered_pair(left_record_key, right_record_key)
    return sha256_text(f"{left}\0{right}")


def as_candidate_pair(value: CandidatePair) -> CandidatePair:
    return CandidatePair(
        pair_id=value.pair_id,
        left_record_key=value.left_record_key,
        right_record_key=value.right_record_key,
        candidate_sources=value.candidate_sources,
        exact_match=value.exact_match,
    )


class CandidateGenerator(Protocol):
    name: str

    def generate(self, records: Sequence[PreparedRecord]) -> Iterable[CandidatePair]: ...


class PairScorer(Protocol):
    name: str

    def score(
        self,
        pairs: Sequence[CandidatePair],
        records: Sequence[PreparedRecord],
    ) -> dict[str, float | None]: ...


class CandidateAccumulator:
    def __init__(self) -> None:
        self._pairs: dict[tuple[str, str], dict[str, CandidateSource]] = {}
        self._exact: set[tuple[str, str]] = set()

    def add(
        self,
        left_record_key: str,
        right_record_key: str,
        *,
        method: str,
        rank: int,
        score: float,
        exact: bool = False,
    ) -> None:
        left, right = ordered_pair(left_record_key, right_record_key)
        key = (left, right)
        source = CandidateSource(method=method, rank=rank, score=float(score))
        existing = self._pairs.setdefault(key, {}).get(method)
        if existing is None or (-source.score, source.rank) < (-existing.score, existing.rank):
            self._pairs[key][method] = source
        if exact:
            self._exact.add(key)

    def extend(self, pairs: Iterable[CandidatePair]) -> None:
        for pair in pairs:
            for source in pair.candidate_sources:
                self.add(
                    pair.left_record_key,
                    pair.right_record_key,
                    method=source.method,
                    rank=source.rank,
                    score=source.score,
                    exact=pair.exact_match,
                )

    def pairs(self) -> Iterator[CandidatePair]:
        for left, right in sorted(self._pairs):
            sources = sorted(
                self._pairs[(left, right)].values(),
                key=lambda source: (source.method, source.rank, -source.score),
            )
            yield CandidatePair(
                pair_id=pair_id(left, right),
                left_record_key=left,
                right_record_key=right,
                candidate_sources=sources,
                exact_match=(left, right) in self._exact,
            )


def run_generators(
    records: Sequence[PreparedRecord], generators: Sequence[CandidateGenerator]
) -> list[CandidatePair]:
    accumulator = CandidateAccumulator()
    for generator in generators:
        accumulator.extend(generator.generate(records))
    return list(accumulator.pairs())


__all__ = [
    "CandidateAccumulator",
    "CandidateGenerator",
    "PairScorer",
    "as_candidate_pair",
    "ordered_pair",
    "pair_id",
    "run_generators",
]
