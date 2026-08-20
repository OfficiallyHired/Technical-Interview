from __future__ import annotations

from collections.abc import Iterable, Sequence

from question_bank.candidates import CandidateAccumulator
from question_bank.models import CandidatePair, PreparedRecord


class FuzzyCandidateGenerator:
    name = "fuzzy_ratio"

    def __init__(self, *, top_k: int = 25, score_cutoff: float = 70.0) -> None:
        self.top_k = top_k
        self.score_cutoff = score_cutoff

    def generate(self, records: Sequence[PreparedRecord]) -> Iterable[CandidatePair]:
        try:
            from rapidfuzz import fuzz, process
        except ImportError as exc:
            raise RuntimeError("RapidFuzz is required for fuzzy candidates") from exc
        choices = [record.matching_question for record in records]
        accumulator = CandidateAccumulator()
        for position, record in enumerate(records):
            matches = process.extract(
                record.matching_question,
                choices,
                scorer=fuzz.ratio,
                score_cutoff=self.score_cutoff,
                limit=min(self.top_k + 1, len(records)),
            )
            ranked = sorted(
                (
                    (float(score), records[index].record_key, index)
                    for _text, score, index in matches
                    if index != position
                ),
                key=lambda item: (-item[0], item[1]),
            )[: self.top_k]
            for rank, (score, _key, index) in enumerate(ranked, start=1):
                accumulator.add(
                    record.record_key,
                    records[index].record_key,
                    method=self.name,
                    rank=rank,
                    score=score / 100.0,
                )
        return accumulator.pairs()


__all__ = ["FuzzyCandidateGenerator"]
