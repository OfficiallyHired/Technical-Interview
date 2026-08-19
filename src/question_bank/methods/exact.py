from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from itertools import combinations

from question_bank.candidates import CandidateAccumulator
from question_bank.models import CandidatePair, PreparedRecord
from question_bank.normalization import exact_matching_text


class ExactCandidateGenerator:
    name = "exact_normalized_question"

    def generate(self, records: Sequence[PreparedRecord]) -> Iterable[CandidatePair]:
        groups: dict[str, list[PreparedRecord]] = defaultdict(list)
        for record in records:
            groups[exact_matching_text(record.display_question)].append(record)
        accumulator = CandidateAccumulator()
        for matching_question in sorted(groups):
            group = sorted(groups[matching_question], key=lambda record: record.record_key)
            if len(group) < 2:
                continue
            for rank, (left, right) in enumerate(combinations(group, 2), start=1):
                raw_exact = left.original_question == right.original_question
                accumulator.add(
                    left.record_key,
                    right.record_key,
                    method="exact_raw_question" if raw_exact else self.name,
                    rank=rank,
                    score=1.0,
                    exact=True,
                )
        return accumulator.pairs()


__all__ = ["ExactCandidateGenerator"]
