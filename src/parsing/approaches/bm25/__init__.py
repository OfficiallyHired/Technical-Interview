from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from core import CVAnalysis, JDRequirements
from parsing.approaches._text import cv_segments, requirement_text, tokens
from parsing.approaches.base import ApproachResult
from parsing.approaches.scoring import statuses_to_result, threshold_status

K1 = 1.5
"""
The k1 Parameter: What it does: Controls term frequency saturation.
How it works: It sets how much extra credit a document gets when a query word appears more than once.
If k1 is high, repeating a word many times keeps increasing the score.
If k1 is low (or zero), extra repetitions stop adding value very quickly.
Typical value: Usually set between 1.2 and 2.0 (default is often 1.2 in tools like Elasticsearch).
"""
B = 0.75
"""
The b Parameter: What it does: Controls document length normalization.
How it works: It decides how much a document's length matters
compared to the average length of all documents.
When b = 1.0, long documents are heavily penalized so they do not win just because they have more words.
When b = 0.0, length is completely ignored.Typical value: Usually set to 0.75
"""


@dataclass
class BM25Approach:
    name: str = "bm25"
    matched_at: float = 3.0
    partial_at: float = 1.0

    def raw_scores(
        self, cv: CVAnalysis, jd: JDRequirements, cv_text: str = ""
    ) -> dict[str, float]:
        documents = [tokens(segment) for segment in cv_segments(cv, cv_text)]
        documents = [document for document in documents if document]
        if not documents:
            return {requirement_text(r): 0.0 for r in jd.requirements}

        total = len(documents)
        lengths = [len(document) for document in documents]
        average_length = sum(lengths) / total
        frequencies = [Counter(document) for document in documents]
        containing = Counter(term for document in documents for term in set(document))
        idf = {
            term: math.log(1.0 + (total - count + 0.5) / (count + 0.5))
            for term, count in containing.items()
        }

        scores: dict[str, float] = {}
        for requirement in jd.requirements:
            query = tokens(requirement_text(requirement))
            best = 0.0
            for frequency, length in zip(frequencies, lengths, strict=True):
                score = 0.0
                for term in query:
                    occurrences = frequency.get(term, 0)
                    if occurrences == 0:
                        continue
                    denominator = occurrences + K1 * (
                        1.0 - B + B * length / average_length
                    )
                    score += idf[term] * occurrences * (K1 + 1.0) / denominator
                best = max(best, score)
            scores[requirement_text(requirement)] = best
        return scores

    def run(
        self, cv: CVAnalysis, jd: JDRequirements, cv_text: str = ""
    ) -> ApproachResult:
        statuses = {
            topic: threshold_status(score, self.matched_at, self.partial_at)
            for topic, score in self.raw_scores(cv, jd, cv_text).items()
        }
        return statuses_to_result(statuses, jd)


__all__ = ["BM25Approach"]
