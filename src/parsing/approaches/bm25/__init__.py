"""BM25: the standard lexical ranking function, as a passage-retrieval baseline.

The strongest thing you can do with term statistics alone, and the function search
engines used for two decades before dense retrieval. Unlike fuzzy matching it weights
rare terms above common ones, so "TensorRT" counts for more than "experience", and it
saturates term frequency so a CV cannot win by repeating a word.

The setup is passage retrieval: the CV's segments are the document collection, each
requirement is a query, and a requirement's score is the best-matching segment.

IDF is computed over that one CV's segments, deliberately, rather than pooled across
every CV in the evaluation set. Pooling would make one candidate's score depend on which
other candidates happen to be in the fixture set -- the score would move when an
unrelated CV was added, which is an evaluation leak and would make the numbers
irreproducible outside this repository.

What it cannot do is recognise a term it has not seen. BM25 has no notion that PyTorch
is deep learning; "pytorch" and "deep learning" share no tokens and score zero against
each other. Its similarity is also symmetric, which is what the asymmetry probe exploits.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from core import CVAnalysis, JDRequirements
from parsing.approaches._text import cv_segments, requirement_text, tokens
from parsing.approaches.base import ApproachResult
from parsing.approaches.scoring import statuses_to_result, threshold_status

# Standard Robertson/Sparck Jones parameters. k1 controls term-frequency saturation,
# b controls length normalisation; these are the values BM25 is almost always run at.
K1 = 1.5
B = 0.75


@dataclass
class BM25Approach:
    name: str = "bm25"
    # Defaults are placeholders; --sweep replaces them with this approach's optimum.
    # BM25 is unbounded above, so the sweep works from observed score quantiles rather
    # than from a fixed 0..1 range.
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
