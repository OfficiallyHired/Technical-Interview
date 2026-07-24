"""Fuzzy string similarity: keyword matching with the spelling requirement relaxed.

The natural response to what keyword matching gets wrong. "PyTorch" should match
"pytorch", "Kubernetes" should match "kubernetes cluster", and an exact test misses
both. Relaxing the test does fix those.

What it also does is match things that merely look alike. Character-ratio similarity has
no idea that "model serving" and "model monitoring" are different jobs, or that
"supervised learning" and "unsupervised learning" are opposites -- they score 0.95 and
0.90 respectively. That is the trade this baseline exists to quantify: recall improves,
and false MATCHED arrives with it.

Uses difflib from the standard library rather than a Levenshtein package: no new
dependency, and the ratio is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher

from core import CVAnalysis, JDRequirements
from parsing.approaches._text import cv_segments, requirement_text, tokens
from parsing.approaches.base import ApproachResult
from parsing.approaches.scoring import statuses_to_result, threshold_status


def _ratio(query: str, candidate: str) -> float:
    return SequenceMatcher(None, query, candidate).ratio()


@dataclass
class FuzzyApproach:
    name: str = "fuzzy"
    # Defaults are placeholders; --sweep replaces them with this approach's optimum.
    matched_at: float = 0.85
    partial_at: float = 0.60

    def raw_scores(
        self, cv: CVAnalysis, jd: JDRequirements, cv_text: str = ""
    ) -> dict[str, float]:
        # Skill names first: a requirement is best evidenced by a named skill, and
        # scoring against whole segments would let a long paragraph dilute the ratio.
        names = [skill.name.casefold() for skill in cv.skills]
        names += [
            technology.casefold()
            for project in cv.projects
            for technology in project.technologies
        ]
        # Segment tokens give the fallback a chance at terms extraction missed.
        segment_tokens = {
            token for segment in cv_segments(cv, cv_text) for token in tokens(segment)
        }
        haystack = names + sorted(segment_tokens)
        scores: dict[str, float] = {}
        for requirement in jd.requirements:
            query = requirement_text(requirement).casefold()
            scores[requirement_text(requirement)] = max(
                (_ratio(query, candidate) for candidate in haystack), default=0.0
            )
        return scores

    def run(
        self, cv: CVAnalysis, jd: JDRequirements, cv_text: str = ""
    ) -> ApproachResult:
        statuses = {
            topic: threshold_status(score, self.matched_at, self.partial_at)
            for topic, score in self.raw_scores(cv, jd, cv_text).items()
        }
        return statuses_to_result(statuses, jd)


__all__ = ["FuzzyApproach"]
