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
    matched_at: float = 0.85
    partial_at: float = 0.60

    def raw_scores(
        self, cv: CVAnalysis, jd: JDRequirements, cv_text: str = ""
    ) -> dict[str, float]:
        names = [skill.name.casefold() for skill in cv.skills]
        names += [
            technology.casefold()
            for project in cv.projects
            for technology in project.technologies
        ]
        segment_tokens = {
            token for segment in cv_segments(cv, cv_text) for token in tokens(segment)
        }
        haystack = names + sorted(segment_tokens)
        scores: dict[str, float] = {}
        for requirement in jd.requirements:
            query = requirement_text(requirement).casefold()
            scores[requirement_text(requirement)] = max(
                (_ratio(query, candidate) for candidate in haystack), default=0.0
            )  # looking for needle inside haystack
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
