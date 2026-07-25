from __future__ import annotations

from dataclasses import dataclass

from core import CVAnalysis, JDRequirements, MatchStatus
from parsing.alignment.fallback import cv_corpus, mentions
from parsing.approaches._text import requirement_text
from parsing.approaches.base import ApproachResult
from parsing.approaches.scoring import statuses_to_result


@dataclass
class KeywordApproach:
    name: str = "keyword"

    def run(
        self, cv: CVAnalysis, jd: JDRequirements, cv_text: str = ""
    ) -> ApproachResult:
        corpus = cv_corpus(cv, cv_text)
        statuses = {
            requirement_text(requirement): (
                MatchStatus.MATCHED
                if mentions(corpus, requirement_text(requirement))
                else MatchStatus.GAP
            )
            for requirement in jd.requirements
        }
        return statuses_to_result(statuses, jd)


__all__ = ["KeywordApproach"]
