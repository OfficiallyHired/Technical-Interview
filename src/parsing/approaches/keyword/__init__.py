"""Exact whole-word keyword matching: the applicant tracking filter industry ships.

The weakest credible baseline and the most widely deployed one. It is included because
"the CV contains the word" is the bar a great many real hiring pipelines actually clear,
and any claim that a skill graph is worth building has to start by beating it.

It never emits PARTIAL. That is the finding, not an oversight: a substring test has no
notion of partial evidence, so every requirement is either a hit or a miss, and a
candidate who lists a specialisation of what the role wants scores the same zero as one
who has nothing at all.
"""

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
        # cv_corpus is the engine's own fallback corpus, raw document included, so the
        # baseline searches at least as much text as the ontology ever sees.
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
