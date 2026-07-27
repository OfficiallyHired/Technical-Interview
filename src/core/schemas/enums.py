from __future__ import annotations

from enum import Enum


class FileType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"


class ExtractionMethod(str, Enum):
    PYMUPDF = "pymupdf"
    DOCX = "docx"
    MULTIMODAL_FALLBACK = "multimodal_fallback"


class SkillCategory(str, Enum):
    FRAMEWORK = "framework"
    CONCEPT = "concept"
    TOOL = "tool"
    LANGUAGE = "language"
    DOMAIN = "domain"


class SkillDepth(str, Enum):
    MENTIONED = "mentioned"
    HANDS_ON = "hands_on"
    EXPERT_SIGNAL = "expert_signal"


class SeniorityLevel(str, Enum):
    INTERN = "intern"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    STAFF = "staff"
    LEAD = "lead"
    PRINCIPAL = "principal"


class MatchStatus(str, Enum):
    MATCHED = "matched"
    PARTIAL = "partial"
    GAP = "gap"


class MatchEvidenceKind(str, Enum):
    EXPLICIT = "explicit"
    SPECIALIZATION = "specialization"
    PREREQ_IMPLIED = "prereq_implied"
    BROADER_IMPLIED = "broader_implied"
    GENERALIZATION = "generalization"
    ASSOCIATED = "associated"
    DURATION = "duration"
    TEXT_FALLBACK = "text_fallback"
    NONE = "none"


class ResolutionMethod(str, Enum):
    LEXICAL = "lexical"
    LEXICAL_SUBSTRING = "lexical_substring"
    EMBEDDING = "embedding"
    UNRESOLVED = "unresolved"


class TopicSource(str, Enum):
    PARTIAL_REQ = "partial_requirement"
    GAP_REQ = "gap_requirement"
    CLAIMED_ONLY = "claimed_only"
    SENIORITY = "seniority"
    DOMAIN_FOCUS = "domain_focus"


class ScreeningOutcome(str, Enum):
    PROCEED = "proceed"
    REJECT = "reject"
    UNASSESSABLE = "unassessable"


class EdgeKind(str, Enum):
    PREREQ = "prereq"
    BROADER = "broader"
    ENHANCES = "enhances"
    CO_OCCURS = "co_occurs"

    @property
    def is_hard(self) -> bool:
        return self in HARD_EDGE_KINDS


HARD_EDGE_KINDS: frozenset[EdgeKind] = frozenset({EdgeKind.PREREQ, EdgeKind.BROADER})

__all__ = [
    "HARD_EDGE_KINDS",
    "EdgeKind",
    "ExtractionMethod",
    "FileType",
    "MatchEvidenceKind",
    "MatchStatus",
    "ResolutionMethod",
    "SeniorityLevel",
    "SkillCategory",
    "SkillDepth",
    "TopicSource",
]
