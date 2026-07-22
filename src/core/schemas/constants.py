from __future__ import annotations

import re
from pathlib import Path

from core.schemas.enums import (
    FileType,
    MatchStatus,
    SeniorityLevel,
    SkillCategory,
    SkillDepth,
    TopicSource,
)

SCHEMA_VERSION = "2.0"

REPO_ROOT = Path(__file__).resolve().parents[3]
ONTOLOGY_DATA_DIR = REPO_ROOT / "src" / "knowledge" / "data"

NODE_ID_PATTERN = re.compile(r"^[a-z0-9]+(_[a-z0-9]+)*$")
MAX_IMPLICATION_CLOSURE = 15

SEPARATORS_PATTERN = re.compile(r"[-_/.]+")
NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9]+")
WHITESPACE_PATTERN = re.compile(r"\s+")
MIN_STRIPPED_LENGTH = 4

MIN_INFLECTION_LENGTH = 4
SIBILANT_ENDINGS = ("s", "x", "z", "ch", "sh")
NO_SINGULAR_ENDINGS = ("ss", "us", "is")
VOWELS = "aeiou"

FRAMING_PATTERN = re.compile(
    r"""^(?:
        (?:strong|solid|deep|proven|extensive|excellent|good|hands[\s-]?on|practical)\s+
      | (?:experience|expertise|proficiency|familiarity|knowledge|background|skills?)\s+
        (?:with|in|of|using)?\s*
      | (?:working|hands[\s-]?on)\s+(?:with|knowledge\s+of)\s+
      | (?:demonstrated|understanding\s+of|ability\s+to\s+use)\s+
      | \d+\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience\s+)?(?:with|in|using)?\s*
    )+""",
    re.IGNORECASE | re.VERBOSE,
)
TRAILING_PATTERN = re.compile(
    r"\s+(?:experience|skills?|expertise|knowledge|proficiency|frameworks?|libraries)$",
    re.IGNORECASE,
)
MIN_CONTAINMENT_LENGTH = 4

FRAMING_WORDS = frozenset(
    {
        "a",
        "ability",
        "an",
        "and",
        "background",
        "deep",
        "demonstrated",
        "excellent",
        "experience",
        "expertise",
        "extensive",
        "familiarity",
        "for",
        "framework",
        "frameworks",
        "good",
        "hands",
        "in",
        "knowledge",
        "libraries",
        "library",
        "of",
        "on",
        "or",
        "practical",
        "proficiency",
        "proven",
        "skill",
        "skills",
        "solid",
        "strong",
        "the",
        "to",
        "understanding",
        "use",
        "using",
        "with",
        "working",
        "year",
        "years",
        "yr",
        "yrs",
    }
)

UNSAFE_IN_FILENAME_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")

DEPTH_CONFIDENCE: dict[SkillDepth, float] = {
    SkillDepth.EXPERT_SIGNAL: 1.0,
    SkillDepth.HANDS_ON: 0.9,
    SkillDepth.MENTIONED: 0.6,
}
CLAIMED_ONLY_CONFIDENCE = 0.6

STATUS_CREDIT: dict[MatchStatus, float] = {
    MatchStatus.MATCHED: 1.0,
    MatchStatus.PARTIAL: 0.5,
    MatchStatus.GAP: 0.0,
}

SENIORITY_RANK: dict[SeniorityLevel, int] = {
    SeniorityLevel.INTERN: 0,
    SeniorityLevel.JUNIOR: 1,
    SeniorityLevel.MID: 2,
    SeniorityLevel.SENIOR: 3,
    SeniorityLevel.STAFF: 4,
    SeniorityLevel.LEAD: 4,
    SeniorityLevel.PRINCIPAL: 5,
}

TOPIC_SOURCE_BASE: dict[TopicSource, float] = {
    TopicSource.PARTIAL_REQ: 0.85,
    TopicSource.GAP_REQ: 0.70,
    TopicSource.CLAIMED_ONLY: 0.60,
    TopicSource.SENIORITY: 0.45,
    TopicSource.DOMAIN_FOCUS: 0.25,
}
NICE_TO_HAVE_FACTOR = 0.7
CENTRALITY_WEIGHT = 0.15
INTERVIEWABLE_CLAIMED_CATEGORIES: frozenset[SkillCategory] = frozenset(
    {SkillCategory.FRAMEWORK, SkillCategory.CONCEPT, SkillCategory.DOMAIN}
)

WORD_NUMBERS: dict[str, float] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}
CV_YEARS_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?|" + "|".join(WORD_NUMBERS) + r")\s*\+?\s*years?\b",
    re.IGNORECASE,
)
YEARS_TOLERANCE = 0.5
REQUIREMENT_YEARS_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:\+|–|-\s*\d+(?:\.\d+)?)?\s*year(?:s)?\b",
    re.IGNORECASE,
)

SUFFIX_TO_FILE_TYPE: dict[str, FileType] = {
    ".pdf": FileType.PDF,
    ".docx": FileType.DOCX,
}
ALLOWED_UPLOAD_SUFFIXES: frozenset[str] = frozenset(SUFFIX_TO_FILE_TYPE)
PDF_MIME_TYPE = "application/pdf"

SUPPORTED_PROVIDERS: frozenset[str] = frozenset({"google_genai", "openai"})
VISION_PROVIDERS: frozenset[str] = frozenset({"google_genai", "openai"})

JD_CACHE_MAX_ENTRIES = 32

__all__ = [
    "ALLOWED_UPLOAD_SUFFIXES",
    "CENTRALITY_WEIGHT",
    "CLAIMED_ONLY_CONFIDENCE",
    "CV_YEARS_PATTERN",
    "DEPTH_CONFIDENCE",
    "FRAMING_PATTERN",
    "FRAMING_WORDS",
    "INTERVIEWABLE_CLAIMED_CATEGORIES",
    "JD_CACHE_MAX_ENTRIES",
    "MAX_IMPLICATION_CLOSURE",
    "MIN_CONTAINMENT_LENGTH",
    "MIN_INFLECTION_LENGTH",
    "MIN_STRIPPED_LENGTH",
    "NO_SINGULAR_ENDINGS",
    "SIBILANT_ENDINGS",
    "VOWELS",
    "NICE_TO_HAVE_FACTOR",
    "NODE_ID_PATTERN",
    "NON_ALNUM_PATTERN",
    "ONTOLOGY_DATA_DIR",
    "PDF_MIME_TYPE",
    "REPO_ROOT",
    "REQUIREMENT_YEARS_PATTERN",
    "SCHEMA_VERSION",
    "SENIORITY_RANK",
    "SEPARATORS_PATTERN",
    "STATUS_CREDIT",
    "SUFFIX_TO_FILE_TYPE",
    "SUPPORTED_PROVIDERS",
    "TOPIC_SOURCE_BASE",
    "TRAILING_PATTERN",
    "UNSAFE_IN_FILENAME_PATTERN",
    "VISION_PROVIDERS",
    "WHITESPACE_PATTERN",
    "WORD_NUMBERS",
    "YEARS_TOLERANCE",
]
