from __future__ import annotations

from dataclasses import dataclass
from typing import Any

VALID_SENIORITY = frozenset(
    {"intern", "junior", "mid", "senior", "staff", "lead", "principal"}
)
REQUIRED_TEXT_FIELDS = ("id", "question", "answer")


class DatasetValidationError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class RecordValidation:
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    publication_eligible: bool


def is_question_object(value: Any) -> bool:
    return isinstance(value, dict) and all(field in value for field in REQUIRED_TEXT_FIELDS)


def validate_record(value: Any) -> RecordValidation:
    if not isinstance(value, dict):
        return RecordValidation(("record_not_object",), (), False)
    errors: list[str] = []
    warnings: list[str] = []
    for field in REQUIRED_TEXT_FIELDS:
        current = value.get(field)
        if not isinstance(current, str) or not current.strip():
            errors.append(f"invalid_{field}")

    primary = value.get("primary_topic")
    topics = value.get("topics")
    seniority = value.get("seniority")
    if not isinstance(primary, str) or not primary.strip():
        warnings.append("invalid_primary_topic")
    if not isinstance(topics, list) or not topics or not all(
        isinstance(item, str) and item.strip() for item in topics
    ):
        warnings.append("invalid_topics")
    elif isinstance(primary, str) and primary.strip() and primary not in topics:
        warnings.append("primary_topic_not_in_topics")
    if not isinstance(seniority, list) or not seniority or not all(
        isinstance(item, str) and item in VALID_SENIORITY for item in seniority
    ):
        warnings.append("invalid_seniority")

    publishability_warnings = {
        "invalid_primary_topic",
        "invalid_topics",
        "invalid_seniority",
        "primary_topic_not_in_topics",
    }
    eligible = not errors and not (set(warnings) & publishability_warnings)
    return RecordValidation(tuple(errors), tuple(warnings), eligible)


__all__ = [
    "VALID_SENIORITY",
    "DatasetValidationError",
    "RecordValidation",
    "is_question_object",
    "validate_record",
]
