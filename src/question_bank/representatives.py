from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence

from question_bank.models import PreparedRecord

_BOILERPLATE = re.compile(
    r"\b(?:click here|read more|subscribe|all rights reserved|advertisement)\b",
    re.IGNORECASE,
)


def _metadata_completeness(record: PreparedRecord) -> int:
    useful = (
        "primary_topic",
        "topics",
        "seniority",
        "source_title",
        "source_url",
        "source_focus",
        "section",
        "ancestors",
        "topic_labels",
    )
    return sum(bool(record.raw.get(field)) for field in useful)


def _answer_quality(record: PreparedRecord, minimum: int, maximum: int) -> tuple[int, int]:
    length = len(record.display_answer)
    usable = minimum <= length <= maximum and not _BOILERPLATE.search(record.display_answer)
    useful_length = min(length, maximum)
    return int(usable), useful_length


def select_representative(
    records: Sequence[PreparedRecord],
    *,
    human_preferred_keys: Iterable[str] = (),
    source_priority: Mapping[str, int] | None = None,
    answer_min_chars: int = 120,
    answer_max_chars: int = 3_000,
) -> PreparedRecord:
    if not records:
        raise ValueError("Cannot select a representative from an empty group")
    preferred = set(human_preferred_keys)
    if len(preferred) > 1:
        raise ValueError(f"Conflicting human-preferred canonicals: {sorted(preferred)}")
    allowed = {record.record_key for record in records}
    if preferred - allowed:
        raise ValueError("A preferred representative is outside the duplicate group")
    priority = source_priority or {}

    def rank(record: PreparedRecord) -> tuple[object, ...]:
        answer_usable, useful_answer_length = _answer_quality(
            record, answer_min_chars, answer_max_chars
        )
        encoding_clean = not any("encoding" in warning for warning in record.validation_warnings)
        code_preserved = not bool(record.raw.get("code_removed"))
        clear_question = int(
            bool(record.display_question)
            and not _BOILERPLATE.search(record.display_question)
        )
        return (
            -int(record.record_key in preferred),
            -int(record.publication_eligible),
            -int(encoding_clean),
            -int(code_preserved),
            -answer_usable,
            -_metadata_completeness(record),
            -priority.get(record.source_directory, 0),
            -useful_answer_length,
            -clear_question,
            len(record.display_question),
            record.record_key,
        )

    return min(records, key=rank)


__all__ = ["select_representative"]
