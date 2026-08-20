from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core import SeniorityLevel
from core.exceptions import CorpusValidationError

VALID_SENIORITY = frozenset(level.value for level in SeniorityLevel)
REQUIRED_TEXT_FIELDS = ("id", "question", "answer", "primary_topic")
REQUIRED_LIST_FIELDS = ("topics", "seniority")
OPTIONAL_LIST_FIELDS = ("ancestors", "topic_labels")
OPTIONAL_TEXT_FIELDS = ("source_title", "source_url", "source_focus", "section")
NON_CORPUS_JSON_FILES = frozenset({"manifest.json"})


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class QuestionRecord:
    id: str
    question: str
    answer: str
    primary_topic: str
    topics: tuple[str, ...]
    seniority: tuple[str, ...]
    ancestors: tuple[str, ...]
    topic_labels: tuple[str, ...]
    source_title: str
    source_url: str
    source_focus: str
    section: str
    source_files: tuple[str, ...]
    raw: dict[str, Any]

    @property
    def raw_json(self) -> str:
        return canonical_json(self.raw)

    def properties(self) -> dict[str, Any]:
        return {
            "question_id": self.id,
            "question": self.question,
            "answer": self.answer,
            "primary_topic": self.primary_topic,
            "topics": list(self.topics),
            "seniority": list(self.seniority),
            "ancestors": list(self.ancestors),
            "topic_labels": list(self.topic_labels),
            "source_title": self.source_title,
            "source_url": self.source_url,
            "source_focus": self.source_focus,
            "section": self.section,
            "source_files": list(self.source_files),
            "raw_json": self.raw_json,
        }


@dataclass(frozen=True, slots=True)
class LoadedCorpus:
    records: tuple[QuestionRecord, ...]
    fingerprint: str
    source_files: tuple[str, ...]


class QuestionBankLoader:
    def __init__(self, question_bank_dir: Path, repository_root: Path) -> None:
        self.question_bank_dir = question_bank_dir.resolve()
        self.repository_root = repository_root.resolve()

    def discover(self) -> list[Path]:
        if not self.question_bank_dir.is_dir():
            raise CorpusValidationError(
                f"Question-bank directory does not exist: {self.question_bank_dir}"
            )
        paths = sorted(
            (
                path
                for path in self.question_bank_dir.glob("*.json")
                if path.is_file() and path.name not in NON_CORPUS_JSON_FILES
            ),
            key=lambda path: self._relative(path),
        )
        if not paths:
            raise CorpusValidationError(
                f"No JSON question files found in {self.question_bank_dir}"
            )
        return paths

    def load(self) -> LoadedCorpus:
        grouped: dict[str, tuple[str, dict[str, Any], list[str]]] = {}
        source_files = tuple(self._relative(path) for path in self.discover())
        for path in self.discover():
            relative = self._relative(path)
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise CorpusValidationError(
                    f"Cannot read valid JSON from {relative}"
                ) from exc
            if not isinstance(payload, list):
                raise CorpusValidationError(
                    f"{relative} must contain a top-level JSON array"
                )
            for position, raw in enumerate(payload):
                if not isinstance(raw, dict):
                    raise CorpusValidationError(
                        f"{relative} record {position} is not a JSON object"
                    )
                normalized = self._validate(raw, relative, position)
                identifier = normalized["id"]
                serialized = canonical_json(normalized)
                if identifier in grouped:
                    previous, previous_raw, origins = grouped[identifier]
                    if previous != serialized:
                        raise CorpusValidationError(
                            f"Conflicting question ID {identifier!r} in "
                            f"{', '.join((*origins, relative))}"
                        )
                    origins.append(relative)
                    grouped[identifier] = (previous, previous_raw, origins)
                else:
                    grouped[identifier] = (serialized, normalized, [relative])

        records = tuple(
            self._record(raw, tuple(sorted(origins)))
            for _identifier, (_serialized, raw, origins) in sorted(grouped.items())
        )
        fingerprint_payload = [
            {"record": record.raw, "source_files": list(record.source_files)}
            for record in records
        ]
        fingerprint = hashlib.sha256(
            canonical_json(fingerprint_payload).encode("utf-8")
        ).hexdigest()
        return LoadedCorpus(records, fingerprint, source_files)

    def _relative(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.repository_root).as_posix()
        except ValueError as exc:
            raise CorpusValidationError(
                f"Question source is outside repository root: {path}"
            ) from exc

    @staticmethod
    def _validate(raw: dict[str, Any], source: str, position: int) -> dict[str, Any]:
        value = dict(raw)
        label = f"{source} record {position}"
        for field in REQUIRED_TEXT_FIELDS:
            current = value.get(field)
            if not isinstance(current, str) or not current.strip():
                raise CorpusValidationError(f"{label} has invalid {field!r}")
            value[field] = current.strip()
        for field in REQUIRED_LIST_FIELDS:
            current = value.get(field)
            if (
                not isinstance(current, list)
                or not current
                or not all(isinstance(item, str) and item.strip() for item in current)
            ):
                raise CorpusValidationError(f"{label} has invalid {field!r}")
            value[field] = [item.strip() for item in current]
        invalid_levels = set(value["seniority"]) - VALID_SENIORITY
        if invalid_levels:
            raise CorpusValidationError(
                f"{label} has unsupported seniority: {', '.join(sorted(invalid_levels))}"
            )
        for field in OPTIONAL_LIST_FIELDS:
            current = value.get(field, [])
            if current is None:
                current = []
            if not isinstance(current, list) or not all(
                isinstance(item, str) for item in current
            ):
                raise CorpusValidationError(f"{label} has invalid optional {field!r}")
            value[field] = [item.strip() for item in current if item.strip()]
        for field in OPTIONAL_TEXT_FIELDS:
            current = value.get(field, "")
            if current is None:
                current = ""
            if not isinstance(current, str):
                raise CorpusValidationError(f"{label} has invalid optional {field!r}")
            value[field] = current.strip()
        return value

    @staticmethod
    def _record(raw: dict[str, Any], source_files: tuple[str, ...]) -> QuestionRecord:
        return QuestionRecord(
            id=raw["id"],
            question=raw["question"],
            answer=raw["answer"],
            primary_topic=raw["primary_topic"],
            topics=tuple(raw["topics"]),
            seniority=tuple(raw["seniority"]),
            ancestors=tuple(raw["ancestors"]),
            topic_labels=tuple(raw["topic_labels"]),
            source_title=raw["source_title"],
            source_url=raw["source_url"],
            source_focus=raw["source_focus"],
            section=raw["section"],
            source_files=source_files,
            raw=raw,
        )


__all__ = [
    "LoadedCorpus",
    "QuestionBankLoader",
    "QuestionRecord",
    "canonical_json",
]
