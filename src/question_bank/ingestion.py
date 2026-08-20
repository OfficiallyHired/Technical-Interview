from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from question_bank.configuration import DeduplicationConfig
from question_bank.io import (
    canonical_json,
    file_sha256,
    read_jsonl,
    sha256_json,
    sha256_text,
    write_immutable_json,
    write_immutable_jsonl,
)
from question_bank.models import PreparedRecord
from question_bank.normalization import (
    PREPROCESSING_VERSION,
    display_answer,
    display_question,
    matching_text,
    matching_tokens,
)
from question_bank.validation import (
    DatasetValidationError,
    is_question_object,
    validate_record,
)


@dataclass(frozen=True, slots=True)
class PreparedDataset:
    records: tuple[PreparedRecord, ...]
    fingerprint: str
    directory: Path
    source_manifest: dict[str, Any]
    validation_report: dict[str, Any]


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise DatasetValidationError(f"Source path leaves repository root: {path}") from exc


def _record_key(relative: str, index: int, identifier: str) -> str:
    return sha256_text(f"{relative}\0{index}\0{identifier}")


def _prepare_record(
    raw: dict[str, Any],
    *,
    directory: str,
    relative: str,
    index: int,
    source_hash: str,
) -> PreparedRecord:
    validation = validate_record(raw)
    if validation.errors:
        raise DatasetValidationError(
            f"{relative} record {index}: {', '.join(validation.errors)}"
        )
    identifier = str(raw["id"]).strip()
    question, question_warnings = display_question(str(raw["question"]))
    answer, answer_warnings = display_answer(str(raw["answer"]))
    warnings = sorted({*validation.warnings, *question_warnings, *answer_warnings})
    eligible = validation.publication_eligible and "suspicious_encoding" not in warnings
    return PreparedRecord(
        record_key=_record_key(relative, index, identifier),
        id=identifier,
        source_directory=directory,
        source_path=relative,
        source_index=index,
        source_file_sha256=source_hash,
        original_question=str(raw["question"]),
        original_answer=str(raw["answer"]),
        raw=dict(raw),
        display_question=question,
        display_answer=answer,
        matching_question=matching_text(question),
        matching_tokens=list(matching_tokens(question)),
        validation_warnings=warnings,
        publication_eligible=eligible,
    )


def prepare_dataset(config: DeduplicationConfig, *, write: bool = True) -> PreparedDataset:
    records: list[PreparedRecord] = []
    files: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for source_path in config.source_paths:
        if not source_path.is_dir():
            raise DatasetValidationError(f"Source directory does not exist: {source_path}")
        for path in sorted(source_path.rglob("*.json"), key=lambda item: item.as_posix()):
            relative = _relative(path, config.repository_root)
            source_hash = file_sha256(path)
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise DatasetValidationError(f"Invalid JSON source: {relative}") from exc
            if isinstance(payload, list):
                values = payload
                root_type = "array"
            elif is_question_object(payload):
                values = [payload]
                root_type = "question_object"
            elif isinstance(payload, dict) and path.name == "metadata_qa_report.json":
                skipped.append({"path": relative, "reason": "non_question_object"})
                files.append(
                    {
                        "path": relative,
                        "sha256": source_hash,
                        "root_type": "skipped_object",
                        "record_count": 0,
                    }
                )
                continue
            elif isinstance(payload, dict) and any(
                field in payload for field in ("id", "question", "answer")
            ):
                values = [payload]
                root_type = "malformed_question_object"
            else:
                raise DatasetValidationError(f"Unsupported JSON root in {relative}")
            start = len(records)
            for index, raw in enumerate(values):
                if not isinstance(raw, dict):
                    raise DatasetValidationError(f"{relative} record {index} is not an object")
                records.append(
                    _prepare_record(
                        raw,
                        directory=source_path.name,
                        relative=relative,
                        index=index,
                        source_hash=source_hash,
                    )
                )
            files.append(
                {
                    "path": relative,
                    "sha256": source_hash,
                    "root_type": root_type,
                    "record_count": len(records) - start,
                }
            )

    keys = [record.record_key for record in records]
    if len(keys) != len(set(keys)):
        raise DatasetValidationError("Generated record keys are not unique")
    id_counts = Counter(record.id for record in records)
    duplicate_ids = sorted(identifier for identifier, count in id_counts.items() if count > 1)
    fingerprint_payload = [
        {
            "record_key": record.record_key,
            "source_path": record.source_path,
            "source_index": record.source_index,
            "raw_sha256": sha256_text(canonical_json(record.raw)),
        }
        for record in records
    ]
    fingerprint = sha256_json(fingerprint_payload)
    dataset_dir = config.artifacts_path / "datasets" / fingerprint
    warning_counts = Counter(
        warning for record in records for warning in record.validation_warnings
    )
    source_manifest: dict[str, Any] = {
        "schema_version": "source-manifest-v1",
        "dataset_fingerprint": fingerprint,
        "preprocessing_version": PREPROCESSING_VERSION,
        "source_file_count": len(files),
        "question_file_count": sum(file["record_count"] > 0 for file in files),
        "record_count": len(records),
        "files": files,
        "skipped_artifacts": skipped,
    }
    validation_report: dict[str, Any] = {
        "schema_version": "question-validation-v1",
        "dataset_fingerprint": fingerprint,
        "record_count": len(records),
        "unique_record_keys": len(set(keys)),
        "unique_ids": len(id_counts),
        "duplicate_ids": duplicate_ids,
        "publishable_records": sum(record.publication_eligible for record in records),
        "publication_ineligible_records": sum(
            not record.publication_eligible for record in records
        ),
        "warning_counts": dict(sorted(warning_counts.items())),
    }
    result = PreparedDataset(
        tuple(records), fingerprint, dataset_dir, source_manifest, validation_report
    )
    if write:
        write_immutable_jsonl(
            dataset_dir / "records.jsonl",
            (record.model_dump(mode="json") for record in records),
        )
        write_immutable_json(dataset_dir / "source_manifest.json", source_manifest)
        write_immutable_json(dataset_dir / "validation.json", validation_report)
    return result


def load_prepared_dataset(path: Path) -> tuple[PreparedRecord, ...]:
    return tuple(PreparedRecord.model_validate(row) for row in read_jsonl(path))


__all__ = ["PreparedDataset", "load_prepared_dataset", "prepare_dataset"]
