from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from question_bank.configuration import DeduplicationConfig
from question_bank.grouping import GroupingResult
from question_bank.io import (
    file_sha256,
    read_json,
    sha256_json,
    utc_now,
    write_immutable_json,
    write_immutable_jsonl,
)
from question_bank.models import PreparedRecord


def _published_payload(record: PreparedRecord) -> dict[str, Any]:
    value = dict(record.raw)
    value["question"] = record.display_question
    value["answer"] = record.display_answer
    return value


def finalize_and_publish(
    config: DeduplicationConfig,
    *,
    dataset_fingerprint: str,
    run_id: str,
    records: Sequence[PreparedRecord],
    grouping: GroupingResult,
    dataset_version: str | None = None,
) -> tuple[Path, Path]:
    by_key = {record.record_key: record for record in records}
    finalized_path = config.artifacts_path / "finalized" / run_id
    version = dataset_version or f"{dataset_fingerprint[:12]}-{run_id[:12]}"
    processed_path = config.processed_path / version
    final_manifest_path = finalized_path / "manifest.json"
    processed_manifest_path = processed_path / "manifest.json"
    existing_final_manifest = (
        read_json(final_manifest_path) if final_manifest_path.exists() else None
    )
    if existing_final_manifest is not None:
        if existing_final_manifest.get("run_id") != run_id:
            raise RuntimeError("Existing finalization manifest has a different run identity")
        if existing_final_manifest.get("dataset_fingerprint") != dataset_fingerprint:
            raise RuntimeError("Existing finalization uses a different source dataset")
    if processed_manifest_path.exists():
        if existing_final_manifest is None:
            raise RuntimeError("Processed corpus exists without its finalization manifest")
        processed_manifest = read_json(processed_manifest_path)
        if processed_manifest.get("run_id") != run_id:
            raise RuntimeError("Dataset version already belongs to a different run")
        return finalized_path, processed_path
    canonical_map: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []
    publishable: list[PreparedRecord] = []
    quarantined: list[dict[str, Any]] = []
    for group in grouping.groups:
        canonical = by_key[group.canonical_record_key]
        for member in group.member_record_keys:
            canonical_map.append(
                {
                    "schema_version": "canonical-map-v1",
                    "record_key": member,
                    "canonical_record_key": canonical.record_key,
                    "group_id": group.group_id,
                }
            )
        origins = [
            {
                "record_key": key,
                "id": by_key[key].id,
                "source_path": by_key[key].source_path,
                "source_index": by_key[key].source_index,
                "source_file_sha256": by_key[key].source_file_sha256,
            }
            for key in group.member_record_keys
        ]
        provenance.append(
            {
                "schema_version": "question-provenance-v1",
                "canonical_record_key": canonical.record_key,
                "canonical_id": canonical.id,
                "duplicate_group_size": len(group.member_record_keys),
                "duplicate_record_keys": [
                    key for key in group.member_record_keys if key != canonical.record_key
                ],
                "origins": origins,
                "decision_sources": group.decision_sources,
            }
        )
        if canonical.publication_eligible:
            publishable.append(canonical)
        else:
            quarantined.append(
                {
                    "schema_version": "quarantined-record-v1",
                    "record_key": canonical.record_key,
                    "id": canonical.id,
                    "group_id": group.group_id,
                    "warnings": canonical.validation_warnings,
                    "source_path": canonical.source_path,
                    "source_index": canonical.source_index,
                }
            )
    expected_final_counts = {
        "source_record_count": len(records),
        "canonical_record_count": len(grouping.groups),
        "publishable_record_count": len(publishable),
        "quarantined_record_count": len(quarantined),
    }
    if existing_final_manifest is not None:
        if any(
            existing_final_manifest.get(key) != value
            for key, value in expected_final_counts.items()
        ):
            raise RuntimeError("Existing finalization does not match the requested grouping")
    else:
        write_immutable_jsonl(
            finalized_path / "groups.jsonl",
            (group.model_dump(mode="json") for group in grouping.groups),
        )
        write_immutable_jsonl(finalized_path / "canonical_map.jsonl", canonical_map)
        write_immutable_jsonl(finalized_path / "quarantined.jsonl", quarantined)
        if grouping.pending_semantic_groups:
            write_immutable_jsonl(
                finalized_path / "pending_semantic_groups.jsonl",
                (
                    group.model_dump(mode="json")
                    for group in grouping.pending_semantic_groups
                ),
            )
        final_manifest = {
            "schema_version": "question-bank-finalization-v1",
            "run_id": run_id,
            "dataset_fingerprint": dataset_fingerprint,
            **expected_final_counts,
            "duplicate_group_count": sum(
                len(group.member_record_keys) > 1 for group in grouping.groups
            ),
            "records_removed": len(records) - len(grouping.groups),
            "pending_semantic_group_count": len(grouping.pending_semantic_groups),
            "closure_review_pair_count": len(grouping.closure_pair_ids),
            "blocked_pair_count": len(grouping.blocked_pair_ids),
            "created_at": utc_now(),
        }
        write_immutable_json(final_manifest_path, final_manifest)

    questions_path = processed_path / "questions.json"
    ordered_publishable = sorted(publishable, key=lambda record: record.id)
    write_immutable_json(questions_path, [_published_payload(record) for record in ordered_publishable])
    write_immutable_jsonl(
        processed_path / "provenance.jsonl",
        sorted(provenance, key=lambda item: item["canonical_record_key"]),
    )
    processed_manifest = {
        "schema_version": "processed-question-bank-v1",
        "dataset_version": version,
        "dataset_fingerprint": dataset_fingerprint,
        "run_id": run_id,
        "question_count": len(ordered_publishable),
        "questions_sha256": file_sha256(questions_path),
        "activation_status": "NOT_ACTIVE",
        "created_at": utc_now(),
    }
    processed_manifest["fingerprint"] = sha256_json(
        {key: value for key, value in processed_manifest.items() if key != "created_at"}
    )
    write_immutable_json(processed_manifest_path, processed_manifest)
    return finalized_path, processed_path


__all__ = ["finalize_and_publish"]
