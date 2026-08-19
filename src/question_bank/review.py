from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from question_bank.io import (
    file_sha256,
    read_json,
    read_jsonl,
    sha256_json,
    sha256_text,
    write_atomic_jsonl,
    write_immutable_json,
    write_immutable_jsonl,
)
from question_bank.models import (
    AdjudicatedDecision,
    PairEvidence,
    PreparedRecord,
    ReviewDecision,
    ReviewItem,
    ReviewLabel,
)


def _batch_id(source_run: str, pair_ids: Sequence[str], seed: int) -> str:
    return sha256_json({"source_run": source_run, "pairs": list(pair_ids), "seed": seed})[:20]


def create_review_batches(
    artifact_root: Path,
    evidence: Sequence[PairEvidence],
    records: Sequence[PreparedRecord],
    *,
    source_run: str,
    assignment: Sequence[str],
    seed: int,
    batch_size: int = 100,
) -> list[Path]:
    if not 1 <= batch_size <= 100:
        raise ValueError("Review batches must contain between 1 and 100 pairs")
    by_key = {record.record_key: record for record in records}
    randomized = sorted(evidence, key=lambda item: item.pair_id)
    random.Random(seed).shuffle(randomized)
    paths: list[Path] = []
    for offset in range(0, len(randomized), batch_size):
        batch = randomized[offset : offset + batch_size]
        pair_ids = [item.pair_id for item in batch]
        batch_seed = seed + offset // batch_size
        batch_id = _batch_id(source_run, pair_ids, batch_seed)
        batch_path = artifact_root / "review_batches" / batch_id
        queue: list[ReviewItem] = []
        for item in batch:
            left_key, right_key = item.left_record_key, item.right_record_key
            orientation = int(sha256_text(f"{batch_seed}\0{item.pair_id}")[-1], 16) % 2
            if orientation:
                left_key, right_key = right_key, left_key
            left, right = by_key[left_key], by_key[right_key]
            queue.append(
                ReviewItem(
                    review_batch_id=batch_id,
                    presentation_id=sha256_text(f"{batch_id}\0{item.pair_id}\0{orientation}"),
                    pair_id=item.pair_id,
                    left={
                        "record_key": left.record_key,
                        "question": left.display_question,
                        "answer": left.display_answer,
                    },
                    right={
                        "record_key": right.record_key,
                        "question": right.display_question,
                        "answer": right.display_answer,
                    },
                )
            )
        queue_path = batch_path / "queue.jsonl"
        write_immutable_jsonl(queue_path, (item.model_dump(mode="json") for item in queue))
        manifest = {
            "schema_version": "review-batch-manifest-v1",
            "review_batch_id": batch_id,
            "queue_sha256": file_sha256(queue_path),
            "pair_count": len(queue),
            "shuffle_seed": batch_seed,
            "source_run": source_run,
            "assignment": list(assignment),
            "review_status": "PENDING",
        }
        write_immutable_json(batch_path / "manifest.json", manifest)
        paths.append(batch_path)
    return paths


def initialize_reviewer_draft(
    artifact_root: Path, batch_id: str, reviewer_id: str
) -> Path:
    queue_path = artifact_root / "review_batches" / batch_id / "queue.jsonl"
    if not queue_path.exists():
        raise FileNotFoundError(queue_path)
    draft_path = artifact_root / "annotations" / batch_id / f"{reviewer_id}.draft.jsonl"
    if draft_path.exists():
        return draft_path
    rows = [
        {
            "schema_version": "review-decision-draft-v1",
            "review_batch_id": batch_id,
            "pair_id": item["pair_id"],
            "reviewer_id": reviewer_id,
            "label": None,
            "preferred_record_key": None,
            "rationale_tags": [],
            "notes": "",
            "reviewed_at": None,
        }
        for item in read_jsonl(queue_path)
    ]
    write_atomic_jsonl(draft_path, rows, refuse_existing=True)
    return draft_path


def create_uncertain_followup_batches(
    artifact_root: Path,
    final_annotation_files: Sequence[Path],
    *,
    reviewer_id: str,
    seed: int,
    batch_size: int = 100,
) -> list[Path]:
    uncertain: dict[str, ReviewItem] = {}
    original_reviewers: set[str] = set()
    for path in final_annotation_files:
        for row in read_jsonl(path):
            decision = ReviewDecision.model_validate(row)
            if decision.label is not ReviewLabel.UNCERTAIN:
                continue
            original_reviewers.add(decision.reviewer_id)
            queue_path = (
                artifact_root
                / "review_batches"
                / decision.review_batch_id
                / "queue.jsonl"
            )
            queue = {
                item["pair_id"]: ReviewItem.model_validate(item)
                for item in read_jsonl(queue_path)
            }
            uncertain[decision.pair_id] = queue[decision.pair_id]
    if reviewer_id in original_reviewers:
        raise ValueError("UNCERTAIN follow-up must be assigned to a different reviewer")
    values = [uncertain[key] for key in sorted(uncertain)]
    random.Random(seed).shuffle(values)
    paths: list[Path] = []
    for offset in range(0, len(values), batch_size):
        source_items = values[offset : offset + batch_size]
        batch_seed = seed + offset // batch_size
        pair_ids = [item.pair_id for item in source_items]
        batch_id = _batch_id("uncertain-followup", pair_ids, batch_seed)
        batch_path = artifact_root / "review_batches" / batch_id
        rows = [
            item.model_copy(
                update={
                    "review_batch_id": batch_id,
                    "presentation_id": sha256_text(
                        f"{batch_id}\0{item.pair_id}\0followup"
                    ),
                }
            )
            for item in source_items
        ]
        queue_path = batch_path / "queue.jsonl"
        write_immutable_jsonl(
            queue_path, (item.model_dump(mode="json") for item in rows)
        )
        write_immutable_json(
            batch_path / "manifest.json",
            {
                "schema_version": "review-batch-manifest-v1",
                "review_batch_id": batch_id,
                "queue_sha256": file_sha256(queue_path),
                "pair_count": len(rows),
                "shuffle_seed": batch_seed,
                "source_run": "uncertain-followup",
                "assignment": [reviewer_id],
                "review_status": "PENDING",
            },
        )
        paths.append(batch_path)
    return paths


def submit_reviewer_annotations(
    artifact_root: Path, batch_id: str, reviewer_id: str
) -> Path:
    batch_path = artifact_root / "review_batches" / batch_id
    manifest = read_json(batch_path / "manifest.json")
    queue = {row["pair_id"]: row for row in read_jsonl(batch_path / "queue.jsonl")}
    draft_path = artifact_root / "annotations" / batch_id / f"{reviewer_id}.draft.jsonl"
    final_path = artifact_root / "annotations" / batch_id / f"{reviewer_id}.final.jsonl"
    if final_path.exists():
        raise FileExistsError(f"Submitted review is immutable: {final_path}")
    if reviewer_id not in manifest["assignment"]:
        raise ValueError(f"Reviewer {reviewer_id!r} is not assigned to batch {batch_id}")
    decisions = [ReviewDecision.model_validate(row) for row in read_jsonl(draft_path)]
    if {item.pair_id for item in decisions} != set(queue):
        raise ValueError("Annotation pair IDs do not exactly match the review queue")
    if len(decisions) != len(queue):
        raise ValueError("Annotation file contains duplicate pair IDs")
    for decision in decisions:
        if decision.review_batch_id != batch_id or decision.reviewer_id != reviewer_id:
            raise ValueError("Annotation batch or reviewer identity mismatch")
        if decision.preferred_record_key:
            allowed = {
                queue[decision.pair_id]["left"]["record_key"],
                queue[decision.pair_id]["right"]["record_key"],
            }
            if decision.preferred_record_key not in allowed:
                raise ValueError("Preferred record is not a member of the reviewed pair")
    write_immutable_jsonl(
        final_path, (item.model_dump(mode="json") for item in sorted(decisions, key=lambda x: x.pair_id))
    )
    return final_path


def missing_assigned_reviews(
    artifact_root: Path,
    batch_ids: Sequence[str],
    final_annotation_files: Sequence[Path],
) -> set[tuple[str, str]]:
    """Return required ``(pair_id, reviewer_id)`` submissions that are absent."""
    required: set[tuple[str, str]] = set()
    for batch_id in batch_ids:
        batch_path = artifact_root / "review_batches" / batch_id
        manifest = read_json(batch_path / "manifest.json")
        queue_pair_ids = {row["pair_id"] for row in read_jsonl(batch_path / "queue.jsonl")}
        required.update(
            (pair_id, reviewer_id)
            for pair_id in queue_pair_ids
            for reviewer_id in manifest["assignment"]
        )

    submitted: set[tuple[str, str]] = set()
    for path in final_annotation_files:
        for row in read_jsonl(path):
            decision = ReviewDecision.model_validate(row)
            submitted.add((decision.pair_id, decision.reviewer_id))
    return required - submitted


def collect_resolved_decisions(
    final_annotation_files: Sequence[Path],
    adjudication_files: Sequence[Path] = (),
) -> tuple[dict[str, ReviewDecision | AdjudicatedDecision], set[str]]:
    by_pair: dict[str, list[ReviewDecision]] = defaultdict(list)
    for path in final_annotation_files:
        for row in read_jsonl(path):
            decision = ReviewDecision.model_validate(row)
            by_pair[decision.pair_id].append(decision)
    adjudicated: dict[str, AdjudicatedDecision] = {}
    for path in adjudication_files:
        for row in read_jsonl(path):
            adjudicated_decision = AdjudicatedDecision.model_validate(row)
            adjudicated[adjudicated_decision.pair_id] = adjudicated_decision
    resolved: dict[str, ReviewDecision | AdjudicatedDecision] = dict(adjudicated)
    needs_adjudication: set[str] = set()
    for pair_id, decisions in by_pair.items():
        if pair_id in adjudicated:
            continue
        labels = {decision.label for decision in decisions}
        preferences = {decision.preferred_record_key for decision in decisions}
        if ReviewLabel.UNCERTAIN in labels or len(labels) != 1 or len(preferences) != 1:
            needs_adjudication.add(pair_id)
        elif decisions:
            resolved[pair_id] = min(decisions, key=lambda item: item.reviewer_id)
    return resolved, needs_adjudication


def create_adjudication_queue(
    artifact_root: Path,
    batch_id: str,
    final_annotation_files: Sequence[Path],
) -> Path:
    _, needed = collect_resolved_decisions(final_annotation_files)
    source_queue = {
        row["pair_id"]: row
        for row in read_jsonl(artifact_root / "review_batches" / batch_id / "queue.jsonl")
    }
    hashes = {path.name: file_sha256(path) for path in final_annotation_files}
    rows: list[dict[str, Any]] = []
    for pair_id in sorted(needed):
        rows.append(
            {
                "schema_version": "adjudication-item-v1",
                "pair": source_queue[pair_id],
                "annotation_file_hashes": hashes,
                "reviewer_decisions": [
                    row
                    for path in final_annotation_files
                    for row in read_jsonl(path)
                    if row["pair_id"] == pair_id
                ],
            }
        )
    path = artifact_root / "adjudication" / batch_id / "queue.jsonl"
    write_immutable_jsonl(path, rows)
    return path


def create_combined_adjudication_queue(
    artifact_root: Path,
    batch_ids: Sequence[str],
    final_annotation_files: Sequence[Path],
    *,
    adjudication_id: str,
) -> Path:
    """Create one adjudication queue for unresolved decisions across review batches."""
    _, needed = collect_resolved_decisions(final_annotation_files)
    source_queue: dict[str, dict[str, Any]] = {}
    for batch_id in batch_ids:
        for row in read_jsonl(artifact_root / "review_batches" / batch_id / "queue.jsonl"):
            pair_id = str(row["pair_id"])
            if pair_id in source_queue:
                raise ValueError(f"Pair {pair_id} occurs in more than one review batch")
            source_queue[pair_id] = row
    missing = needed - set(source_queue)
    if missing:
        raise ValueError(
            "Unresolved decisions are missing from the supplied review batches: "
            + ", ".join(sorted(missing)[:5])
        )

    annotation_rows = [
        row
        for path in final_annotation_files
        for row in read_jsonl(path)
    ]
    hashes = {path.as_posix(): file_sha256(path) for path in final_annotation_files}
    rows = [
        {
            "schema_version": "adjudication-item-v1",
            "pair": source_queue[pair_id],
            "annotation_file_hashes": hashes,
            "reviewer_decisions": [
                row for row in annotation_rows if row["pair_id"] == pair_id
            ],
        }
        for pair_id in sorted(needed)
    ]
    path = artifact_root / "adjudication" / adjudication_id / "queue.jsonl"
    write_immutable_jsonl(path, rows)
    return path


def initialize_adjudication_draft(
    artifact_root: Path, batch_id: str, adjudicator_id: str
) -> Path:
    queue_path = artifact_root / "adjudication" / batch_id / "queue.jsonl"
    if not queue_path.exists():
        raise FileNotFoundError(queue_path)
    draft_path = artifact_root / "adjudication" / batch_id / "decisions.draft.jsonl"
    if draft_path.exists():
        return draft_path
    rows = [
        {
            "schema_version": "adjudicated-decision-v1",
            "pair_id": row["pair"]["pair_id"],
            "label": None,
            "preferred_record_key": None,
            "adjudicator_id": adjudicator_id,
            "input_annotation_hashes": sorted(row["annotation_file_hashes"].values()),
            "rationale_tags": [],
            "notes": "",
            "adjudicated_at": None,
        }
        for row in read_jsonl(queue_path)
    ]
    write_atomic_jsonl(draft_path, rows, refuse_existing=True)
    return draft_path


def submit_adjudication(
    artifact_root: Path, batch_id: str, adjudicator_id: str
) -> Path:
    directory = artifact_root / "adjudication" / batch_id
    queue = {
        row["pair"]["pair_id"]: row for row in read_jsonl(directory / "queue.jsonl")
    }
    draft_path = directory / "decisions.draft.jsonl"
    final_path = directory / "decisions.jsonl"
    if final_path.exists():
        raise FileExistsError(f"Submitted adjudication is immutable: {final_path}")
    decisions = [AdjudicatedDecision.model_validate(row) for row in read_jsonl(draft_path)]
    if len(decisions) != len(queue) or {item.pair_id for item in decisions} != set(queue):
        raise ValueError("Adjudication decisions do not exactly cover the queue")
    for decision in decisions:
        if decision.adjudicator_id != adjudicator_id:
            raise ValueError("Adjudicator identity mismatch")
        expected_hashes = sorted(
            queue[decision.pair_id]["annotation_file_hashes"].values()
        )
        if sorted(decision.input_annotation_hashes) != expected_hashes:
            raise ValueError("Adjudication input annotation hashes do not match")
        if decision.preferred_record_key:
            pair = queue[decision.pair_id]["pair"]
            allowed = {pair["left"]["record_key"], pair["right"]["record_key"]}
            if decision.preferred_record_key not in allowed:
                raise ValueError("Preferred record is not part of the adjudicated pair")
    write_immutable_jsonl(
        final_path,
        (item.model_dump(mode="json") for item in sorted(decisions, key=lambda x: x.pair_id)),
    )
    return final_path


__all__ = [
    "collect_resolved_decisions",
    "create_adjudication_queue",
    "create_combined_adjudication_queue",
    "create_review_batches",
    "create_uncertain_followup_batches",
    "initialize_adjudication_draft",
    "initialize_reviewer_draft",
    "missing_assigned_reviews",
    "submit_adjudication",
    "submit_reviewer_annotations",
]
