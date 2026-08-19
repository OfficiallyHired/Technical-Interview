from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_question_bank_core import record

from question_bank.candidates import CandidatePair, CandidateSource, pair_id
from question_bank.configuration import DeduplicationConfig
from question_bank.grouping import build_duplicate_groups
from question_bank.io import read_jsonl
from question_bank.models import PairEvidence, ReviewDecision, ReviewLabel
from question_bank.review import (
    collect_resolved_decisions,
    create_adjudication_queue,
    create_combined_adjudication_queue,
    create_review_batches,
    initialize_reviewer_draft,
    missing_assigned_reviews,
    submit_reviewer_annotations,
)
from question_bank.review_ui import create_adjudication_app, create_review_app


def evidence(left, right) -> PairEvidence:
    candidate = CandidatePair(
        pair_id=pair_id(left.record_key, right.record_key),
        left_record_key=min(left.record_key, right.record_key),
        right_record_key=max(left.record_key, right.record_key),
        candidate_sources=[CandidateSource(method="fuzzy_ratio", rank=1, score=0.9)],
    )
    return PairEvidence(
        **candidate.model_dump(exclude={"schema_version"}),
        run_id="run",
        preprocessing_fingerprint="p" * 64,
    )


def decision(left, right, label: ReviewLabel, preferred: str | None = None) -> ReviewDecision:
    return ReviewDecision(
        review_batch_id="batch",
        pair_id=pair_id(left.record_key, right.record_key),
        reviewer_id="reviewer",
        label=label,
        preferred_record_key=preferred,
        reviewed_at="2026-08-16T00:00:00+00:00",
    )


def test_review_queue_is_blinded_and_submission_is_immutable(tmp_path: Path) -> None:
    left, right = record("a", "Question A?"), record("b", "Question B?")
    batch = create_review_batches(
        tmp_path,
        [evidence(left, right)],
        [left, right],
        source_run="run",
        assignment=["alice"],
        seed=7,
    )[0]
    row = next(read_jsonl(batch / "queue.jsonl"))
    serialized = json.dumps(row)
    assert "similarity" not in serialized
    assert "fuzzy_ratio" not in serialized
    assert "source_path" not in serialized

    draft = initialize_reviewer_draft(tmp_path, batch.name, "alice")
    value = next(read_jsonl(draft))
    value.update(
        {
            "schema_version": "review-decision-v1",
            "label": "DUPLICATE",
            "preferred_record_key": row["left"]["record_key"],
            "reviewed_at": "2026-08-16T00:00:00+00:00",
        }
    )
    draft.write_text(json.dumps(value) + "\n", encoding="utf-8")
    final = submit_reviewer_annotations(tmp_path, batch.name, "alice")
    assert final.exists()
    with pytest.raises(FileExistsError):
        submit_reviewer_annotations(tmp_path, batch.name, "alice")


def test_disagreement_requires_adjudication(tmp_path: Path) -> None:
    left, right = record("a", "A?"), record("b", "B?")
    batch = create_review_batches(
        tmp_path,
        [evidence(left, right)],
        [left, right],
        source_run="run",
        assignment=["alice", "bob"],
        seed=7,
    )[0]
    finals = []
    for reviewer, label in (("alice", "DUPLICATE"), ("bob", "NOT_DUPLICATE")):
        draft = initialize_reviewer_draft(tmp_path, batch.name, reviewer)
        value = next(read_jsonl(draft))
        value.update(
            {
                "schema_version": "review-decision-v1",
                "label": label,
                "preferred_record_key": left.record_key if label == "DUPLICATE" else None,
                "reviewed_at": "2026-08-16T00:00:00+00:00",
            }
        )
        draft.write_text(json.dumps(value) + "\n", encoding="utf-8")
        finals.append(submit_reviewer_annotations(tmp_path, batch.name, reviewer))
    resolved, needed = collect_resolved_decisions(finals)
    assert not resolved
    assert needed == {evidence(left, right).pair_id}
    assert list(read_jsonl(create_adjudication_queue(tmp_path, batch.name, finals)))


def test_combined_adjudication_queue_collects_uncertain_pairs_across_batches(
    tmp_path: Path,
) -> None:
    records = [record(value, f"Question {value}?") for value in ("a", "b", "c", "d")]
    batches = [
        create_review_batches(
            tmp_path,
            [evidence(records[index], records[index + 1])],
            records[index : index + 2],
            source_run=f"run-{index}",
            assignment=["alice"],
            seed=7,
        )[0]
        for index in (0, 2)
    ]
    finals: list[Path] = []
    for batch in batches:
        draft = initialize_reviewer_draft(tmp_path, batch.name, "alice")
        value = next(read_jsonl(draft))
        value.update(
            {
                "schema_version": "review-decision-v1",
                "label": "UNCERTAIN",
                "reviewed_at": "2026-08-16T00:00:00+00:00",
            }
        )
        draft.write_text(json.dumps(value) + "\n", encoding="utf-8")
        finals.append(submit_reviewer_annotations(tmp_path, batch.name, "alice"))

    queue = create_combined_adjudication_queue(
        tmp_path,
        [batch.name for batch in batches],
        finals,
        adjudication_id="calibration-1",
    )
    rows = list(read_jsonl(queue))
    assert len(rows) == 2
    assert {row["pair"]["review_batch_id"] for row in rows} == {
        batch.name for batch in batches
    }

    client = TestClient(
        create_adjudication_app(
            tmp_path,
            "calibration-1",
            "adjudicator-01",
            session_token="test-token",
        )
    )
    state = client.get("/api/review").json()
    assert state["total"] == 2
    assert state["allow_uncertain"] is False
    headers = {"X-Review-Token": "test-token"}
    first = state["items"][0]
    assert client.post(
        f"/api/decisions/{first['pair_id']}",
        headers=headers,
        json={"label": "UNCERTAIN"},
    ).status_code == 400
    for item in state["items"]:
        response = client.post(
            f"/api/decisions/{item['pair_id']}",
            headers=headers,
            json={"label": "NOT_DUPLICATE"},
        )
        assert response.status_code == 200
    submitted = client.post("/api/submit", headers=headers)
    assert submitted.status_code == 200
    assert Path(submitted.json()["final"]).exists()


def test_double_review_coverage_requires_every_assigned_reviewer(tmp_path: Path) -> None:
    left, right = record("a", "A?"), record("b", "B?")
    batch = create_review_batches(
        tmp_path,
        [evidence(left, right)],
        [left, right],
        source_run="calibration",
        assignment=["alice", "bob"],
        seed=7,
    )[0]
    finals = []
    for reviewer in ("alice", "bob"):
        draft = initialize_reviewer_draft(tmp_path, batch.name, reviewer)
        value = next(read_jsonl(draft))
        value.update(
            {
                "schema_version": "review-decision-v1",
                "label": "NOT_DUPLICATE",
                "reviewed_at": "2026-08-16T00:00:00+00:00",
            }
        )
        draft.write_text(json.dumps(value) + "\n", encoding="utf-8")
        finals.append(submit_reviewer_annotations(tmp_path, batch.name, reviewer))

    assert missing_assigned_reviews(tmp_path, [batch.name], finals[:1]) == {
        (evidence(left, right).pair_id, "bob")
    }
    assert not missing_assigned_reviews(tmp_path, [batch.name], finals)


def test_review_ui_saves_valid_decisions_and_submits_only_when_complete(
    tmp_path: Path,
) -> None:
    a, b = record("a", "Question A?"), record("b", "Question B?")
    c, d = record("c", "Question C?"), record("d", "Question D?")
    batch = create_review_batches(
        tmp_path,
        [evidence(a, b), evidence(c, d)],
        [a, b, c, d],
        source_run="ui-test",
        assignment=["alice"],
        seed=7,
    )[0]
    client = TestClient(
        create_review_app(tmp_path, batch.name, "alice", session_token="test-token")
    )

    page = client.get("/")
    assert page.status_code == 200
    assert "Compare the questions" in page.text
    assert page.headers["x-frame-options"] == "DENY"

    state = client.get("/api/review").json()
    assert state["total"] == 2
    assert state["completed"] == 0
    first = state["items"][0]
    headers = {"X-Review-Token": "test-token"}

    assert client.post(
        f"/api/decisions/{first['pair_id']}",
        json={"label": "NOT_DUPLICATE"},
    ).status_code == 403
    invalid_duplicate = client.post(
        f"/api/decisions/{first['pair_id']}",
        headers=headers,
        json={"label": "DUPLICATE"},
    )
    assert invalid_duplicate.status_code == 400

    saved = client.post(
        f"/api/decisions/{first['pair_id']}",
        headers=headers,
        json={
            "label": "DUPLICATE",
            "preferred_record_key": first["left"]["record_key"],
            "notes": "same intent",
        },
    )
    assert saved.status_code == 200
    assert saved.json()["completed"] == 1
    assert client.post("/api/submit", headers=headers).status_code == 400

    second = saved.json()["items"][1]
    saved = client.post(
        f"/api/decisions/{second['pair_id']}",
        headers=headers,
        json={"label": "NOT_DUPLICATE"},
    )
    assert saved.status_code == 200
    assert saved.json()["completed"] == 2

    submitted = client.post("/api/submit", headers=headers)
    assert submitted.status_code == 200
    assert Path(submitted.json()["final"]).exists()
    assert client.post(
        f"/api/decisions/{second['pair_id']}",
        headers=headers,
        json={"label": "UNCERTAIN"},
    ).status_code == 409


def test_semantic_chain_requires_canonical_closure_review() -> None:
    a, b, c = record("a", "Question A"), record("b", "Question B"), record("c", "Question C")
    ab = decision(a, b, ReviewLabel.DUPLICATE, a.record_key)
    bc = decision(b, c, ReviewLabel.DUPLICATE, b.record_key)
    decisions = {ab.pair_id: ab, bc.pair_id: bc}
    endpoints = {
        ab.pair_id: tuple(sorted((a.record_key, b.record_key))),
        bc.pair_id: tuple(sorted((b.record_key, c.record_key))),
    }
    result = build_duplicate_groups(
        [a, b, c], decisions, DeduplicationConfig(), pair_endpoints=endpoints
    )
    assert pair_id(a.record_key, c.record_key) in result.closure_pair_ids
    assert len(result.groups) == 3


def test_not_duplicate_blocks_semantic_component() -> None:
    a, b, c = record("a", "Question A"), record("b", "Question B"), record("c", "Question C")
    ab = decision(a, b, ReviewLabel.DUPLICATE, a.record_key)
    bc = decision(b, c, ReviewLabel.DUPLICATE, b.record_key)
    ac = decision(a, c, ReviewLabel.NOT_DUPLICATE)
    decisions = {item.pair_id: item for item in (ab, bc, ac)}
    endpoints = {
        item.pair_id: tuple(sorted((left.record_key, right.record_key)))
        for item, left, right in ((ab, a, b), (bc, b, c), (ac, a, c))
    }
    result = build_duplicate_groups(
        [a, b, c], decisions, DeduplicationConfig(), pair_endpoints=endpoints
    )
    assert ac.pair_id in result.blocked_pair_ids
    assert len(result.groups) == 3


def test_exact_subgroup_is_safe_without_human_decisions() -> None:
    a = record("a", "What is C++?")
    b = record("b", "  WHAT IS C++? ")
    result = build_duplicate_groups([a, b], {}, DeduplicationConfig())
    assert len(result.groups) == 1
    assert set(result.groups[0].member_record_keys) == {a.record_key, b.record_key}
