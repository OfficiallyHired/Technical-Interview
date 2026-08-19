from __future__ import annotations

import json
import secrets
import threading
import webbrowser
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from question_bank.io import read_json, read_jsonl, utc_now, write_atomic_jsonl
from question_bank.models import (
    AdjudicatedDecision,
    ReviewDecision,
    ReviewItem,
    ReviewLabel,
)
from question_bank.review import (
    initialize_adjudication_draft,
    initialize_reviewer_draft,
    submit_adjudication,
    submit_reviewer_annotations,
)


class DecisionUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: ReviewLabel
    preferred_record_key: str | None = None
    notes: str = Field(default="", max_length=5_000)


class ReviewDraftStore:
    def __init__(self, artifact_root: Path, batch_id: str, reviewer_id: str) -> None:
        self.artifact_root = artifact_root
        self.batch_id = batch_id
        self.reviewer_id = reviewer_id
        self.batch_path = artifact_root / "review_batches" / batch_id
        self.queue_path = self.batch_path / "queue.jsonl"
        self.manifest_path = self.batch_path / "manifest.json"
        self.final_path = artifact_root / "annotations" / batch_id / f"{reviewer_id}.final.jsonl"
        self._lock = threading.Lock()

        manifest = read_json(self.manifest_path)
        if reviewer_id not in manifest["assignment"]:
            raise ValueError(f"Reviewer {reviewer_id!r} is not assigned to batch {batch_id}")
        self.draft_path = initialize_reviewer_draft(artifact_root, batch_id, reviewer_id)
        self.queue = [ReviewItem.model_validate(row) for row in read_jsonl(self.queue_path)]
        if not self.queue:
            raise ValueError("The review batch is empty")
        self._queue_by_id = {item.pair_id: item for item in self.queue}
        if len(self._queue_by_id) != len(self.queue):
            raise ValueError("The review queue contains duplicate pair IDs")
        self._validate_draft(self._read_draft())

    @property
    def submitted(self) -> bool:
        return self.final_path.exists()

    def _read_draft(self) -> list[dict[str, Any]]:
        return list(read_jsonl(self.draft_path))

    def _validate_draft(self, rows: Sequence[dict[str, Any]]) -> None:
        if len(rows) != len(self.queue):
            raise ValueError("The review draft does not exactly cover the review queue")
        if {str(row.get("pair_id")) for row in rows} != set(self._queue_by_id):
            raise ValueError("The review draft pair IDs do not match the review queue")
        for row in rows:
            if row.get("review_batch_id") != self.batch_id:
                raise ValueError("The review draft contains a different batch ID")
            if row.get("reviewer_id") != self.reviewer_id:
                raise ValueError("The review draft contains a different reviewer ID")
            if row.get("label") is None:
                if row.get("schema_version") != "review-decision-draft-v1":
                    raise ValueError("An incomplete draft row has the wrong schema version")
                continue
            self._validate_completed_row(row)

    def _validate_completed_row(self, row: dict[str, Any]) -> ReviewDecision:
        decision = ReviewDecision.model_validate(row)
        queue_item = self._queue_by_id[decision.pair_id]
        allowed = {queue_item.left["record_key"], queue_item.right["record_key"]}
        if decision.preferred_record_key and decision.preferred_record_key not in allowed:
            raise ValueError("The preferred record is not part of this pair")
        return decision

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            draft_by_id = {row["pair_id"]: row for row in self._read_draft()}
            items: list[dict[str, Any]] = []
            completed = 0
            for index, queue_item in enumerate(self.queue):
                decision = draft_by_id[queue_item.pair_id]
                if decision.get("label") is not None:
                    completed += 1
                items.append(
                    {
                        "index": index,
                        "pair_id": queue_item.pair_id,
                        "left": queue_item.left,
                        "right": queue_item.right,
                        "decision": {
                            "label": decision.get("label"),
                            "preferred_record_key": decision.get("preferred_record_key"),
                            "notes": decision.get("notes", ""),
                            "reviewed_at": decision.get("reviewed_at"),
                        },
                    }
                )
            return {
                "batch_id": self.batch_id,
                "reviewer_id": self.reviewer_id,
                "allow_uncertain": True,
                "total": len(items),
                "completed": completed,
                "submitted": self.submitted,
                "items": items,
            }

    def save(self, pair_id: str, update: DecisionUpdate) -> dict[str, Any]:
        with self._lock:
            if self.submitted:
                raise FileExistsError("This batch has already been submitted and is read-only")
            queue_item = self._queue_by_id.get(pair_id)
            if queue_item is None:
                raise KeyError(pair_id)
            allowed = {queue_item.left["record_key"], queue_item.right["record_key"]}
            preferred = update.preferred_record_key
            if update.label is ReviewLabel.DUPLICATE:
                if preferred not in allowed:
                    raise ValueError("Choose which question to keep for a duplicate pair")
            elif preferred is not None:
                raise ValueError("Only a duplicate decision may choose a preferred question")

            rows = self._read_draft()
            updated = False
            for index, row in enumerate(rows):
                if row["pair_id"] != pair_id:
                    continue
                decision = ReviewDecision(
                    review_batch_id=self.batch_id,
                    pair_id=pair_id,
                    reviewer_id=self.reviewer_id,
                    label=update.label,
                    preferred_record_key=preferred,
                    rationale_tags=list(row.get("rationale_tags", [])),
                    notes=update.notes.strip(),
                    reviewed_at=utc_now(),
                )
                rows[index] = decision.model_dump(mode="json")
                updated = True
                break
            if not updated:
                raise KeyError(pair_id)
            self._validate_draft(rows)
            write_atomic_jsonl(self.draft_path, rows)
        return self.snapshot()

    def submit(self) -> Path:
        with self._lock:
            if self.submitted:
                return self.final_path
            rows = self._read_draft()
            self._validate_draft(rows)
            incomplete = sum(row.get("label") is None for row in rows)
            if incomplete:
                raise ValueError(f"Complete all decisions before submission ({incomplete} remaining)")
            return submit_reviewer_annotations(
                self.artifact_root,
                self.batch_id,
                self.reviewer_id,
            )


class AdjudicationDraftStore:
    def __init__(
        self, artifact_root: Path, adjudication_id: str, adjudicator_id: str
    ) -> None:
        self.artifact_root = artifact_root
        self.batch_id = adjudication_id
        self.reviewer_id = adjudicator_id
        self.directory = artifact_root / "adjudication" / adjudication_id
        self.queue_path = self.directory / "queue.jsonl"
        self.final_path = self.directory / "decisions.jsonl"
        self._lock = threading.Lock()

        self.draft_path = initialize_adjudication_draft(
            artifact_root, adjudication_id, adjudicator_id
        )
        self.queue_rows = list(read_jsonl(self.queue_path))
        if not self.queue_rows:
            raise ValueError("The adjudication queue is empty")
        self.queue = [ReviewItem.model_validate(row["pair"]) for row in self.queue_rows]
        self._queue_by_id = {
            item.pair_id: (item, row)
            for item, row in zip(self.queue, self.queue_rows, strict=True)
        }
        if len(self._queue_by_id) != len(self.queue):
            raise ValueError("The adjudication queue contains duplicate pair IDs")
        self._validate_draft(self._read_draft())

    @property
    def submitted(self) -> bool:
        return self.final_path.exists()

    def _read_draft(self) -> list[dict[str, Any]]:
        return list(read_jsonl(self.draft_path))

    def _validate_draft(self, rows: Sequence[dict[str, Any]]) -> None:
        if len(rows) != len(self.queue):
            raise ValueError("The adjudication draft does not exactly cover the queue")
        if {str(row.get("pair_id")) for row in rows} != set(self._queue_by_id):
            raise ValueError("The adjudication draft pair IDs do not match the queue")
        for row in rows:
            if row.get("adjudicator_id") != self.reviewer_id:
                raise ValueError("The adjudication draft contains a different adjudicator ID")
            if row.get("label") is None:
                continue
            decision = AdjudicatedDecision.model_validate(row)
            if decision.label is ReviewLabel.UNCERTAIN:
                raise ValueError("Adjudication decisions must be DUPLICATE or NOT_DUPLICATE")
            queue_item, queue_row = self._queue_by_id[decision.pair_id]
            expected_hashes = sorted(queue_row["annotation_file_hashes"].values())
            if sorted(decision.input_annotation_hashes) != expected_hashes:
                raise ValueError("Adjudication input annotation hashes do not match")
            allowed = {queue_item.left["record_key"], queue_item.right["record_key"]}
            if decision.preferred_record_key and decision.preferred_record_key not in allowed:
                raise ValueError("The preferred record is not part of this pair")

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            draft_by_id = {row["pair_id"]: row for row in self._read_draft()}
            items: list[dict[str, Any]] = []
            completed = 0
            for index, queue_item in enumerate(self.queue):
                decision = draft_by_id[queue_item.pair_id]
                if decision.get("label") is not None:
                    completed += 1
                items.append(
                    {
                        "index": index,
                        "pair_id": queue_item.pair_id,
                        "left": queue_item.left,
                        "right": queue_item.right,
                        "decision": {
                            "label": decision.get("label"),
                            "preferred_record_key": decision.get("preferred_record_key"),
                            "notes": decision.get("notes", ""),
                            "reviewed_at": decision.get("adjudicated_at"),
                        },
                    }
                )
            return {
                "batch_id": self.batch_id,
                "reviewer_id": self.reviewer_id,
                "allow_uncertain": False,
                "total": len(items),
                "completed": completed,
                "submitted": self.submitted,
                "items": items,
            }

    def save(self, pair_id: str, update: DecisionUpdate) -> dict[str, Any]:
        with self._lock:
            if self.submitted:
                raise FileExistsError("This adjudication has already been submitted and is read-only")
            queue_entry = self._queue_by_id.get(pair_id)
            if queue_entry is None:
                raise KeyError(pair_id)
            if update.label is ReviewLabel.UNCERTAIN:
                raise ValueError("Choose DUPLICATE or NOT_DUPLICATE for final adjudication")
            queue_item, queue_row = queue_entry
            allowed = {queue_item.left["record_key"], queue_item.right["record_key"]}
            preferred = update.preferred_record_key
            if update.label is ReviewLabel.DUPLICATE:
                if preferred not in allowed:
                    raise ValueError("Choose which question to keep for a duplicate pair")
            elif preferred is not None:
                raise ValueError("Only a duplicate decision may choose a preferred question")

            rows = self._read_draft()
            for index, row in enumerate(rows):
                if row["pair_id"] != pair_id:
                    continue
                decision = AdjudicatedDecision(
                    pair_id=pair_id,
                    label=update.label,
                    preferred_record_key=preferred,
                    adjudicator_id=self.reviewer_id,
                    input_annotation_hashes=sorted(
                        queue_row["annotation_file_hashes"].values()
                    ),
                    rationale_tags=list(row.get("rationale_tags", [])),
                    notes=update.notes.strip(),
                    adjudicated_at=utc_now(),
                )
                rows[index] = decision.model_dump(mode="json")
                break
            else:
                raise KeyError(pair_id)
            self._validate_draft(rows)
            write_atomic_jsonl(self.draft_path, rows)
        return self.snapshot()

    def submit(self) -> Path:
        with self._lock:
            if self.submitted:
                return self.final_path
            rows = self._read_draft()
            self._validate_draft(rows)
            incomplete = sum(row.get("label") is None for row in rows)
            if incomplete:
                raise ValueError(
                    f"Complete all adjudication decisions before submission ({incomplete} remaining)"
                )
            return submit_adjudication(
                self.artifact_root,
                self.batch_id,
                self.reviewer_id,
            )


class DecisionStore(Protocol):
    def snapshot(self) -> dict[str, Any]: ...

    def save(self, pair_id: str, update: DecisionUpdate) -> dict[str, Any]: ...

    def submit(self) -> Path: ...


def _create_decision_app(store: DecisionStore, token: str, *, title: str) -> FastAPI:
    app = FastAPI(
        title=title,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    def require_token(x_review_token: str | None = Header(default=None)) -> None:
        if not secrets.compare_digest(x_review_token or "", token):
            raise HTTPException(status_code=403, detail="Invalid review session token")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        content = REVIEW_HTML.replace("__SESSION_TOKEN__", json.dumps(token))
        return HTMLResponse(
            content=content,
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": (
                    "default-src 'self'; style-src 'unsafe-inline'; "
                    "script-src 'unsafe-inline'; img-src 'self' data:; connect-src 'self'"
                ),
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
            },
        )

    @app.get("/api/review")
    def review_state() -> dict[str, Any]:
        return store.snapshot()

    @app.post("/api/decisions/{pair_id}")
    def save_decision(
        pair_id: str,
        update: DecisionUpdate,
        x_review_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_review_token)
        try:
            return store.save(pair_id, update)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Unknown review pair") from exc
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/submit")
    def submit_batch(x_review_token: str | None = Header(default=None)) -> dict[str, Any]:
        require_token(x_review_token)
        try:
            final_path = store.submit()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"final": str(final_path), "submitted": True}

    return app


def create_review_app(
    artifact_root: Path,
    batch_id: str,
    reviewer_id: str,
    *,
    session_token: str | None = None,
) -> FastAPI:
    store = ReviewDraftStore(artifact_root, batch_id, reviewer_id)
    token = session_token or secrets.token_urlsafe(32)
    return _create_decision_app(store, token, title="Question-bank blinded review")


def create_adjudication_app(
    artifact_root: Path,
    adjudication_id: str,
    adjudicator_id: str,
    *,
    session_token: str | None = None,
) -> FastAPI:
    store = AdjudicationDraftStore(artifact_root, adjudication_id, adjudicator_id)
    token = session_token or secrets.token_urlsafe(32)
    return _create_decision_app(store, token, title="Question-bank adjudication")


def serve_review_ui(
    artifact_root: Path,
    batch_id: str,
    reviewer_id: str,
    *,
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    import uvicorn

    if not 1 <= port <= 65_535:
        raise ValueError("Review UI port must be between 1 and 65535")
    app = create_review_app(artifact_root, batch_id, reviewer_id)
    url = f"http://127.0.0.1:{port}"
    if open_browser:
        timer = threading.Timer(0.8, webbrowser.open, args=(url,))
        timer.daemon = True
        timer.start()
    print(f"Blinded review UI: {url}")
    print("Keep this terminal open while reviewing. Press Ctrl+C to stop the UI.")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


def serve_adjudication_ui(
    artifact_root: Path,
    adjudication_id: str,
    adjudicator_id: str,
    *,
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    import uvicorn

    if not 1 <= port <= 65_535:
        raise ValueError("Adjudication UI port must be between 1 and 65535")
    app = create_adjudication_app(artifact_root, adjudication_id, adjudicator_id)
    url = f"http://127.0.0.1:{port}"
    if open_browser:
        timer = threading.Timer(0.8, webbrowser.open, args=(url,))
        timer.daemon = True
        timer.start()
    print(f"Adjudication UI: {url}")
    print("Keep this terminal open while adjudicating. Press Ctrl+C to stop the UI.")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


REVIEW_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Question Pair Review</title>
  <style>
    :root {
      color-scheme: light;
      --ink: #17211b;
      --muted: #647269;
      --paper: #f4f1e8;
      --card: #fffdf7;
      --line: #d7d2c5;
      --green: #176b4d;
      --green-soft: #dff3e8;
      --red: #a33a32;
      --red-soft: #fae6e2;
      --amber: #996515;
      --amber-soft: #fff0c9;
      --blue: #315c91;
      --shadow: 0 16px 45px rgba(42, 48, 40, .10);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background:
        radial-gradient(circle at 12% 4%, rgba(23,107,77,.10), transparent 28rem),
        radial-gradient(circle at 92% 90%, rgba(153,101,21,.09), transparent 30rem),
        var(--paper);
      color: var(--ink);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
    }
    button, textarea { font: inherit; }
    .app { max-width: 1560px; margin: 0 auto; padding: 22px 26px 34px; }
    header {
      display: grid;
      grid-template-columns: 1fr auto;
      align-items: center;
      gap: 20px;
      margin-bottom: 18px;
    }
    .eyebrow { color: var(--green); font-weight: 800; font-size: 12px; letter-spacing: .14em; text-transform: uppercase; }
    h1 { margin: 4px 0 2px; font: 700 clamp(25px, 3vw, 38px)/1.1 Georgia, serif; }
    .meta { color: var(--muted); font-size: 14px; }
    .progress-wrap { min-width: min(420px, 38vw); }
    .progress-label { display: flex; justify-content: space-between; font-weight: 750; font-size: 14px; margin-bottom: 7px; }
    .progress { height: 12px; overflow: hidden; border-radius: 999px; background: #ded9cd; }
    .progress > div { height: 100%; width: 0; background: linear-gradient(90deg, var(--green), #35a575); transition: width .25s ease; }
    .layout { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
    .question-card {
      min-width: 0;
      border: 1px solid var(--line);
      background: var(--card);
      border-radius: 18px;
      box-shadow: var(--shadow);
      overflow: hidden;
    }
    .question-head { display: flex; align-items: center; justify-content: space-between; padding: 14px 18px; border-bottom: 1px solid var(--line); background: rgba(255,255,255,.62); }
    .side-label { font-weight: 850; color: var(--green); letter-spacing: .08em; }
    .keep-badge { display: none; border-radius: 999px; background: var(--green-soft); color: var(--green); padding: 5px 10px; font-size: 12px; font-weight: 800; }
    .question-card.preferred { border-color: #55a883; box-shadow: 0 0 0 3px rgba(23,107,77,.12), var(--shadow); }
    .question-card.preferred .keep-badge { display: inline-block; }
    .question { padding: 20px 21px; font: 700 clamp(18px, 2vw, 25px)/1.35 Georgia, serif; border-bottom: 1px solid var(--line); white-space: pre-wrap; }
    .answer-label { padding: 16px 21px 0; color: var(--muted); font-weight: 800; font-size: 12px; letter-spacing: .11em; text-transform: uppercase; }
    .answer { padding: 10px 21px 24px; line-height: 1.62; white-space: pre-wrap; overflow-wrap: anywhere; max-height: 49vh; overflow: auto; }
    .decision-panel { margin-top: 18px; padding: 18px; border: 1px solid var(--line); border-radius: 18px; background: rgba(255,253,247,.86); box-shadow: var(--shadow); }
    .prompt { text-align: center; margin-bottom: 13px; font-weight: 800; }
    .actions { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
    .action {
      min-height: 58px;
      border: 1px solid var(--line);
      border-radius: 13px;
      background: white;
      color: var(--ink);
      padding: 10px 13px;
      cursor: pointer;
      font-weight: 800;
      transition: transform .12s ease, box-shadow .12s ease, border-color .12s ease;
    }
    .action:hover { transform: translateY(-1px); box-shadow: 0 7px 18px rgba(0,0,0,.08); }
    .action.selected { color: white; border-color: transparent; }
    .keep-left.selected, .keep-right.selected { background: var(--green); }
    .not-duplicate.selected { background: var(--red); }
    .uncertain.selected { background: var(--amber); }
    kbd { display: inline-grid; place-items: center; min-width: 22px; height: 22px; margin-right: 5px; padding: 0 5px; border: 1px solid currentColor; border-radius: 5px; font-size: 11px; opacity: .75; }
    .notes-row { display: grid; grid-template-columns: 1fr auto; gap: 12px; align-items: end; margin-top: 14px; }
    label.notes { display: grid; gap: 6px; color: var(--muted); font-size: 13px; font-weight: 700; }
    textarea { width: 100%; min-height: 54px; resize: vertical; border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; background: white; color: var(--ink); }
    .nav { display: flex; gap: 8px; }
    .nav button, .submit {
      border: 1px solid var(--line); border-radius: 10px; background: white; padding: 11px 15px; cursor: pointer; font-weight: 800;
    }
    .submit { background: var(--green); color: white; border-color: var(--green); }
    .submit:disabled { opacity: .45; cursor: not-allowed; }
    .status-row { display: flex; align-items: center; justify-content: space-between; gap: 15px; margin-top: 14px; }
    .save-status { color: var(--muted); font-size: 13px; }
    .pair-strip { display: flex; gap: 6px; overflow-x: auto; padding: 15px 2px 4px; scrollbar-width: thin; }
    .pair-dot { flex: 0 0 auto; width: 34px; height: 30px; border: 1px solid var(--line); border-radius: 8px; background: white; cursor: pointer; font-size: 12px; font-weight: 750; }
    .pair-dot.current { outline: 3px solid rgba(49,92,145,.22); border-color: var(--blue); }
    .pair-dot.DUPLICATE { background: var(--green-soft); color: var(--green); border-color: #9fd1b9; }
    .pair-dot.NOT_DUPLICATE { background: var(--red-soft); color: var(--red); border-color: #e5aca7; }
    .pair-dot.UNCERTAIN { background: var(--amber-soft); color: var(--amber); border-color: #e5c87c; }
    .error { color: var(--red); font-weight: 750; }
    .submitted-banner { display: none; padding: 13px 16px; margin-bottom: 15px; border-radius: 12px; background: var(--green-soft); color: var(--green); font-weight: 800; }
    body.submitted .submitted-banner { display: block; }
    body.submitted .action, body.submitted textarea, body.submitted .submit { pointer-events: none; opacity: .55; }
    @media (max-width: 900px) {
      .app { padding: 15px; }
      header { grid-template-columns: 1fr; }
      .progress-wrap { min-width: 0; }
      .layout { grid-template-columns: 1fr; }
      .actions { grid-template-columns: 1fr 1fr; }
      .answer { max-height: none; }
    }
  </style>
</head>
<body>
  <main class="app">
    <div class="submitted-banner">This batch was submitted successfully and is now read-only.</div>
    <header>
      <div>
        <div class="eyebrow">Blinded duplicate review</div>
        <h1>Compare the questions</h1>
        <div class="meta" id="meta">Loading review batch…</div>
      </div>
      <div class="progress-wrap">
        <div class="progress-label"><span>Progress</span><span id="progressText">0 / 0</span></div>
        <div class="progress"><div id="progressBar"></div></div>
      </div>
    </header>

    <section class="layout">
      <article class="question-card" id="leftCard">
        <div class="question-head"><span class="side-label">QUESTION A</span><span class="keep-badge">KEEP THIS</span></div>
        <div class="question" id="leftQuestion"></div>
        <div class="answer-label">Expected answer</div>
        <div class="answer" id="leftAnswer"></div>
      </article>
      <article class="question-card" id="rightCard">
        <div class="question-head"><span class="side-label">QUESTION B</span><span class="keep-badge">KEEP THIS</span></div>
        <div class="question" id="rightQuestion"></div>
        <div class="answer-label">Expected answer</div>
        <div class="answer" id="rightAnswer"></div>
      </article>
    </section>

    <section class="decision-panel">
      <div class="prompt">Could either question and answer safely replace the other?</div>
      <div class="actions">
        <button class="action keep-left" data-action="left"><kbd>1</kbd>Duplicate — keep A</button>
        <button class="action keep-right" data-action="right"><kbd>2</kbd>Duplicate — keep B</button>
        <button class="action not-duplicate" data-action="not"><kbd>N</kbd>Not duplicate</button>
        <button class="action uncertain" data-action="uncertain"><kbd>U</kbd>Uncertain</button>
      </div>
      <div class="notes-row">
        <label class="notes">Optional note
          <textarea id="notes" maxlength="5000" placeholder="Explain only when useful…"></textarea>
        </label>
        <div class="nav">
          <button id="previous" title="Previous pair (Left arrow)">← Previous</button>
          <button id="next" title="Next pair (Right arrow)">Next →</button>
        </div>
      </div>
      <div class="status-row">
        <span class="save-status" id="saveStatus">Ready</span>
        <button class="submit" id="submit" disabled>Submit completed batch</button>
      </div>
      <div class="pair-strip" id="pairStrip" aria-label="Pair navigation"></div>
    </section>
  </main>
  <script>
    const reviewToken = __SESSION_TOKEN__;
    let state = null;
    let currentIndex = 0;
    let noteTimer = null;

    const byId = id => document.getElementById(id);
    const setText = (id, value) => { byId(id).textContent = value || ""; };

    async function request(url, options = {}) {
      const response = await fetch(url, options);
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(payload.detail || `Request failed (${response.status})`);
      return payload;
    }

    function currentItem() { return state.items[currentIndex]; }

    function decisionAction(item) {
      if (item.decision.label === "DUPLICATE") {
        if (item.decision.preferred_record_key === item.left.record_key) return "left";
        if (item.decision.preferred_record_key === item.right.record_key) return "right";
      }
      if (item.decision.label === "NOT_DUPLICATE") return "not";
      if (item.decision.label === "UNCERTAIN") return "uncertain";
      return null;
    }

    function render() {
      const item = currentItem();
      setText("meta", `Batch ${state.batch_id} · ${state.reviewer_id} · Pair ${currentIndex + 1} of ${state.total}`);
      setText("progressText", `${state.completed} / ${state.total}`);
      byId("progressBar").style.width = `${state.total ? state.completed * 100 / state.total : 0}%`;
      setText("leftQuestion", item.left.question);
      setText("leftAnswer", item.left.answer);
      setText("rightQuestion", item.right.question);
      setText("rightAnswer", item.right.answer);
      byId("notes").value = item.decision.notes || "";

      const selected = decisionAction(item);
      document.querySelectorAll(".action").forEach(button => {
        button.classList.toggle("selected", button.dataset.action === selected);
      });
      byId("leftCard").classList.toggle("preferred", selected === "left");
      byId("rightCard").classList.toggle("preferred", selected === "right");
      byId("previous").disabled = currentIndex === 0;
      byId("next").disabled = currentIndex === state.total - 1;
      byId("submit").disabled = state.completed !== state.total || state.submitted;
      document.querySelector('[data-action="uncertain"]').hidden = !state.allow_uncertain;
      document.body.classList.toggle("submitted", state.submitted);

      const strip = byId("pairStrip");
      strip.replaceChildren();
      state.items.forEach((value, index) => {
        const button = document.createElement("button");
        button.className = `pair-dot ${value.decision.label || ""} ${index === currentIndex ? "current" : ""}`;
        button.textContent = index + 1;
        button.title = value.decision.label || "Not reviewed";
        button.addEventListener("click", () => { currentIndex = index; render(); });
        strip.appendChild(button);
      });
      strip.children[currentIndex]?.scrollIntoView({behavior: "smooth", block: "nearest", inline: "center"});
    }

    async function choose(action, advance = true) {
      if (state.submitted) return;
      const item = currentItem();
      let label;
      let preferred = null;
      if (action === "left" || action === "right") {
        label = "DUPLICATE";
        preferred = action === "left" ? item.left.record_key : item.right.record_key;
      } else if (action === "not") {
        label = "NOT_DUPLICATE";
      } else {
        label = "UNCERTAIN";
      }
      byId("saveStatus").className = "save-status";
      setText("saveStatus", "Saving…");
      try {
        state = await request(`/api/decisions/${item.pair_id}`, {
          method: "POST",
          headers: {"Content-Type": "application/json", "X-Review-Token": reviewToken},
          body: JSON.stringify({label, preferred_record_key: preferred, notes: byId("notes").value})
        });
        byId("saveStatus").className = "save-status";
        setText("saveStatus", "Saved");
        if (advance) {
          const later = state.items.findIndex((value, index) => index > currentIndex && !value.decision.label);
          if (later >= 0) currentIndex = later;
          else if (currentIndex < state.total - 1) currentIndex += 1;
        }
        render();
      } catch (error) {
        byId("saveStatus").className = "save-status error";
        setText("saveStatus", error.message);
      }
    }

    async function saveNote() {
      const action = decisionAction(currentItem());
      if (action && !state.submitted) await choose(action, false);
    }

    document.querySelectorAll(".action").forEach(button => {
      button.addEventListener("click", () => choose(button.dataset.action));
    });
    byId("previous").addEventListener("click", () => { if (currentIndex > 0) { currentIndex--; render(); } });
    byId("next").addEventListener("click", () => { if (currentIndex < state.total - 1) { currentIndex++; render(); } });
    byId("notes").addEventListener("input", () => {
      clearTimeout(noteTimer);
      noteTimer = setTimeout(saveNote, 700);
    });
    byId("submit").addEventListener("click", async () => {
      if (!confirm("Submit this completed batch? Submitted annotations are immutable.")) return;
      try {
        await request("/api/submit", {method: "POST", headers: {"X-Review-Token": reviewToken}});
        state.submitted = true;
        setText("saveStatus", "Batch submitted successfully");
        render();
      } catch (error) {
        byId("saveStatus").className = "save-status error";
        setText("saveStatus", error.message);
      }
    });
    document.addEventListener("keydown", event => {
      if (event.target instanceof HTMLTextAreaElement || !state) return;
      if (event.key === "1") choose("left");
      else if (event.key === "2") choose("right");
      else if (event.key.toLowerCase() === "n") choose("not");
      else if (event.key.toLowerCase() === "u" && state.allow_uncertain) choose("uncertain");
      else if (event.key === "ArrowLeft" && currentIndex > 0) { currentIndex--; render(); }
      else if (event.key === "ArrowRight" && currentIndex < state.total - 1) { currentIndex++; render(); }
    });

    request("/api/review")
      .then(payload => {
        state = payload;
        const firstIncomplete = state.items.findIndex(item => !item.decision.label);
        currentIndex = firstIncomplete >= 0 ? firstIncomplete : 0;
        render();
      })
      .catch(error => {
        byId("saveStatus").className = "save-status error";
        setText("saveStatus", error.message);
      });
  </script>
</body>
</html>
"""


__all__ = [
    "AdjudicationDraftStore",
    "DecisionUpdate",
    "ReviewDraftStore",
    "create_adjudication_app",
    "create_review_app",
    "serve_adjudication_ui",
    "serve_review_ui",
]
