"""ExperimentLogger — append-only, crash-safe JSONL logger for experiment runs.

Each call to log_run() writes one JSON line immediately to disk.
One file per experiment session (timestamped), plus a manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

_REQUIRED_FIELDS = frozenset(
    {
        "example_id",
        "method_id",
        "criterion",
    }
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _git_sha() -> str:
    """Return short git SHA of HEAD, or 'unknown' if not in a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=_REPO_ROOT,
            timeout=5,
        )
        return result.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _file_hash(path: Path) -> str:
    """SHA-256 hex digest of a file (first 12 chars)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


class ExperimentLogger:
    """Append-only experiment logger backed by a JSONL file.

    Usage::

        with ExperimentLogger() as logger:
            logger.log_run(example_id="q1", method_id="A0", criterion="depth", ...)
    """

    def __init__(
        self,
        output_dir: Path | str | None = None,
        dataset_path: Path | str | None = None,
        methods: list[str] | None = None,
        model_versions: dict[str, str] | None = None,
        filename: str = "runs.jsonl",
    ) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        if output_dir is None:
            output_dir = _REPO_ROOT / "data" / "experiment_logs" / ts
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

        self._jsonl_path = self._output_dir / filename
        self._fh = open(self._jsonl_path, "a", encoding="utf-8")

        self._git_sha = _git_sha()
        self._start_time = datetime.now(timezone.utc).isoformat()
        self._dataset_path = str(dataset_path) if dataset_path else None
        self._dataset_hash = (
            _file_hash(Path(dataset_path)) if dataset_path and Path(dataset_path).exists() else None
        )
        self._methods = methods or []
        self._model_versions = model_versions or {}

    # -- Context manager ---------------------------------------------------

    def __enter__(self) -> ExperimentLogger:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._write_manifest()
        self._fh.close()

    # -- Public API --------------------------------------------------------

    def log_run(self, **fields: Any) -> str:
        """Log a single successful run. Returns the assigned run_id."""
        missing = _REQUIRED_FIELDS - set(fields.keys())
        if missing:
            raise ValueError(f"Missing required fields: {missing}")

        run_id = str(uuid.uuid4())
        record = {
            "run_id": run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "example_id": fields.get("example_id"),
            "method_id": fields.get("method_id"),
            "criterion": fields.get("criterion"),
            "repeat_index": fields.get("repeat_index", 0),
            "model_name": fields.get("model_name"),
            "temperature": fields.get("temperature", 0.0),
            "seed": fields.get("seed"),
            "score_raw": fields.get("score_raw"),
            "score_normalized": fields.get("score_normalized"),
            "latency_ms": fields.get("latency_ms"),
            "prompt_tokens": fields.get("prompt_tokens"),
            "completion_tokens": fields.get("completion_tokens"),
            "estimated_cost_usd": fields.get("estimated_cost_usd"),
            "raw_output": fields.get("raw_output"),
            "intermediate": fields.get("intermediate"),
            "error": None,
            "retry_count": fields.get("retry_count", 0),
            "topic": fields.get("topic"),
            "mock_answer_id": fields.get("mock_answer_id"),
            "category": fields.get("category"),
            "code_git_sha": self._git_sha,
        }
        self._write_line(record)
        return run_id

    def log_error(
        self,
        example_id: str,
        method_id: str,
        criterion: str,
        exc: BaseException,
        **partial_fields: Any,
    ) -> str:
        """Log a failed run so it's visible in analysis."""
        run_id = str(uuid.uuid4())
        record = {
            "run_id": run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "example_id": example_id,
            "method_id": method_id,
            "criterion": criterion,
            "repeat_index": partial_fields.get("repeat_index", 0),
            "model_name": partial_fields.get("model_name"),
            "temperature": partial_fields.get("temperature"),
            "seed": partial_fields.get("seed"),
            "score_raw": None,
            "score_normalized": None,
            "latency_ms": partial_fields.get("latency_ms"),
            "prompt_tokens": partial_fields.get("prompt_tokens"),
            "completion_tokens": partial_fields.get("completion_tokens"),
            "estimated_cost_usd": partial_fields.get("estimated_cost_usd"),
            "raw_output": partial_fields.get("raw_output"),
            "intermediate": partial_fields.get("intermediate"),
            "error": f"{type(exc).__name__}: {exc}",
            "retry_count": partial_fields.get("retry_count", 0),
            "topic": partial_fields.get("topic"),
            "mock_answer_id": partial_fields.get("mock_answer_id"),
            "category": partial_fields.get("category"),
            "code_git_sha": self._git_sha,
        }
        self._write_line(record)
        return run_id

    def flush(self) -> None:
        """No-op for interface clarity — writes are already flushed per-line."""
        self._fh.flush()

    def to_dataframe(self) -> pd.DataFrame:
        """Re-read runs.jsonl from disk and return a DataFrame.

        Reads from disk (not an in-memory buffer) so partial/crashed runs are
        included.
        """
        records = []
        if self._jsonl_path.exists():
            with open(self._jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
        return pd.DataFrame(records)

    def get_completed_keys(self) -> set[tuple[str, str, str, int]]:
        """Return set of (example_id, method_id, criterion, repeat_index) for
        all successfully completed runs (error is None) in the current log file."""
        keys: set[tuple[str, str, str, int]] = set()
        if self._jsonl_path.exists():
            with open(self._jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    if record.get("error") is None:
                        keys.add((
                            record["example_id"],
                            record["method_id"],
                            record["criterion"],
                            record.get("repeat_index", 0),
                        ))
        return keys

    @property
    def output_dir(self) -> Path:
        return self._output_dir

    @property
    def jsonl_path(self) -> Path:
        return self._jsonl_path

    # -- Internals ---------------------------------------------------------

    def _write_line(self, record: dict[str, Any]) -> None:
        """Write one JSON line and flush immediately."""
        self._fh.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")
        self._fh.flush()

    def _write_manifest(self) -> None:
        """Write manifest.json summarising the experiment session."""
        manifest = {
            "dataset_path": self._dataset_path,
            "dataset_hash": self._dataset_hash,
            "methods_included": self._methods,
            "model_versions": self._model_versions,
            "start_time_utc": self._start_time,
            "end_time_utc": datetime.now(timezone.utc).isoformat(),
            "code_git_sha": self._git_sha,
            "runs_jsonl": str(self._jsonl_path),
        }
        manifest_path = self._output_dir / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
