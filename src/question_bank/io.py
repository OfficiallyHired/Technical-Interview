from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_json(value: Any) -> str:
    return sha256_text(canonical_json(value))


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def json_line(value: Any) -> str:
    return canonical_json(value) + "\n"


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        assert temporary is not None
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_immutable_bytes(path: Path, payload: bytes) -> bool:
    """Write once. Identical reruns reuse the file; divergent overwrites fail."""
    if path.exists():
        if path.read_bytes() == payload:
            return False
        raise FileExistsError(f"Refusing to overwrite immutable artifact: {path}")
    _atomic_write(path, payload)
    return True


def write_immutable_json(path: Path, value: Any) -> bool:
    payload = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode(
        "utf-8"
    )
    return write_immutable_bytes(path, payload)


def write_immutable_jsonl(path: Path, values: Iterable[Any]) -> bool:
    payload = "".join(json_line(value) for value in values).encode("utf-8")
    return write_immutable_bytes(path, payload)


def write_atomic_json(path: Path, value: Any, *, refuse_existing: bool = False) -> None:
    if refuse_existing and path.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    payload = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode(
        "utf-8"
    )
    _atomic_write(path, payload)


def write_atomic_jsonl(
    path: Path, values: Iterable[Any], *, refuse_existing: bool = False
) -> None:
    if refuse_existing and path.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    payload = "".join(json_line(value) for value in values).encode("utf-8")
    _atomic_write(path, payload)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise TypeError(f"Expected JSON object at {path}:{line_number}")
            yield value


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "canonical_json",
    "file_sha256",
    "json_line",
    "read_json",
    "read_jsonl",
    "sha256_bytes",
    "sha256_json",
    "sha256_text",
    "utc_now",
    "write_atomic_json",
    "write_atomic_jsonl",
    "write_immutable_bytes",
    "write_immutable_json",
    "write_immutable_jsonl",
]
