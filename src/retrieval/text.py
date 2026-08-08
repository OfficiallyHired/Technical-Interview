from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Mapping
from typing import Any

_WHITESPACE = re.compile(r"\s+")
_TOKEN = re.compile(r"\w+", re.UNICODE)
QUESTION_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "between",
        "by",
        "can",
        "compare",
        "could",
        "define",
        "describe",
        "did",
        "difference",
        "do",
        "does",
        "explain",
        "for",
        "from",
        "give",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "should",
        "that",
        "the",
        "these",
        "this",
        "to",
        "use",
        "using",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "why",
        "with",
        "would",
        "you",
        "your",
    }
)


def collapse_whitespace(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(_TOKEN.findall(normalized))


def normalized_tokens(text: str) -> tuple[str, ...]:
    return tuple(normalize_text(text).split())


def fts_text(text: str) -> str:
    tokens = [
        token
        for token in normalized_tokens(text)
        if token not in QUESTION_STOPWORDS and len(token) > 1
    ]
    return " ".join(tokens or normalized_tokens(text))


def fts_query(text: str) -> str:
    """Return a safe OR query; no caller text is interpreted as FTS syntax."""
    return " OR ".join(
        f'"{token.replace(chr(34), chr(34) * 2)}"' for token in fts_text(text).split()
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def content_hash(record: Mapping[str, Any]) -> str:
    return sha256_text(stable_json(record))


def input_fingerprint(records: Iterable[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    ordered = sorted(records, key=lambda record: str(record.get("id", "")))
    for record in ordered:
        digest.update(str(record.get("id", "")).encode("utf-8"))
        digest.update(b"\0")
        digest.update(content_hash(record).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


__all__ = [
    "QUESTION_STOPWORDS",
    "collapse_whitespace",
    "content_hash",
    "fts_query",
    "fts_text",
    "input_fingerprint",
    "normalize_text",
    "normalized_tokens",
    "sha256_text",
    "stable_json",
]
