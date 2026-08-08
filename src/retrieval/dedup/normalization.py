from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Mapping
from functools import lru_cache
from math import sqrt
from typing import Any

from retrieval.text import (
    collapse_whitespace,
    content_hash,
    fts_text,
    normalize_text,
    normalized_tokens,
    sha256_text,
    stable_json,
)


def pair_id(left_id: str, right_id: str) -> str:
    left, right = sorted((left_id, right_id))
    return sha256_text(f"{left}\0{right}")[:24]


def token_jaccard(left: str, right: str) -> float:
    left_tokens = set(normalized_tokens(left))
    right_tokens = set(normalized_tokens(right))
    union = left_tokens | right_tokens
    return len(left_tokens & right_tokens) / len(union) if union else 1.0


@lru_cache(maxsize=20_000)
def _term_frequency(text: str) -> tuple[Counter[str], float]:
    counts = Counter(normalized_tokens(text))
    norm = sqrt(sum(count * count for count in counts.values()))
    return counts, norm


def lexical_cosine(left: str, right: str) -> float:
    """Cosine similarity between normalized term-frequency vectors."""
    left_counts, left_norm = _term_frequency(left)
    right_counts, right_norm = _term_frequency(right)
    if not left_norm and not right_norm:
        return 1.0
    if not left_norm or not right_norm:
        return 0.0
    if len(left_counts) > len(right_counts):
        left_counts, right_counts = right_counts, left_counts
    dot = sum(
        count * right_counts.get(token, 0) for token, count in left_counts.items()
    )
    return dot / (left_norm * right_norm)


def set_jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    union = left_set | right_set
    return len(left_set & right_set) / len(union) if union else 0.0


def length_ratio(left: str, right: str) -> float:
    smaller = min(len(left), len(right))
    larger = max(len(left), len(right))
    return smaller / larger if larger else 1.0


def differing_tokens(left: str, right: str) -> tuple[list[str], list[str]]:
    left_tokens = set(normalized_tokens(left))
    right_tokens = set(normalized_tokens(right))
    return sorted(left_tokens - right_tokens), sorted(right_tokens - left_tokens)


def input_fingerprint(records: Iterable[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for record in records:
        digest.update(str(record.get("id", "")).encode("utf-8"))
        digest.update(b"\0")
        digest.update(content_hash(record).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


__all__ = [
    "collapse_whitespace",
    "content_hash",
    "differing_tokens",
    "fts_text",
    "input_fingerprint",
    "length_ratio",
    "lexical_cosine",
    "normalize_text",
    "normalized_tokens",
    "pair_id",
    "set_jaccard",
    "sha256_text",
    "stable_json",
    "token_jaccard",
]
