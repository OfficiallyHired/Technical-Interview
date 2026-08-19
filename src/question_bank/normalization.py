from __future__ import annotations

import html
import re
import unicodedata

PREPROCESSING_VERSION = "question-bank-normalization-v1"

_WHITESPACE = re.compile(r"\s+")
_TRAILING_SPACE = re.compile(r"[ \t]+$", re.MULTILINE)
_TOKEN = re.compile(
    r"c\+\+|c#|\.net|==|!=|<=|>=|"
    r"[a-z0-9]+(?:[._/+#+-][a-z0-9+#.-]+)*|[<>]",
    re.IGNORECASE,
)
_PUNCTUATION_TRANSLATION = str.maketrans(
    {
        "“": '"',
        "”": '"',
        "„": '"',
        "‘": "'",
        "’": "'",
        "–": "-",
        "—": "-",
        "…": "...",
        "\u00a0": " ",
        "\u2007": " ",
        "\u202f": " ",
    }
)

# Explicitly audited mojibake only. Never perform a blanket encode/decode round trip.
_MOJIBAKE_REPLACEMENTS = {
    "\u00e2\u20ac\u2122": "’",
    "\u00e2\u20ac\u0153": "“",
    "\u00e2\u20ac\ufffd": "”",
    "\u00e2\u20ac\u201c": "–",
    "\u00e2\u20ac\u201d": "—",
    "\u00e2\u20ac\u00a6": "…",
    "\u00e2\u20ac\u0160": " ",
    "\u00e2\u20ac\u2039": "",
}


def repair_known_mojibake(text: str) -> tuple[str, bool]:
    repaired = text
    for broken, replacement in _MOJIBAKE_REPLACEMENTS.items():
        repaired = repaired.replace(broken, replacement)
    return repaired, repaired != text


def has_suspicious_encoding(text: str) -> bool:
    return "\ufffd" in text or "\u00e2" in text


def display_question(text: str) -> tuple[str, list[str]]:
    normalized = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    normalized, repaired = repair_known_mojibake(normalized)
    warnings: list[str] = []
    if repaired:
        warnings.append("mojibake_repaired")
    if has_suspicious_encoding(normalized):
        warnings.append("suspicious_encoding")
    return _WHITESPACE.sub(" ", normalized).strip(), warnings


def display_answer(text: str) -> tuple[str, list[str]]:
    normalized = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    normalized, repaired = repair_known_mojibake(normalized)
    warnings: list[str] = []
    if repaired:
        warnings.append("answer_mojibake_repaired")
    if has_suspicious_encoding(normalized):
        warnings.append("answer_suspicious_encoding")
    return _TRAILING_SPACE.sub("", normalized).strip(), warnings


def matching_text(text: str) -> str:
    normalized = html.unescape(text)
    normalized = unicodedata.normalize("NFKC", normalized).casefold()
    normalized = normalized.translate(_PUNCTUATION_TRANSLATION)
    normalized = _WHITESPACE.sub(" ", normalized).strip()
    return normalized.rstrip(" ?.!\t\r\n")


def exact_matching_text(text: str) -> str:
    """Conservative key allowed to authorize automatic duplicate merges.

    Quote and dash normalization remain semantic-only: punctuation variants are
    useful candidates, but are not automatic deletion authority.
    """
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return _WHITESPACE.sub(" ", normalized).strip().rstrip(" ?.\t\r\n!")


def matching_tokens(text: str) -> tuple[str, ...]:
    return tuple(match.group(0).casefold() for match in _TOKEN.finditer(matching_text(text)))


__all__ = [
    "PREPROCESSING_VERSION",
    "display_answer",
    "display_question",
    "exact_matching_text",
    "has_suspicious_encoding",
    "matching_text",
    "matching_tokens",
    "repair_known_mojibake",
]
