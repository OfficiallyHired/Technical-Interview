from __future__ import annotations

from retrieval.dedup.normalization import (
    fts_text,
    length_ratio,
    lexical_cosine,
    normalize_text,
    pair_id,
    token_jaccard,
)


def test_normalization_is_unicode_and_punctuation_stable() -> None:
    assert normalize_text("  What’s  K‑Means? ") == "what s k means"
    assert normalize_text("PYTHON: Lists vs. Tuples") == "python lists vs tuples"


def test_fts_text_removes_question_framing_but_keeps_subject() -> None:
    assert fts_text("What is the difference between lists and tuples in Python?") == (
        "lists tuples python"
    )


def test_pair_id_is_order_independent() -> None:
    assert pair_id("left", "right") == pair_id("right", "left")


def test_pair_features_handle_reordering_and_empty_values() -> None:
    assert token_jaccard("Python lists and tuples", "tuples and Python lists") == 1.0
    assert lexical_cosine("Python lists and tuples", "tuples and Python lists") == 1.0
    assert lexical_cosine("Python language", "SQL database") == 0.0
    assert length_ratio("", "") == 1.0
