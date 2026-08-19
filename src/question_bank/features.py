from __future__ import annotations

import re
from collections.abc import Iterable

from question_bank.models import CandidatePair, PairEvidence, PreparedRecord
from question_bank.normalization import matching_text

_NEGATIONS = frozenset({"not", "never", "without", "cannot", "can't", "isn't", "aren't"})
_DEFINITION = frozenset({"what", "define", "meaning", "concept"})
_MITIGATION = frozenset(
    {
        "avoid",
        "avoiding",
        "prevent",
        "prevented",
        "preventing",
        "mitigate",
        "mitigating",
        "reduce",
        "reducing",
        "overcome",
        "handle",
    }
)
_BENEFIT = frozenset({"advantage", "advantages", "benefit", "benefits", "strength", "strengths"})
_DRAWBACK = frozenset({"disadvantage", "disadvantages", "limitation", "limitations", "drawback", "drawbacks"})
_IMPLEMENTATION = frozenset({"implement", "implementation", "code", "configure", "setup", "build"})
_CONCEPTUAL = frozenset({"explain", "define", "concept", "theory", "meaning"})
_COMPARISON = frozenset({"compare", "comparison", "difference", "differences", "versus", "vs"})
_EXPLANATION = frozenset({"explain", "describe", "what", "define"})
_SCOPE_WITHIN = frozenset({"within", "single", "one"})
_SCOPE_ACROSS = frozenset({"across", "multiple", "distributed"})
_VERSION = re.compile(r"\b(?:v(?:ersion)?\s*)?\d+(?:\.\d+){1,3}\b", re.IGNORECASE)
_NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")
_OPERATOR = re.compile(r"==|!=|<=|>=|(?<![<>=])<(?![<>=])|(?<![<>=])>(?![<>=])")
_KNOWN_ENTITIES = frozenset(
    {
        "aws", "azure", "gcp", "python", "java", "scala", "julia", "matlab", "r",
        "c++", "c#", ".net", "pytorch", "tensorflow", "keras", "kafka", "spark",
        "hadoop", "postgresql", "mysql", "mongodb", "docker", "kubernetes", "rag",
        "llm", "cnn", "rnn", "svm", "pca", "knn", "sgd", "adam",
    }
)


def set_jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    union = left_set | right_set
    return len(left_set & right_set) / len(union) if union else 0.0


def length_ratio(left: str, right: str) -> float:
    larger = max(len(left), len(right))
    return min(len(left), len(right)) / larger if larger else 1.0


def _token_set(record: PreparedRecord) -> set[str]:
    return set(record.matching_tokens)


def contradiction_guards(left: PreparedRecord, right: PreparedRecord) -> list[str]:
    left_tokens = _token_set(left)
    right_tokens = _token_set(right)
    guards: list[str] = []
    if bool(left_tokens & _NEGATIONS) != bool(right_tokens & _NEGATIONS):
        guards.append("negation_mismatch")
    if (
        bool(left_tokens & _DEFINITION) != bool(right_tokens & _DEFINITION)
        and bool((left_tokens | right_tokens) & _MITIGATION)
    ):
        guards.append("definition_vs_mitigation")
    if (left_tokens & _BENEFIT and right_tokens & _DRAWBACK) or (
        right_tokens & _BENEFIT and left_tokens & _DRAWBACK
    ):
        guards.append("benefit_vs_drawback")
    if (left_tokens & _SCOPE_WITHIN and right_tokens & _SCOPE_ACROSS) or (
        right_tokens & _SCOPE_WITHIN and left_tokens & _SCOPE_ACROSS
    ):
        guards.append("scope_mismatch")
    if (left_tokens & _IMPLEMENTATION and right_tokens & _CONCEPTUAL) or (
        right_tokens & _IMPLEMENTATION and left_tokens & _CONCEPTUAL
    ):
        guards.append("implementation_vs_concept")
    if bool(left_tokens & _COMPARISON) != bool(right_tokens & _COMPARISON) and bool(
        (left_tokens | right_tokens) & _EXPLANATION
    ):
        guards.append("comparison_vs_explanation")

    left_versions = set(_VERSION.findall(left.display_question))
    right_versions = set(_VERSION.findall(right.display_question))
    if left_versions and right_versions and left_versions != right_versions:
        guards.append("version_mismatch")
    left_numbers = set(_NUMBER.findall(left.display_question))
    right_numbers = set(_NUMBER.findall(right.display_question))
    if left_numbers and right_numbers and left_numbers != right_numbers:
        guards.append("number_mismatch")
    left_operators = set(_OPERATOR.findall(left.display_question))
    right_operators = set(_OPERATOR.findall(right.display_question))
    if left_operators and right_operators and left_operators != right_operators:
        guards.append("operator_mismatch")
    left_entities = left_tokens & _KNOWN_ENTITIES
    right_entities = right_tokens & _KNOWN_ENTITIES
    if left_entities and right_entities and not (left_entities & right_entities):
        guards.append("technical_entity_mismatch")
    return sorted(set(guards))


def build_pair_evidence(
    pair: CandidatePair,
    records_by_key: dict[str, PreparedRecord],
    *,
    run_id: str,
    preprocessing_fingerprint: str,
    model_fingerprints: dict[str, str] | None = None,
    answer_prefix_chars: int = 1_000,
) -> PairEvidence:
    try:
        from rapidfuzz import fuzz
    except ImportError as exc:
        raise RuntimeError("RapidFuzz is required to build pair features") from exc
    left = records_by_key[pair.left_record_key]
    right = records_by_key[pair.right_record_key]
    features: dict[str, float | None] = {
        source.method: source.score for source in pair.candidate_sources
    }
    features.update(
        {
            "fuzzy_ratio": float(fuzz.ratio(left.matching_question, right.matching_question)) / 100.0,
            "token_sort_ratio": float(
                fuzz.token_sort_ratio(left.matching_question, right.matching_question)
            )
            / 100.0,
            "token_jaccard": set_jaccard(left.matching_tokens, right.matching_tokens),
            "question_length_ratio": length_ratio(
                left.matching_question, right.matching_question
            ),
            "answer_similarity": float(
                fuzz.ratio(
                    matching_text(left.display_answer[:answer_prefix_chars]),
                    matching_text(right.display_answer[:answer_prefix_chars]),
                )
            )
            / 100.0,
            "topic_jaccard": set_jaccard(
                left.raw.get("topics") or [], right.raw.get("topics") or []
            ),
            "primary_topic_same": float(
                bool(left.raw.get("primary_topic"))
                and left.raw.get("primary_topic") == right.raw.get("primary_topic")
            ),
        }
    )
    return PairEvidence(
        **pair.model_dump(mode="python", exclude={"schema_version"}),
        run_id=run_id,
        features=features,
        guards=contradiction_guards(left, right),
        preprocessing_fingerprint=preprocessing_fingerprint,
        model_fingerprints=model_fingerprints or {},
    )


__all__ = [
    "build_pair_evidence",
    "contradiction_guards",
    "length_ratio",
    "set_jaccard",
]
