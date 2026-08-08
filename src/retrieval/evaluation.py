from __future__ import annotations

import hashlib
import json
import math
import os
import random
import resource
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from core import CandidateProfile
from retrieval.collections import (
    QuestionCollectionManager,
    generation_digest,
    generation_name,
)
from retrieval.config import RetrievalSettings
from retrieval.embeddings import LocalEmbeddingProvider
from retrieval.exceptions import EvaluationError
from retrieval.loader import LoadedCorpus, QuestionBankLoader, canonical_json
from retrieval.model_specs import (
    QWEN_NATIVE,
    SNOWFLAKE_NATIVE,
    get_model_spec,
    model_specs_fingerprint,
)
from retrieval.queries import ProfileQueryBuilder, QueryIntent
from retrieval.repository import QuestionRepository

ALPHA_GRID = (0.25, 0.50, 0.65, 0.75, 1.00)
POOL_DEPTH = 40
METRIC_DEPTH = 10
BOOTSTRAP_SAMPLES = 10_000
EVALUATION_SEED = 20260806


class EvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_id: str = Field(min_length=1)
    profile_id: str = Field(min_length=1)
    profile_path: str = Field(min_length=1)
    focus_position: int = Field(ge=0)
    split: Literal["dev", "test"]
    domain: str = Field(min_length=1)
    critical_subgroups: list[str] = Field(default_factory=list)


class EncoderCases(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["encoder-cases-v1"] = "encoder-cases-v1"
    split_seed: int = EVALUATION_SEED
    cases: list[EvaluationCase]

    @model_validator(mode="after")
    def validate_design(self) -> EncoderCases:
        query_ids = [case.query_id for case in self.cases]
        if len(query_ids) != len(set(query_ids)):
            raise ValueError("Evaluation query IDs must be unique")
        profile_splits: dict[str, set[str]] = defaultdict(set)
        for case in self.cases:
            profile_splits[case.profile_id].add(case.split)
        leaked = [key for key, splits in profile_splits.items() if len(splits) != 1]
        if leaked:
            raise ValueError(
                "Complete profiles must stay in one split: " + ", ".join(leaked)
            )
        if len(self.cases) < 60 or len(profile_splits) < 12:
            raise ValueError(
                "Encoder selection requires at least 60 queries from 12 profiles"
            )
        if {case.split for case in self.cases} != {"dev", "test"}:
            raise ValueError("Evaluation cases require both dev and test splits")
        profiles_per_split = {
            split: sum(
                next(iter(splits)) == split for splits in profile_splits.values()
            )
            for split in ("dev", "test")
        }
        if profiles_per_split["dev"] != round(len(profile_splits) * 0.40):
            raise ValueError(
                "Evaluation profiles must use the frozen 40% dev / 60% test split"
            )
        cases_per_split = {
            split: sum(case.split == split for case in self.cases)
            for split in ("dev", "test")
        }
        if cases_per_split["dev"] < 20 or cases_per_split["test"] < 30:
            raise ValueError(
                "Evaluation requires at least 20 dev and 30 test focus queries"
            )
        return self


class JudgmentCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_id: str
    question: str
    answer: str
    relevance: int | None = Field(default=None, ge=0, le=3)
    seniority_appropriate: bool | None = None
    answer_usable: bool | None = None


class JudgmentCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_id: str
    profile_id: str
    split: Literal["dev", "test"]
    domain: str
    focus_source: str
    seniority: str
    query: str
    critical_subgroups: list[str] = Field(default_factory=list)
    candidates: list[JudgmentCandidate]


class EncoderJudgments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["encoder-judgments-v1"] = "encoder-judgments-v1"
    status: Literal["draft", "adjudicated"] = "draft"
    corpus_fingerprint: str
    cases_fingerprint: str
    model_specs_fingerprint: str
    pool_configuration_fingerprint: str
    shuffle_seed: int = EVALUATION_SEED
    second_review_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    weighted_agreement: float | None = Field(default=None, ge=0.0, le=1.0)
    cases: list[JudgmentCase]

    def require_adjudicated(self) -> None:
        if self.status != "adjudicated":
            raise EvaluationError("Encoder judgments are still a draft")
        if self.second_review_fraction < 0.20:
            raise EvaluationError("At least 20% of cases require a second review")
        for case in self.cases:
            for candidate in case.candidates:
                if (
                    candidate.relevance is None
                    or candidate.seniority_appropriate is None
                    or candidate.answer_usable is None
                ):
                    raise EvaluationError(
                        f"Judgment {case.query_id}/{candidate.question_id} is incomplete"
                    )


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def load_cases(path: Path, repository_root: Path) -> tuple[EncoderCases, str]:
    try:
        cases = EncoderCases.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EvaluationError(f"Invalid encoder case manifest: {path}") from exc
    profile_payloads: dict[str, Any] = {}
    for case in cases.cases:
        profile_path = _resolve_inside(repository_root, case.profile_path)
        try:
            profile = CandidateProfile.model_validate_json(
                profile_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as exc:
            raise EvaluationError(
                f"Invalid evaluation profile: {case.profile_path}"
            ) from exc
        if case.focus_position >= len(profile.interview_focus_topics):
            raise EvaluationError(
                f"Case {case.query_id} references missing focus {case.focus_position}"
            )
        profile_payloads[case.profile_id] = profile.model_dump(mode="json")
    fingerprint = sha256_json(
        {
            "cases": cases.model_dump(mode="json"),
            "profiles": profile_payloads,
        }
    )
    return cases, fingerprint


def load_judgments(path: Path) -> tuple[EncoderJudgments, str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        judgments = EncoderJudgments.model_validate(payload)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise EvaluationError(f"Invalid encoder judgments: {path}") from exc
    return judgments, sha256_json(payload)


def pool_configuration_fingerprint() -> str:
    return sha256_json(
        {
            "depth": POOL_DEPTH,
            "alphas": ALPHA_GRID,
            "systems": [
                "snowflake-exact",
                "qwen-native-exact",
                "qwen-768-exact",
                "snowflake-hybrid-all-alpha",
                "qwen-hybrid-all-alpha",
                "bm25",
            ],
            "seed": EVALUATION_SEED,
        }
    )


def ndcg_at_k(ranking: list[str], grades: dict[str, int], k: int = 10) -> float:
    gains = [grades.get(identifier, 0) for identifier in ranking[:k]]
    dcg = sum(
        (2**grade - 1) / math.log2(position + 2) for position, grade in enumerate(gains)
    )
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(
        (2**grade - 1) / math.log2(position + 2) for position, grade in enumerate(ideal)
    )
    return dcg / idcg if idcg else 0.0


def mrr_at_k(ranking: list[str], grades: dict[str, int], k: int = 10) -> float:
    for position, identifier in enumerate(ranking[:k], start=1):
        if grades.get(identifier, 0) >= 2:
            return 1.0 / position
    return 0.0


def precision_at_k(ranking: list[str], grades: dict[str, int], k: int = 10) -> float:
    if k <= 0:
        return 0.0
    relevant = sum(grades.get(identifier, 0) >= 2 for identifier in ranking[:k])
    return relevant / k


def recall_at_k(ranking: list[str], grades: dict[str, int], k: int = 40) -> float:
    total = sum(grade >= 2 for grade in grades.values())
    if total == 0:
        return 0.0
    found = sum(grades.get(identifier, 0) >= 2 for identifier in ranking[:k])
    return found / total


def paired_cluster_bootstrap(
    left: dict[str, float],
    right: dict[str, float],
    query_profiles: dict[str, str],
    *,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = EVALUATION_SEED,
) -> tuple[float, float]:
    query_ids = sorted(set(left) & set(right))
    profiles: dict[str, list[str]] = defaultdict(list)
    for query_id in query_ids:
        profiles[query_profiles[query_id]].append(query_id)
    profile_ids = sorted(profiles)
    if not profile_ids:
        return 0.0, 0.0
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(samples):
        sampled_queries: list[str] = []
        for _position in profile_ids:
            sampled = rng.choice(profile_ids)
            sampled_queries.extend(profiles[sampled])
        delta = statistics.fmean(
            left[query_id] - right[query_id] for query_id in sampled_queries
        )
        deltas.append(delta)
    deltas.sort()
    lower = deltas[int(0.025 * (samples - 1))]
    upper = deltas[int(0.975 * (samples - 1))]
    return lower, upper


def exact_rankings(
    question_vectors: np.ndarray,
    query_vectors: np.ndarray,
    corpus: LoadedCorpus,
    intents: list[QueryIntent],
    *,
    limit: int = POOL_DEPTH,
) -> list[list[str]]:
    if question_vectors.shape[0] != len(corpus.records):
        raise EvaluationError("Exact-ranking vector/corpus count mismatch")
    identifiers = np.asarray([record.id for record in corpus.records], dtype=object)
    groups: list[list[str]] = []
    for vector, intent in zip(query_vectors, intents, strict=True):
        scores = question_vectors @ vector
        if intent.target_seniority is not None:
            allowed = np.asarray(
                [
                    intent.target_seniority.value in record.seniority
                    for record in corpus.records
                ],
                dtype=bool,
            )
            scores = np.where(allowed, scores, -np.inf)
        order = np.lexsort((identifiers, -scores))
        groups.append(
            [str(identifiers[index]) for index in order if np.isfinite(scores[index])][
                :limit
            ]
        )
    return groups


def _resolve_inside(repository_root: Path, value: str) -> Path:
    root = repository_root.resolve()
    path = Path(value)
    resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise EvaluationError(f"Evaluation path leaves repository root: {value}")
    return resolved


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _load_case_intents(
    cases: EncoderCases, repository_root: Path
) -> tuple[list[QueryIntent], dict[str, CandidateProfile]]:
    builder = ProfileQueryBuilder()
    profiles: dict[str, CandidateProfile] = {}
    intents: list[QueryIntent] = []
    for case in cases.cases:
        if case.profile_id not in profiles:
            path = _resolve_inside(repository_root, case.profile_path)
            profiles[case.profile_id] = CandidateProfile.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        built = builder.build(profiles[case.profile_id])
        intents.append(built[case.focus_position])
    return intents, profiles


def _normalize_truncation(vectors: np.ndarray, dimension: int) -> np.ndarray:
    truncated = np.asarray(vectors[:, :dimension], dtype=np.float32)
    norms = np.linalg.norm(truncated, axis=1, keepdims=True)
    if np.any(norms <= 0) or not np.isfinite(norms).all():
        raise EvaluationError("Matryoshka truncation produced an invalid vector")
    return np.asarray(truncated / norms, dtype=np.float32)


def _cached_document_vectors(
    provider: LocalEmbeddingProvider,
    corpus: LoadedCorpus,
    settings: RetrievalSettings,
) -> np.ndarray:
    digest = generation_digest(corpus, provider.spec, settings)
    path = settings.evaluation_cache_dir / f"{provider.spec.key}-{digest}.npy"
    expected_shape = (len(corpus.records), provider.spec.output_dimension)
    if path.exists():
        try:
            vectors = np.load(path, allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise EvaluationError(f"Invalid evaluation vector cache: {path}") from exc
    else:
        vectors = provider.encode_documents(
            [record.question for record in corpus.records]
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            with temporary.open("wb") as handle:
                np.save(handle, vectors, allow_pickle=False)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.shape != expected_shape or not np.isfinite(vectors).all():
        raise EvaluationError(
            f"Evaluation vector cache has shape {vectors.shape}; expected {expected_shape}"
        )
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
        raise EvaluationError("Evaluation vector cache contains unnormalized vectors")
    return vectors


def _rankings_by_query(
    groups: list[list[str]], cases: EncoderCases
) -> dict[str, list[str]]:
    return {
        case.query_id: group for case, group in zip(cases.cases, groups, strict=True)
    }


def _hybrid_rankings(
    repository: QuestionRepository,
    cases: EncoderCases,
    intents: list[QueryIntent],
    vectors: np.ndarray,
    *,
    alpha: float,
    timings: list[float] | None = None,
    split: Literal["dev", "test"] | None = None,
) -> dict[str, list[str]]:
    rankings: dict[str, list[str]] = {}
    for case, intent, vector in zip(cases.cases, intents, vectors, strict=True):
        if split is not None and case.split != split:
            continue
        started = time.perf_counter()
        hits = repository.hybrid_search(
            query=intent.query,
            vector=vector.tolist(),
            seniority=(
                intent.target_seniority.value
                if intent.target_seniority is not None
                else None
            ),
            limit=POOL_DEPTH,
            alpha=alpha,
        )
        if timings is not None:
            timings.append((time.perf_counter() - started) * 1000.0)
        rankings[case.query_id] = [hit.id for hit in hits]
    return rankings


def prepare_encoder_judgments(
    client: Any,
    settings: RetrievalSettings,
    *,
    cases_path: Path,
    output_path: Path,
    provider_factory: Any = LocalEmbeddingProvider,
) -> dict[str, Any]:
    if output_path.exists():
        raise EvaluationError(
            f"Refusing to overwrite existing judgments: {output_path}"
        )
    cases, cases_fingerprint = load_cases(cases_path, settings.repository_root)
    corpus = QuestionBankLoader(settings.corpus_path, settings.repository_root).load()
    collections = QuestionCollectionManager(client, settings)
    specs = (SNOWFLAKE_NATIVE, QWEN_NATIVE, get_model_spec("qwen-768"))
    names = {spec.key: generation_name(corpus, spec, settings) for spec in specs}
    for spec in specs:
        collections.verify_generation(
            names[spec.key], expected_spec=spec, expected_corpus=corpus
        )
    intents, _profiles = _load_case_intents(cases, settings.repository_root)
    query_texts = [intent.query for intent in intents]
    snow = provider_factory(SNOWFLAKE_NATIVE, settings)
    qwen = provider_factory(QWEN_NATIVE, settings)
    try:
        snow_documents = _cached_document_vectors(snow, corpus, settings)
        snow_queries = snow.encode_queries(query_texts)
        qwen_documents = _cached_document_vectors(qwen, corpus, settings)
        qwen_queries = qwen.encode_queries(query_texts)
        qwen_768_documents = _normalize_truncation(qwen_documents, 768)
        qwen_768_queries = _normalize_truncation(qwen_queries, 768)
        rankings: dict[str, dict[str, list[str]]] = {
            "snowflake-exact": _rankings_by_query(
                exact_rankings(snow_documents, snow_queries, corpus, intents), cases
            ),
            "qwen-native-exact": _rankings_by_query(
                exact_rankings(qwen_documents, qwen_queries, corpus, intents), cases
            ),
            "qwen-768-exact": _rankings_by_query(
                exact_rankings(qwen_768_documents, qwen_768_queries, corpus, intents),
                cases,
            ),
        }
        snow_repository = QuestionRepository(client, names[SNOWFLAKE_NATIVE.key])
        qwen_repository = QuestionRepository(client, names[QWEN_NATIVE.key])
        for alpha in ALPHA_GRID:
            rankings[f"snowflake-hybrid-{alpha:.2f}"] = _hybrid_rankings(
                snow_repository, cases, intents, snow_queries, alpha=alpha
            )
            rankings[f"qwen-hybrid-{alpha:.2f}"] = _hybrid_rankings(
                qwen_repository, cases, intents, qwen_queries, alpha=alpha
            )
        rankings["bm25"] = _hybrid_rankings(
            snow_repository, cases, intents, snow_queries, alpha=0.0
        )
    finally:
        snow.close()
        qwen.close()

    by_id = {record.id: record for record in corpus.records}
    judgment_cases: list[JudgmentCase] = []
    for case, intent in zip(cases.cases, intents, strict=True):
        pooled: set[str] = set()
        for system in rankings.values():
            pooled.update(system[case.query_id][:POOL_DEPTH])
        ordered = sorted(pooled)
        random.Random(f"{EVALUATION_SEED}:{case.query_id}").shuffle(ordered)
        judgment_cases.append(
            JudgmentCase(
                query_id=case.query_id,
                profile_id=case.profile_id,
                split=case.split,
                domain=case.domain,
                focus_source=intent.source.value,
                seniority=(
                    intent.target_seniority.value
                    if intent.target_seniority is not None
                    else "unspecified"
                ),
                query=intent.query,
                critical_subgroups=case.critical_subgroups,
                candidates=[
                    JudgmentCandidate(
                        question_id=identifier,
                        question=by_id[identifier].question,
                        answer=by_id[identifier].answer,
                    )
                    for identifier in ordered
                ],
            )
        )
    draft = EncoderJudgments(
        corpus_fingerprint=corpus.fingerprint,
        cases_fingerprint=cases_fingerprint,
        model_specs_fingerprint=model_specs_fingerprint(),
        pool_configuration_fingerprint=pool_configuration_fingerprint(),
        cases=judgment_cases,
    )
    _atomic_json(output_path, draft.model_dump(mode="json"))
    return {
        "status": "draft",
        "output": str(output_path),
        "case_count": len(judgment_cases),
        "candidate_judgment_count": sum(
            len(case.candidates) for case in judgment_cases
        ),
        "corpus_fingerprint": corpus.fingerprint,
        "cases_fingerprint": cases_fingerprint,
    }


def _judgment_maps(
    judgments: EncoderJudgments,
) -> tuple[
    dict[str, dict[str, int]],
    dict[str, dict[str, bool]],
    dict[str, dict[str, bool]],
]:
    grades: dict[str, dict[str, int]] = {}
    seniority: dict[str, dict[str, bool]] = {}
    usable: dict[str, dict[str, bool]] = {}
    for case in judgments.cases:
        grades[case.query_id] = {
            item.question_id: int(item.relevance)
            for item in case.candidates
            if item.relevance is not None
        }
        seniority[case.query_id] = {
            item.question_id: bool(item.seniority_appropriate)
            for item in case.candidates
            if item.seniority_appropriate is not None
        }
        usable[case.query_id] = {
            item.question_id: bool(item.answer_usable)
            for item in case.candidates
            if item.answer_usable is not None
        }
    return grades, seniority, usable


def _query_metrics(
    rankings: dict[str, list[str]], judgments: EncoderJudgments
) -> dict[str, dict[str, float]]:
    grades, seniority, usable = _judgment_maps(judgments)
    metrics: dict[str, dict[str, float]] = {}
    for query_id, ranking in rankings.items():
        top = ranking[:METRIC_DEPTH]
        metrics[query_id] = {
            "ndcg_at_10": ndcg_at_k(ranking, grades[query_id], METRIC_DEPTH),
            "mrr_at_10": mrr_at_k(ranking, grades[query_id], METRIC_DEPTH),
            "precision_at_10": precision_at_k(ranking, grades[query_id], METRIC_DEPTH),
            "recall_at_40_pool_relative": recall_at_k(
                ranking, grades[query_id], POOL_DEPTH
            ),
            "seniority_appropriate_at_10": (
                sum(seniority[query_id].get(identifier, False) for identifier in top)
                / METRIC_DEPTH
            ),
            "usable_answer_at_10": (
                sum(usable[query_id].get(identifier, False) for identifier in top)
                / METRIC_DEPTH
            ),
            "focus_coverage_at_10": float(
                any(grades[query_id].get(identifier, 0) >= 2 for identifier in top)
            ),
            "zero_result": float(not ranking),
        }
    return metrics


def _aggregate_metrics(
    per_query: dict[str, dict[str, float]], query_ids: list[str]
) -> dict[str, float]:
    keys = next(iter(per_query.values())).keys() if per_query else []
    return {
        key: statistics.fmean(per_query[query_id][key] for query_id in query_ids)
        for key in keys
    }


def _system_report(
    rankings: dict[str, list[str]],
    judgments: EncoderJudgments,
    cases_by_id: dict[str, EvaluationCase],
    *,
    split: Literal["dev", "test"],
) -> dict[str, Any]:
    per_query = _query_metrics(rankings, judgments)
    query_ids = [
        query_id
        for query_id in sorted(per_query)
        if cases_by_id[query_id].split == split
    ]
    subgroup_ids: dict[str, list[str]] = defaultdict(list)
    judgment_by_id = {case.query_id: case for case in judgments.cases}
    for query_id in query_ids:
        case = judgment_by_id[query_id]
        subgroup_ids[f"domain:{case.domain}"].append(query_id)
        subgroup_ids[f"seniority:{case.seniority}"].append(query_id)
        subgroup_ids[f"focus_source:{case.focus_source}"].append(query_id)
        words = len(case.query.split())
        bucket = "short" if words < 25 else "medium" if words < 50 else "long"
        subgroup_ids[f"query_length:{bucket}"].append(query_id)
    return {
        "aggregate": _aggregate_metrics(per_query, query_ids),
        "per_query": {query_id: per_query[query_id] for query_id in query_ids},
        "subgroups": {
            subgroup: {
                "query_count": len(ids),
                "metrics": _aggregate_metrics(per_query, ids),
            }
            for subgroup, ids in sorted(subgroup_ids.items())
        },
        "unique_questions_at_10": len(
            {
                identifier
                for query_id in query_ids
                for identifier in rankings[query_id][:METRIC_DEPTH]
            }
        ),
    }


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values), percentile))


def _critical_regression(
    winner: dict[str, Any], loser: dict[str, Any], critical: set[str]
) -> float:
    regressions: list[float] = []
    for subgroup in critical:
        winner_group = winner["subgroups"].get(subgroup)
        loser_group = loser["subgroups"].get(subgroup)
        if not winner_group or not loser_group or winner_group["query_count"] < 5:
            continue
        regressions.append(
            loser_group["metrics"]["ndcg_at_10"] - winner_group["metrics"]["ndcg_at_10"]
        )
    return max(regressions, default=0.0)


def _efficiency_winner(resources: dict[str, dict[str, float]]) -> str | None:
    snow = resources["snowflake-native"]
    qwen = resources["qwen-native"]
    for field in ("end_to_end_p95_ms", "peak_rss_mb", "index_size_bytes"):
        left, right = snow[field], qwen[field]
        denominator = max(left, right)
        if denominator and abs(left - right) / denominator >= 0.10:
            return "snowflake-native" if left < right else "qwen-native"
    return None


def _alternating_test_rankings(
    cases: EncoderCases,
    intents: list[QueryIntent],
    snow_repository: QuestionRepository,
    qwen_repository: QuestionRepository,
    snow_vectors: np.ndarray,
    qwen_vectors: np.ndarray,
    *,
    snow_alpha: float,
    qwen_alpha: float,
) -> tuple[dict[str, list[str]], dict[str, list[str]], list[float], list[float]]:
    snow: dict[str, list[str]] = {}
    qwen: dict[str, list[str]] = {}
    snow_timings: list[float] = []
    qwen_timings: list[float] = []
    test_rows = [
        (case, intent, snow_vector, qwen_vector)
        for case, intent, snow_vector, qwen_vector in zip(
            cases.cases, intents, snow_vectors, qwen_vectors, strict=True
        )
        if case.split == "test"
    ]

    # Warm both code paths before recording timings. The measured order then flips
    # per query so a model is not consistently favored by transient host load.
    for case, intent, snow_vector, qwen_vector in test_rows[:2]:
        for repository, vector, alpha in (
            (snow_repository, snow_vector, snow_alpha),
            (qwen_repository, qwen_vector, qwen_alpha),
        ):
            repository.hybrid_search(
                query=intent.query,
                vector=vector.tolist(),
                seniority=(
                    intent.target_seniority.value
                    if intent.target_seniority is not None
                    else None
                ),
                limit=POOL_DEPTH,
                alpha=alpha,
            )

    for position, (case, intent, snow_vector, qwen_vector) in enumerate(test_rows):
        systems = [
            (snow_repository, snow_vector, snow_alpha, snow, snow_timings),
            (qwen_repository, qwen_vector, qwen_alpha, qwen, qwen_timings),
        ]
        if position % 2:
            systems.reverse()
        for repository, vector, alpha, output, timings in systems:
            started = time.perf_counter()
            hits = repository.hybrid_search(
                query=intent.query,
                vector=vector.tolist(),
                seniority=(
                    intent.target_seniority.value
                    if intent.target_seniority is not None
                    else None
                ),
                limit=POOL_DEPTH,
                alpha=alpha,
            )
            timings.append((time.perf_counter() - started) * 1000.0)
            output[case.query_id] = [hit.id for hit in hits]
    return snow, qwen, snow_timings, qwen_timings


def _package_versions() -> dict[str, str]:
    import importlib.metadata
    import platform

    packages = ("torch", "transformers", "sentence-transformers", "weaviate-client")
    versions: dict[str, str] = {
        "os": platform.platform(),
        "python": platform.python_version(),
    }
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def _cached_model_size_bytes(model_id: str, revision: str) -> float:
    try:
        from huggingface_hub import scan_cache_dir

        cache = scan_cache_dir()
    except Exception:
        return 0.0
    for repository in cache.repos:
        if repository.repo_type != "model" or repository.repo_id != model_id:
            continue
        for cached_revision in repository.revisions:
            if cached_revision.commit_hash.startswith(revision):
                return float(cached_revision.size_on_disk)
    return 0.0


def _collection_disk_size_bytes(
    settings: RetrievalSettings, collection_name: str
) -> float:
    collection_path = settings.data_path / collection_name.lower()
    if not collection_path.is_dir():
        raise EvaluationError(
            f"Cannot measure Weaviate collection on disk: {collection_name}"
        )
    return float(
        sum(
            path.stat().st_size for path in collection_path.rglob("*") if path.is_file()
        )
    )


def _write_markdown_report(path: Path, report: dict[str, Any]) -> None:
    winner = report["winner"] or "inconclusive"
    snow = report["production_test"]["snowflake-native"]["aggregate"]
    qwen = report["production_test"]["qwen-native"]["aggregate"]
    lines = [
        "# Encoder Benchmark",
        "",
        f"Outcome: **{winner}**",
        "",
        "| Model | tuned alpha | nDCG@10 | MRR@10 | p95 latency (ms) | peak RSS (MiB) |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| Snowflake native | {report['selected_alphas']['snowflake-native']:.2f} "
            f"| {snow['ndcg_at_10']:.4f} | {snow['mrr_at_10']:.4f} "
            f"| {report['resources']['snowflake-native']['end_to_end_p95_ms']:.2f} "
            f"| {report['resources']['snowflake-native']['peak_rss_mb']:.1f} |"
        ),
        (
            f"| Qwen native | {report['selected_alphas']['qwen-native']:.2f} "
            f"| {qwen['ndcg_at_10']:.4f} | {qwen['mrr_at_10']:.4f} "
            f"| {report['resources']['qwen-native']['end_to_end_p95_ms']:.2f} "
            f"| {report['resources']['qwen-native']['peak_rss_mb']:.1f} |"
        ),
        "",
        f"Decision reason: {report['decision_reason']}",
        "",
        "Recall@40 is pool-relative. The 768-dimensional diagnostic is reported "
        "separately and is not used to substitute Qwen-native resource figures.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    os.replace(temporary, path)


def run_encoder_benchmark(
    client: Any,
    settings: RetrievalSettings,
    *,
    judgments_path: Path,
    output_path: Path,
    cases_path: Path | None = None,
    provider_factory: Any = LocalEmbeddingProvider,
) -> dict[str, Any]:
    judgments, judgments_fingerprint = load_judgments(judgments_path)
    judgments.require_adjudicated()
    if cases_path is None:
        cases_path = judgments_path.with_name("encoder_cases.json")
    cases, cases_fingerprint = load_cases(cases_path, settings.repository_root)
    corpus = QuestionBankLoader(settings.corpus_path, settings.repository_root).load()
    if judgments.corpus_fingerprint != corpus.fingerprint:
        raise EvaluationError("Judgment/corpus fingerprint mismatch")
    if judgments.cases_fingerprint != cases_fingerprint:
        raise EvaluationError("Judgment/case fingerprint mismatch")
    if judgments.model_specs_fingerprint != model_specs_fingerprint():
        raise EvaluationError("Judgments use different pinned model specifications")
    if judgments.pool_configuration_fingerprint != pool_configuration_fingerprint():
        raise EvaluationError("Judgment pool configuration changed after review")
    if {case.query_id for case in judgments.cases} != {
        case.query_id for case in cases.cases
    }:
        raise EvaluationError("Judgment and case query IDs differ")

    collections = QuestionCollectionManager(client, settings)
    qwen_768_spec = get_model_spec("qwen-768")
    names = {
        spec.key: generation_name(corpus, spec, settings)
        for spec in (SNOWFLAKE_NATIVE, QWEN_NATIVE, qwen_768_spec)
    }
    for spec in (SNOWFLAKE_NATIVE, QWEN_NATIVE, qwen_768_spec):
        collections.verify_generation(
            names[spec.key], expected_spec=spec, expected_corpus=corpus
        )

    intents, _profiles = _load_case_intents(cases, settings.repository_root)
    query_texts = [intent.query for intent in intents]
    document_texts = [record.question for record in corpus.records]
    snow = provider_factory(SNOWFLAKE_NATIVE, settings)
    qwen = provider_factory(QWEN_NATIVE, settings)
    snow_load_started = time.perf_counter()
    snow.load()
    snow_load_ms = (time.perf_counter() - snow_load_started) * 1000.0
    snow_warmup_started = time.perf_counter()
    snow.warmup()
    snow_warmup_ms = (time.perf_counter() - snow_warmup_started) * 1000.0
    snow_corpus_started = time.perf_counter()
    snow_documents = snow.encode_documents(document_texts)
    snow_corpus_seconds = time.perf_counter() - snow_corpus_started
    snow_queries = snow.encode_queries(query_texts)
    snow_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    qwen_load_started = time.perf_counter()
    qwen.load()
    qwen_load_ms = (time.perf_counter() - qwen_load_started) * 1000.0
    qwen_warmup_started = time.perf_counter()
    qwen.warmup()
    qwen_warmup_ms = (time.perf_counter() - qwen_warmup_started) * 1000.0
    qwen_corpus_started = time.perf_counter()
    qwen_documents = qwen.encode_documents(document_texts)
    qwen_corpus_seconds = time.perf_counter() - qwen_corpus_started
    qwen_queries = qwen.encode_queries(query_texts)
    qwen_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    qwen_768_documents = _normalize_truncation(qwen_documents, 768)
    qwen_768_queries = _normalize_truncation(qwen_queries, 768)

    cases_by_id = {case.query_id: case for case in cases.cases}
    query_profiles = {case.query_id: case.profile_id for case in cases.cases}
    dense_rankings = {
        "snowflake-native": _rankings_by_query(
            exact_rankings(snow_documents, snow_queries, corpus, intents), cases
        ),
        "qwen-native": _rankings_by_query(
            exact_rankings(qwen_documents, qwen_queries, corpus, intents), cases
        ),
        "qwen-768": _rankings_by_query(
            exact_rankings(qwen_768_documents, qwen_768_queries, corpus, intents), cases
        ),
    }
    dense_test = {
        key: _system_report(value, judgments, cases_by_id, split="test")
        for key, value in dense_rankings.items()
    }

    snow_repository = QuestionRepository(client, names[SNOWFLAKE_NATIVE.key])
    qwen_repository = QuestionRepository(client, names[QWEN_NATIVE.key])
    dev_scores: dict[str, dict[str, float]] = {
        "snowflake-native": {},
        "qwen-native": {},
    }
    for alpha in ALPHA_GRID:
        snow_dev = _hybrid_rankings(
            snow_repository,
            cases,
            intents,
            snow_queries,
            alpha=alpha,
            split="dev",
        )
        qwen_dev = _hybrid_rankings(
            qwen_repository,
            cases,
            intents,
            qwen_queries,
            alpha=alpha,
            split="dev",
        )
        dev_scores["snowflake-native"][f"{alpha:.2f}"] = _system_report(
            snow_dev, judgments, cases_by_id, split="dev"
        )["aggregate"]["ndcg_at_10"]
        dev_scores["qwen-native"][f"{alpha:.2f}"] = _system_report(
            qwen_dev, judgments, cases_by_id, split="dev"
        )["aggregate"]["ndcg_at_10"]

    def selected_alpha(values: dict[str, float]) -> float:
        return float(
            min(
                values,
                key=lambda value: (-values[value], abs(float(value) - 0.65), value),
            )
        )

    selected_alphas = {
        model: selected_alpha(values) for model, values in dev_scores.items()
    }
    snow_test, qwen_test, snow_query_times, qwen_query_times = (
        _alternating_test_rankings(
            cases,
            intents,
            snow_repository,
            qwen_repository,
            snow_queries,
            qwen_queries,
            snow_alpha=selected_alphas["snowflake-native"],
            qwen_alpha=selected_alphas["qwen-native"],
        )
    )
    primary_rankings = {
        "snowflake-native": snow_test,
        "qwen-native": qwen_test,
    }
    production_test = {
        key: _system_report(value, judgments, cases_by_id, split="test")
        for key, value in primary_rankings.items()
    }
    bm25_rankings = _hybrid_rankings(
        snow_repository,
        cases,
        intents,
        snow_queries,
        alpha=0.0,
        split="test",
    )
    bm25_test = _system_report(bm25_rankings, judgments, cases_by_id, split="test")
    fixed_snow, fixed_qwen, _fixed_snow_times, _fixed_qwen_times = (
        _alternating_test_rankings(
            cases,
            intents,
            snow_repository,
            qwen_repository,
            snow_queries,
            qwen_queries,
            snow_alpha=settings.hybrid_alpha,
            qwen_alpha=settings.hybrid_alpha,
        )
    )
    fixed_alpha_test = {
        "snowflake-native": _system_report(
            fixed_snow, judgments, cases_by_id, split="test"
        ),
        "qwen-native": _system_report(fixed_qwen, judgments, cases_by_id, split="test"),
    }

    test_query_texts = [
        intent.query
        for case, intent in zip(cases.cases, intents, strict=True)
        if case.split == "test"
    ]
    snow_embedding_times: list[float] = []
    qwen_embedding_times: list[float] = []
    for query in test_query_texts[:2]:
        snow.encode_queries([query])
        qwen.encode_queries([query])
    for position, query in enumerate(test_query_texts[:30]):
        providers = [
            (snow, snow_embedding_times),
            (qwen, qwen_embedding_times),
        ]
        if position % 2:
            providers.reverse()
        for provider, output in providers:
            started = time.perf_counter()
            provider.encode_queries([query])
            output.append((time.perf_counter() - started) * 1000.0)

    resources = {
        "snowflake-native": {
            "cold_load_ms": snow_load_ms,
            "cold_warmup_ms": snow_warmup_ms,
            "peak_rss_mb": snow_rss,
            "corpus_embedding_seconds": snow_corpus_seconds,
            "questions_per_second": len(corpus.records) / snow_corpus_seconds,
            "query_embedding_median_ms": statistics.median(snow_embedding_times),
            "query_embedding_p95_ms": _percentile(snow_embedding_times, 95),
            "end_to_end_median_ms": statistics.median(snow_query_times),
            "end_to_end_p95_ms": _percentile(snow_query_times, 95),
            "index_size_bytes": _collection_disk_size_bytes(
                settings, names[SNOWFLAKE_NATIVE.key]
            ),
            "vector_payload_bytes": float(
                len(corpus.records) * SNOWFLAKE_NATIVE.output_dimension * 4
            ),
            "cached_model_size_bytes": _cached_model_size_bytes(
                SNOWFLAKE_NATIVE.model_id, SNOWFLAKE_NATIVE.revision
            ),
            "batch_size": float(snow.batch_size),
        },
        "qwen-native": {
            "cold_load_ms": qwen_load_ms,
            "cold_warmup_ms": qwen_warmup_ms,
            "peak_rss_mb": qwen_rss,
            "corpus_embedding_seconds": qwen_corpus_seconds,
            "questions_per_second": len(corpus.records) / qwen_corpus_seconds,
            "query_embedding_median_ms": statistics.median(qwen_embedding_times),
            "query_embedding_p95_ms": _percentile(qwen_embedding_times, 95),
            "end_to_end_median_ms": statistics.median(qwen_query_times),
            "end_to_end_p95_ms": _percentile(qwen_query_times, 95),
            "index_size_bytes": _collection_disk_size_bytes(
                settings, names[QWEN_NATIVE.key]
            ),
            "vector_payload_bytes": float(
                len(corpus.records) * QWEN_NATIVE.output_dimension * 4
            ),
            "cached_model_size_bytes": _cached_model_size_bytes(
                QWEN_NATIVE.model_id, QWEN_NATIVE.revision
            ),
            "batch_size": float(qwen.batch_size),
        },
    }
    snow.close()
    qwen.close()

    snow_ndcg = production_test["snowflake-native"]["per_query"]
    qwen_ndcg = production_test["qwen-native"]["per_query"]
    bm25_ndcg = bm25_test["per_query"]
    snow_values = {key: value["ndcg_at_10"] for key, value in snow_ndcg.items()}
    qwen_values = {key: value["ndcg_at_10"] for key, value in qwen_ndcg.items()}
    bm25_values = {key: value["ndcg_at_10"] for key, value in bm25_ndcg.items()}
    snow_qwen_ci = paired_cluster_bootstrap(snow_values, qwen_values, query_profiles)
    snow_bm25_ci = paired_cluster_bootstrap(snow_values, bm25_values, query_profiles)
    qwen_bm25_ci = paired_cluster_bootstrap(qwen_values, bm25_values, query_profiles)
    snow_score = production_test["snowflake-native"]["aggregate"]["ndcg_at_10"]
    qwen_score = production_test["qwen-native"]["aggregate"]["ndcg_at_10"]
    bm25_score = bm25_test["aggregate"]["ndcg_at_10"]
    passes_bm25 = {
        "snowflake-native": snow_score - bm25_score >= 0.01 and snow_bm25_ci[0] > 0,
        "qwen-native": qwen_score - bm25_score >= 0.01 and qwen_bm25_ci[0] > 0,
    }
    critical = {
        subgroup
        for case in cases.cases
        if case.split == "test"
        for subgroup in case.critical_subgroups
    }
    winner: str | None = None
    reason = ""
    if not any(passes_bm25.values()):
        reason = "Neither encoder cleared the predeclared BM25 quality gate."
    else:
        delta = snow_score - qwen_score
        quality_candidate: str | None = None
        if delta >= 0.01 and snow_qwen_ci[0] > 0:
            quality_candidate = "snowflake-native"
        elif delta <= -0.01 and snow_qwen_ci[1] < 0:
            quality_candidate = "qwen-native"
        if quality_candidate is not None:
            other = (
                "qwen-native"
                if quality_candidate == "snowflake-native"
                else "snowflake-native"
            )
            regression = _critical_regression(
                production_test[quality_candidate], production_test[other], critical
            )
            if regression <= 0.03 and passes_bm25[quality_candidate]:
                winner = quality_candidate
                reason = (
                    "Quality delta and confidence interval cleared the winner gate."
                )
            else:
                reason = "The apparent quality winner failed a BM25 or critical-subgroup gate."
        else:
            winner = _efficiency_winner(resources)
            if winner is not None and passes_bm25[winner]:
                reason = "Quality was tied; a predeclared efficiency threshold selected the winner."
            else:
                winner = None
                reason = "Quality and efficiency differences were inconclusive."

    report: dict[str, Any] = {
        "schema_version": "encoder-benchmark-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "winner": winner,
        "decision_reason": reason,
        "corpus_fingerprint": corpus.fingerprint,
        "cases_path": str(cases_path),
        "cases_fingerprint": cases_fingerprint,
        "judgments_path": str(judgments_path),
        "judgments_fingerprint": judgments_fingerprint,
        "model_specs_fingerprint": model_specs_fingerprint(),
        "pool_configuration_fingerprint": pool_configuration_fingerprint(),
        "versions": {
            **_package_versions(),
            "weaviate_database": settings.weaviate_version,
        },
        "model_specs": {
            spec.key: {
                "model_id": spec.model_id,
                "revision": spec.revision,
                "dimension": spec.output_dimension,
                "fingerprint": spec.fingerprint,
            }
            for spec in (SNOWFLAKE_NATIVE, QWEN_NATIVE, qwen_768_spec)
        },
        "development_alpha_scores": dev_scores,
        "selected_alphas": selected_alphas,
        "production_test": production_test,
        "fixed_alpha_test": fixed_alpha_test,
        "dense_test": dense_test,
        "bm25_test": bm25_test,
        "confidence_intervals": {
            "snowflake_minus_qwen_ndcg_at_10": list(snow_qwen_ci),
            "snowflake_minus_bm25_ndcg_at_10": list(snow_bm25_ci),
            "qwen_minus_bm25_ndcg_at_10": list(qwen_bm25_ci),
        },
        "passes_bm25_gate": passes_bm25,
        "resources": resources,
        "resource_notes": {
            "index_size_bytes": "recursive size of the concrete Weaviate collection directory",
            "vector_payload_bytes": "uncompressed float32 vectors without Weaviate overhead",
            "cached_model_size_bytes": "exact pinned Hugging Face snapshot; zero means unavailable",
            "peak_rss_mb": "process high-water mark on the target host",
            "recall": "Recall@40 is relative to the frozen judgment pool",
        },
    }
    report["report_fingerprint"] = QuestionCollectionManager.benchmark_fingerprint(
        report
    )
    _atomic_json(output_path, report)
    _write_markdown_report(output_path.with_suffix(".md"), report)
    return report


__all__ = [
    "ALPHA_GRID",
    "EncoderCases",
    "EncoderJudgments",
    "EvaluationCase",
    "JudgmentCandidate",
    "JudgmentCase",
    "exact_rankings",
    "load_cases",
    "load_judgments",
    "mrr_at_k",
    "ndcg_at_k",
    "paired_cluster_bootstrap",
    "precision_at_k",
    "prepare_encoder_judgments",
    "recall_at_k",
    "run_encoder_benchmark",
]
