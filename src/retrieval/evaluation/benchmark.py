from __future__ import annotations

import json
import resource
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from retrieval.core.config import RetrievalSettings
from retrieval.core.exceptions import EvaluationError
from retrieval.core.model_specs import (
    QWEN_NATIVE,
    SNOWFLAKE_NATIVE,
    get_model_spec,
    model_specs_fingerprint,
)
from retrieval.database.collections import QuestionCollectionManager, generation_name
from retrieval.database.repository import QuestionRepository
from retrieval.embedding.embeddings import LocalEmbeddingProvider
from retrieval.evaluation.metrics import paired_cluster_bootstrap
from retrieval.evaluation.preparation import (
    _atomic_json,
    _hybrid_rankings,
    _load_case_intents,
    _normalize_truncation,
    _rankings_by_query,
    exact_rankings,
    load_cases,
    pool_configuration_fingerprint,
    sha256_json,
)
from retrieval.evaluation.report import _system_report, _write_markdown_report
from retrieval.evaluation.schemas import (
    ALPHA_GRID,
    POOL_DEPTH,
    EncoderCases,
    EncoderJudgments,
)
from retrieval.indexing.loader import QuestionBankLoader
from retrieval.search.queries import QueryIntent


def load_judgments(path: Path) -> tuple[EncoderJudgments, str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        judgments = EncoderJudgments.model_validate(payload)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise EvaluationError(f"Invalid encoder judgments: {path}") from exc
    return judgments, sha256_json(payload)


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
    "load_judgments",
    "run_encoder_benchmark",
]
