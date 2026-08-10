from __future__ import annotations  # noqa: EXE002

import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np

from core import CandidateProfile
from retrieval.core.config import RetrievalSettings
from retrieval.core.exceptions import EvaluationError
from retrieval.core.model_specs import (
    QWEN_NATIVE,
    SNOWFLAKE_NATIVE,
    get_model_spec,
    model_specs_fingerprint,
)
from retrieval.database.collections import (
    QuestionCollectionManager,
    generation_digest,
    generation_name,
)
from retrieval.database.repository import QuestionRepository
from retrieval.embedding.embeddings import LocalEmbeddingProvider
from retrieval.evaluation.schemas import (
    ALPHA_GRID,
    EVALUATION_SEED,
    POOL_DEPTH,
    EncoderCases,
    EncoderJudgments,
    JudgmentCandidate,
    JudgmentCase,
)
from retrieval.indexing.loader import LoadedCorpus, QuestionBankLoader, canonical_json
from retrieval.search.queries import ProfileQueryBuilder, QueryIntent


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
                domain=case.skill,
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


__all__ = [
    "exact_rankings",
    "load_cases",
    "pool_configuration_fingerprint",
    "prepare_encoder_judgments",
    "sha256_json",
]
