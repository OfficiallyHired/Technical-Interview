from __future__ import annotations

import importlib.metadata
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from question_bank.configuration import DeduplicationConfig
from question_bank.features import build_pair_evidence
from question_bank.ingestion import PreparedDataset
from question_bank.io import (
    file_sha256,
    read_json,
    read_jsonl,
    sha256_json,
    utc_now,
    write_immutable_json,
    write_immutable_jsonl,
)
from question_bank.models import CandidatePair, PairEvidence, RunManifest
from question_bank.normalization import PREPROCESSING_VERSION


def preprocessing_fingerprint() -> str:
    return sha256_json(
        {
            "version": PREPROCESSING_VERSION,
            "display": "nfc-conservative-v1",
            "matching": "html-nfkc-casefold-punctuation-v1",
        }
    )


def _package_versions() -> dict[str, str]:
    result: dict[str, str] = {}
    for package in ("numpy", "pydantic", "rapidfuzz", "scikit-learn", "sentence-transformers"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return result


def _peak_rss_mb() -> float:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("page_fault_count", wintypes.DWORD),
                ("peak_working_set_size", ctypes.c_size_t),
                ("working_set_size", ctypes.c_size_t),
                ("quota_peak_paged_pool_usage", ctypes.c_size_t),
                ("quota_paged_pool_usage", ctypes.c_size_t),
                ("quota_peak_non_paged_pool_usage", ctypes.c_size_t),
                ("quota_non_paged_pool_usage", ctypes.c_size_t),
                ("pagefile_usage", ctypes.c_size_t),
                ("peak_pagefile_usage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        process = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(
            process, ctypes.byref(counters), counters.cb
        ):
            return counters.peak_working_set_size / (1024 * 1024)
        return 0.0
    import resource

    usage = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return usage / (1024 * 1024) if sys.platform == "darwin" else usage / 1024


def run_directory(
    config: DeduplicationConfig,
    dataset_fingerprint: str,
    approach: str,
    method_configuration: dict[str, Any],
) -> tuple[Path, str, str]:
    configuration_fingerprint = sha256_json(method_configuration)
    run_id = sha256_json(
        {
            "dataset": dataset_fingerprint,
            "approach": approach,
            "configuration": configuration_fingerprint,
            "preprocessing": preprocessing_fingerprint(),
        }
    )
    directory = (
        config.artifacts_path
        / "runs"
        / dataset_fingerprint
        / approach
        / configuration_fingerprint
    )
    return directory, configuration_fingerprint, run_id


def execute_candidate_experiment(
    config: DeduplicationConfig,
    dataset: PreparedDataset,
    *,
    approach: str,
    method_configuration: dict[str, Any],
    pairs: Sequence[CandidatePair],
    model_fingerprints: dict[str, str] | None = None,
    feature_overrides: dict[str, dict[str, float | None]] | None = None,
    started_at: float | None = None,
) -> tuple[Path, tuple[PairEvidence, ...], RunManifest]:
    directory, configuration_fingerprint, run_id = run_directory(
        config, dataset.fingerprint, approach, method_configuration
    )
    evidence_path = directory / "pair_evidence.jsonl"
    manifest_path = directory / "manifest.json"
    if evidence_path.exists() and manifest_path.exists():
        evidence = tuple(PairEvidence.model_validate(row) for row in read_jsonl(evidence_path))
        return directory, evidence, RunManifest.model_validate(read_json(manifest_path))

    by_key = {record.record_key: record for record in dataset.records}
    evidence_values: list[PairEvidence] = []
    for pair in sorted(pairs, key=lambda item: item.pair_id):
        item = build_pair_evidence(
            pair,
            by_key,
            run_id=run_id,
            preprocessing_fingerprint=preprocessing_fingerprint(),
            model_fingerprints=model_fingerprints,
            answer_prefix_chars=config.answer_feature_prefix_chars,
        )
        if feature_overrides and pair.pair_id in feature_overrides:
            item.features.update(feature_overrides[pair.pair_id])
        evidence_values.append(item)
    write_immutable_jsonl(
        evidence_path, (item.model_dump(mode="json") for item in evidence_values)
    )
    runtime = max(0.0, time.perf_counter() - (started_at or time.perf_counter()))
    manifest = RunManifest(
        run_id=run_id,
        approach=approach,
        dataset_fingerprint=dataset.fingerprint,
        configuration_fingerprint=configuration_fingerprint,
        preprocessing_fingerprint=preprocessing_fingerprint(),
        model_fingerprints=model_fingerprints or {},
        seed=config.seed,
        record_count=len(dataset.records),
        candidate_pair_count=len(evidence_values),
        duplicate_pair_count=sum(item.exact_match for item in evidence_values),
        runtime_seconds=runtime,
        peak_rss_mb=_peak_rss_mb(),
        package_versions=_package_versions(),
        artifact_hashes={"pair_evidence.jsonl": file_sha256(evidence_path)},
        created_at=utc_now(),
    )
    write_immutable_json(manifest_path, manifest.model_dump(mode="json"))
    return directory, tuple(evidence_values), manifest


__all__ = ["execute_candidate_experiment", "preprocessing_fingerprint", "run_directory"]
