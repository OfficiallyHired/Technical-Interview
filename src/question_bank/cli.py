from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from question_bank.candidates import (
    CandidateAccumulator,
    CandidateGenerator,
    CandidatePair,
    as_candidate_pair,
)
from question_bank.configuration import DeduplicationConfig, load_config
from question_bank.evaluation.benchmark import (
    BENCHMARK_SELECTION_POLICY,
    build_benchmark_pool,
    component_split,
    double_review_pair_ids,
)
from question_bank.evaluation.calibration import (
    CALIBRATION_SELECTION_POLICY,
    calibration_summary,
    development_calibration_rows,
    select_hard_audit_pair_ids,
)
from question_bank.evaluation.reporting import (
    evaluate_calibration_evidence,
    evaluate_evidence,
    load_calibration_gold,
    load_gold,
    write_calibration_report,
    write_evaluation_report,
)
from question_bank.experiments import (
    execute_candidate_experiment,
    preprocessing_fingerprint,
)
from question_bank.features import build_pair_evidence
from question_bank.grouping import build_duplicate_groups
from question_bank.ingestion import PreparedDataset, prepare_dataset
from question_bank.io import (
    file_sha256,
    read_json,
    read_jsonl,
    sha256_json,
    write_immutable_json,
    write_immutable_jsonl,
)
from question_bank.methods.cross_encoder import (
    CrossEncoderScorer,
    reciprocal_rank_fusion_shortlist,
)
from question_bank.methods.embeddings import EmbeddingCandidateGenerator
from question_bank.methods.exact import ExactCandidateGenerator
from question_bank.methods.fuzzy import FuzzyCandidateGenerator
from question_bank.methods.tfidf import TfidfCandidateGenerator
from question_bank.models import CandidateSource, PairEvidence
from question_bank.publication import finalize_and_publish
from question_bank.review import (
    collect_resolved_decisions,
    create_adjudication_queue,
    create_combined_adjudication_queue,
    create_review_batches,
    create_uncertain_followup_batches,
    initialize_adjudication_draft,
    initialize_reviewer_draft,
    missing_assigned_reviews,
    submit_adjudication,
    submit_reviewer_annotations,
)
from question_bank.review_ui import serve_adjudication_ui, serve_review_ui


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def _config(args: argparse.Namespace) -> DeduplicationConfig:
    return load_config(Path(args.config) if args.config else None)


def _dataset(config: DeduplicationConfig) -> PreparedDataset:
    return prepare_dataset(config, write=True)


def _load_evidence(paths: list[str]) -> list[PairEvidence]:
    values: dict[str, PairEvidence] = {}
    accumulator = CandidateAccumulator()
    feature_values: dict[str, dict[str, float | None]] = {}
    guards: dict[str, set[str]] = {}
    models: dict[str, dict[str, str]] = {}
    template: dict[str, PairEvidence] = {}
    for raw_path in paths:
        for row in read_jsonl(Path(raw_path)):
            item = PairEvidence.model_validate(row)
            accumulator.extend([as_candidate_pair(item)])
            feature_values.setdefault(item.pair_id, {}).update(item.features)
            guards.setdefault(item.pair_id, set()).update(item.guards)
            models.setdefault(item.pair_id, {}).update(item.model_fingerprints)
            template[item.pair_id] = item
    for pair in accumulator.pairs():
        original = template[pair.pair_id]
        values[pair.pair_id] = PairEvidence(
            **pair.model_dump(mode="python", exclude={"schema_version"}),
            run_id=original.run_id,
            features=feature_values[pair.pair_id],
            guards=sorted(guards[pair.pair_id]),
            preprocessing_fingerprint=original.preprocessing_fingerprint,
            model_fingerprints=models[pair.pair_id],
        )
    return [values[key] for key in sorted(values)]


def command_prepare(args: argparse.Namespace) -> None:
    dataset = _dataset(_config(args))
    _print(
        {
            "dataset_fingerprint": dataset.fingerprint,
            "dataset_directory": str(dataset.directory),
            **dataset.validation_report,
        }
    )


def command_run(args: argparse.Namespace) -> None:
    config = _config(args)
    dataset = _dataset(config)
    started = time.perf_counter()
    model_fingerprints: dict[str, str] = {}
    generator: CandidateGenerator
    method_configuration: dict[str, Any]
    if args.method == "exact":
        generator = ExactCandidateGenerator()
        method_configuration = {
            "method": "exact",
            "normalization": preprocessing_fingerprint(),
            "automatic_exact_key": "nfkc-casefold-whitespace-terminal-v1",
        }
    elif args.method == "fuzzy":
        generator = FuzzyCandidateGenerator(
            top_k=config.fuzzy_top_k, score_cutoff=config.fuzzy_score_cutoff
        )
        method_configuration = {
            "method": "fuzzy",
            "top_k": config.fuzzy_top_k,
            "score_cutoff": config.fuzzy_score_cutoff,
        }
    elif args.method.startswith("tfidf-"):
        mode = args.method.removeprefix("tfidf-")
        generator = TfidfCandidateGenerator(mode, top_k=config.tfidf_top_k, min_df=2)  # type: ignore[arg-type]
        method_configuration = {
            "method": "tfidf",
            "mode": mode,
            "top_k": config.tfidf_top_k,
            "min_df": 2,
            "sublinear_tf": True,
        }
    else:
        model_key = args.method.removeprefix("embedding-")
        spec = config.embedding_spec(model_key)
        embedding_generator = EmbeddingCandidateGenerator(
            spec,
            dataset_fingerprint=dataset.fingerprint,
            preprocessing_fingerprint=preprocessing_fingerprint(),
            cache_root=config.artifacts_path / "embedding_cache",
            top_k=config.embedding_top_k,
        )
        generator = embedding_generator
        model_fingerprints[model_key] = embedding_generator.model_fingerprint
        method_configuration = {
            "method": "embedding",
            "model_key": model_key,
            "model_id": spec.model_id,
            "resolved_revision": embedding_generator.revision,
            "top_k": config.embedding_top_k,
            "symmetric": True,
        }
    pairs = list(generator.generate(dataset.records))
    directory, evidence, manifest = execute_candidate_experiment(
        config,
        dataset,
        approach=args.method,
        method_configuration=method_configuration,
        pairs=pairs,
        model_fingerprints=model_fingerprints,
        started_at=started,
    )
    _print(
        {
            "run_directory": str(directory),
            "run_id": manifest.run_id,
            "candidate_pairs": len(evidence),
        }
    )


def command_cross_encoder(args: argparse.Namespace) -> None:
    config = _config(args)
    dataset = _dataset(config)
    source = _load_evidence(args.evidence)
    shortlist = reciprocal_rank_fusion_shortlist(
        source, top_k_per_record=config.cross_encoder_top_k
    )
    required_pairs_sha256: str | None = None
    required_pair_count = 0
    if args.pairs:
        required_pairs_path = Path(args.pairs).resolve()
        required_pairs_sha256 = file_sha256(required_pairs_path)
        accumulator = CandidateAccumulator()
        accumulator.extend(shortlist)
        for row in read_jsonl(required_pairs_path):
            required_pair_count += 1
            accumulator.extend(
                [
                    CandidatePair(
                        pair_id=row["pair_id"],
                        left_record_key=min(row["left_record_key"], row["right_record_key"]),
                        right_record_key=max(row["left_record_key"], row["right_record_key"]),
                        candidate_sources=[
                            CandidateSource(method="benchmark_required", rank=1, score=0.0)
                        ],
                    )
                ]
            )
        shortlist = list(accumulator.pairs())
    scorer = CrossEncoderScorer(
        config.cross_encoder_model,
        config.cross_encoder_revision,
        cache_root=(
            config.artifacts_path
            / "cross_encoder_cache"
            / dataset.fingerprint[:16]
            / preprocessing_fingerprint()[:16]
        ),
        device=config.cross_encoder_device,
        batch_size=config.cross_encoder_batch_size,
        score_chunk_size=config.cross_encoder_score_chunk_size,
    )
    scores = scorer.score(shortlist, dataset.records)
    overrides = {
        pair_id: {scorer.name: score} for pair_id, score in scores.items()
    }
    directory, evidence, manifest = execute_candidate_experiment(
        config,
        dataset,
        approach="cross-encoder-shortlist",
        method_configuration={
            "source_evidence": sorted(args.evidence),
            "top_k_per_record": config.cross_encoder_top_k,
            "model_id": config.cross_encoder_model,
            "revision": scorer.revision,
            "device": scorer.device,
            "batch_size": config.cross_encoder_batch_size,
            "score_chunk_size": config.cross_encoder_score_chunk_size,
            "required_pairs_sha256": required_pairs_sha256,
            "required_pair_count": required_pair_count,
        },
        pairs=shortlist,
        model_fingerprints={"cross_encoder": scorer.model_fingerprint},
        feature_overrides=overrides,
    )
    _print(
        {
            "run_directory": str(directory),
            "run_id": manifest.run_id,
            "pairs": len(evidence),
            "device": scorer.device,
            "top_k_per_record": config.cross_encoder_top_k,
            "required_pair_count": required_pair_count,
        }
    )


def command_benchmark(args: argparse.Namespace) -> None:
    config = _config(args)
    dataset = _dataset(config)
    evidence_paths = sorted({Path(value).resolve() for value in args.evidence})
    evidence = _load_evidence([str(path) for path in evidence_paths])
    pool = build_benchmark_pool(
        evidence,
        dataset.records,
        config.benchmark,
        seed=config.seed,
        max_pairs_per_record=config.benchmark_max_pairs_per_record,
    )
    splits = component_split(pool, development_fraction=0.4, seed=config.seed)
    evidence_artifacts: list[dict[str, str]] = []
    for path in evidence_paths:
        try:
            display_path = path.relative_to(config.repository_root).as_posix()
        except ValueError:
            display_path = path.as_posix()
        evidence_artifacts.append({"path": display_path, "sha256": file_sha256(path)})
    selection_configuration = {
        "policy": BENCHMARK_SELECTION_POLICY,
        "strata": config.benchmark.model_dump(),
        "max_pairs_per_record": config.benchmark_max_pairs_per_record,
        "seed": config.seed,
        "evidence_artifacts": evidence_artifacts,
    }
    selection_fingerprint = sha256_json(selection_configuration)
    pool_fingerprint = sha256_json([asdict(item) for item in pool])
    benchmark_id = sha256_json(
        {
            "dataset": dataset.fingerprint,
            "selection_fingerprint": selection_fingerprint,
            "pool_fingerprint": pool_fingerprint,
        }
    )
    directory = config.artifacts_path / "benchmarks" / benchmark_id
    write_immutable_jsonl(
        directory / "pool.jsonl",
        (
            {
                "schema_version": "dedup-benchmark-pair-v2",
                **asdict(item),
                "split": splits[item.pair_id],
            }
            for item in pool
        ),
    )
    write_immutable_json(
        directory / "manifest.json",
        {
            "schema_version": "dedup-benchmark-v2",
            "benchmark_id": benchmark_id,
            "dataset_fingerprint": dataset.fingerprint,
            "selection_policy": BENCHMARK_SELECTION_POLICY,
            "selection_fingerprint": selection_fingerprint,
            "pool_fingerprint": pool_fingerprint,
            "evidence_artifacts": evidence_artifacts,
            "seed": config.seed,
            "pair_count": len(pool),
            "max_pairs_per_record": config.benchmark_max_pairs_per_record,
            "strata": dict(sorted(Counter(item.stratum for item in pool).items())),
            "selection_reasons": dict(
                sorted(Counter(item.selection_reason for item in pool).items())
            ),
            "development_count": sum(value == "development" for value in splits.values()),
            "test_count": sum(value == "test" for value in splits.values()),
            "frozen": False,
        },
    )
    evidence_by_id = {item.pair_id: item for item in evidence}
    by_key = {record.record_key: record for record in dataset.records}
    review_evidence: list[PairEvidence] = []
    for item in pool:
        existing = evidence_by_id.get(item.pair_id)
        if existing is not None:
            review_evidence.append(existing)
            continue
        pair = CandidatePair(
            pair_id=item.pair_id,
            left_record_key=item.left_record_key,
            right_record_key=item.right_record_key,
            candidate_sources=[],
        )
        review_evidence.append(
            build_pair_evidence(
                pair,
                by_key,
                run_id=benchmark_id,
                preprocessing_fingerprint=preprocessing_fingerprint(),
            )
        )
    double_ids = double_review_pair_ids(
        pool,
        fraction=config.double_review_fraction,
        seed=config.seed,
        force_pair_ids={
            item.pair_id
            for item in pool
            if item.stratum in {"guarded_hard_negative", "boundary_disagreement"}
        },
    )
    both = [item for item in review_evidence if item.pair_id in double_ids]
    single = [item for item in review_evidence if item.pair_id not in double_ids]
    batch_paths = create_review_batches(
        config.artifacts_path,
        single,
        dataset.records,
        source_run=benchmark_id,
        assignment=[config.reviewers[0]],
        seed=config.seed,
        batch_size=config.review_batch_size,
    )
    batch_paths += create_review_batches(
        config.artifacts_path,
        both,
        dataset.records,
        source_run=benchmark_id,
        assignment=config.reviewers[:2],
        seed=config.seed + 1,
        batch_size=config.review_batch_size,
    )
    _print({"benchmark_directory": str(directory), "benchmark_id": benchmark_id, "review_batches": len(batch_paths)})


def command_calibration(args: argparse.Namespace) -> None:
    config = _config(args)
    dataset = _dataset(config)
    benchmark_directory = Path(args.benchmark).resolve()
    benchmark_manifest_path = benchmark_directory / "manifest.json"
    benchmark_pool_path = benchmark_directory / "pool.jsonl"
    benchmark_manifest = read_json(benchmark_manifest_path)
    benchmark_rows = list(read_jsonl(benchmark_pool_path))
    if benchmark_manifest.get("dataset_fingerprint") != dataset.fingerprint:
        raise ValueError("The source benchmark belongs to a different prepared dataset")
    if benchmark_manifest.get("pair_count") != len(benchmark_rows):
        raise ValueError("The source benchmark manifest pair count does not match its pool")
    if len(config.reviewers) < 2 and config.calibration_hard_audit_pairs:
        raise ValueError("A hard-audit calibration requires at least two configured reviewers")

    rows = development_calibration_rows(benchmark_rows)
    audit_pair_ids = select_hard_audit_pair_ids(
        rows,
        count=config.calibration_hard_audit_pairs,
        seed=config.seed,
    )
    source_benchmark_id = str(benchmark_manifest["benchmark_id"])
    source_manifest_sha256 = file_sha256(benchmark_manifest_path)
    source_pool_sha256 = file_sha256(benchmark_pool_path)
    calibration_id = sha256_json(
        {
            "selection_policy": CALIBRATION_SELECTION_POLICY,
            "source_benchmark_id": source_benchmark_id,
            "source_manifest_sha256": source_manifest_sha256,
            "source_pool_sha256": source_pool_sha256,
            "development_pair_ids": [row["pair_id"] for row in rows],
            "hard_audit_pair_ids": sorted(audit_pair_ids),
            "reviewers": config.reviewers[:2],
            "review_batch_size": config.review_batch_size,
            "seed": config.seed,
        }
    )
    directory = config.artifacts_path / "calibrations" / calibration_id
    calibration_rows = [
        {
            **row,
            "schema_version": "dedup-calibration-pair-v1",
            "source_benchmark_id": source_benchmark_id,
        }
        for row in rows
    ]
    calibration_pool_path = directory / "pool.jsonl"
    write_immutable_jsonl(calibration_pool_path, calibration_rows)
    write_immutable_jsonl(
        directory / "hard_audit.jsonl",
        (
            {
                "schema_version": "dedup-calibration-hard-audit-v1",
                "pair_id": row["pair_id"],
                "stratum": row["stratum"],
            }
            for row in rows
            if row["pair_id"] in audit_pair_ids
        ),
    )

    by_key = {record.record_key: record for record in dataset.records}
    review_evidence: list[PairEvidence] = []
    for row in rows:
        candidate = CandidatePair(
            pair_id=row["pair_id"],
            left_record_key=min(row["left_record_key"], row["right_record_key"]),
            right_record_key=max(row["left_record_key"], row["right_record_key"]),
            candidate_sources=[],
        )
        review_evidence.append(
            build_pair_evidence(
                candidate,
                by_key,
                run_id=calibration_id,
                preprocessing_fingerprint=preprocessing_fingerprint(),
            )
        )

    primary_only = [item for item in review_evidence if item.pair_id not in audit_pair_ids]
    hard_audit = [item for item in review_evidence if item.pair_id in audit_pair_ids]
    batch_paths = create_review_batches(
        config.artifacts_path,
        primary_only,
        dataset.records,
        source_run=calibration_id,
        assignment=[config.reviewers[0]],
        seed=config.seed,
        batch_size=config.review_batch_size,
    )
    batch_paths += create_review_batches(
        config.artifacts_path,
        hard_audit,
        dataset.records,
        source_run=calibration_id,
        assignment=config.reviewers[:2],
        seed=config.seed + 1,
        batch_size=config.review_batch_size,
    )
    batch_manifests = [read_json(path / "manifest.json") for path in batch_paths]
    summary = calibration_summary(rows, audit_pair_ids)
    write_immutable_json(
        directory / "manifest.json",
        {
            "schema_version": "dedup-calibration-v1",
            "calibration_id": calibration_id,
            "dataset_fingerprint": dataset.fingerprint,
            "selection_policy": CALIBRATION_SELECTION_POLICY,
            "evaluation_scope": "DEVELOPMENT_ONLY",
            "test_metrics_allowed": False,
            "source_benchmark_id": source_benchmark_id,
            "source_benchmark_directory": benchmark_directory.as_posix(),
            "source_benchmark_pair_count": len(benchmark_rows),
            "source_benchmark_manifest_sha256": source_manifest_sha256,
            "source_benchmark_pool_sha256": source_pool_sha256,
            "calibration_pool_sha256": file_sha256(calibration_pool_path),
            "seed": config.seed,
            "primary_reviewer": config.reviewers[0],
            "audit_reviewer": config.reviewers[1] if audit_pair_ids else None,
            "review_batch_size": config.review_batch_size,
            "review_batches": [
                {
                    "review_batch_id": manifest["review_batch_id"],
                    "pair_count": manifest["pair_count"],
                    "assignment": manifest["assignment"],
                }
                for manifest in batch_manifests
            ],
            **summary,
            "frozen": False,
        },
    )
    if file_sha256(benchmark_manifest_path) != source_manifest_sha256 or file_sha256(
        benchmark_pool_path
    ) != source_pool_sha256:
        raise RuntimeError("The source benchmark changed while creating the calibration")
    _print(
        {
            "calibration_directory": str(directory),
            "calibration_id": calibration_id,
            "pairs": len(rows),
            "hard_audit_pairs": len(audit_pair_ids),
            "review_batches": [str(path) for path in batch_paths],
            "source_benchmark_id": source_benchmark_id,
            "source_benchmark_pairs_preserved": len(benchmark_rows),
        }
    )


def command_review_init(args: argparse.Namespace) -> None:
    path = initialize_reviewer_draft(_config(args).artifacts_path, args.batch_id, args.reviewer_id)
    _print({"draft": str(path)})


def command_review_submit(args: argparse.Namespace) -> None:
    path = submit_reviewer_annotations(_config(args).artifacts_path, args.batch_id, args.reviewer_id)
    _print({"final": str(path)})


def command_review_ui(args: argparse.Namespace) -> None:
    serve_review_ui(
        _config(args).artifacts_path,
        args.batch_id,
        args.reviewer_id,
        port=args.port,
        open_browser=not args.no_browser,
    )


def command_review_followup(args: argparse.Namespace) -> None:
    config = _config(args)
    paths = create_uncertain_followup_batches(
        config.artifacts_path,
        [Path(value) for value in args.annotations],
        reviewer_id=args.reviewer_id,
        seed=config.seed,
        batch_size=config.review_batch_size,
    )
    _print({"review_batches": [str(path) for path in paths]})


def command_adjudication_queue(args: argparse.Namespace) -> None:
    path = create_adjudication_queue(
        _config(args).artifacts_path, args.batch_id, [Path(value) for value in args.annotations]
    )
    _print({"queue": str(path)})


def command_calibration_adjudication_queue(args: argparse.Namespace) -> None:
    config = _config(args)
    calibration_directory = Path(args.calibration).resolve()
    manifest = read_json(calibration_directory / "manifest.json")
    calibration_id = str(manifest["calibration_id"])
    batch_ids = [str(batch["review_batch_id"]) for batch in manifest["review_batches"]]
    path = create_combined_adjudication_queue(
        config.artifacts_path,
        batch_ids,
        [Path(value) for value in args.annotations],
        adjudication_id=calibration_id,
    )
    _print(
        {
            "adjudication_id": calibration_id,
            "queue": str(path),
            "pairs": sum(1 for _ in read_jsonl(path)),
        }
    )


def command_adjudication_init(args: argparse.Namespace) -> None:
    path = initialize_adjudication_draft(
        _config(args).artifacts_path, args.batch_id, args.adjudicator_id
    )
    _print({"draft": str(path)})


def command_adjudication_submit(args: argparse.Namespace) -> None:
    path = submit_adjudication(
        _config(args).artifacts_path, args.batch_id, args.adjudicator_id
    )
    _print({"decisions": str(path)})


def command_adjudication_ui(args: argparse.Namespace) -> None:
    serve_adjudication_ui(
        _config(args).artifacts_path,
        args.adjudication_id,
        args.adjudicator_id,
        port=args.port,
        open_browser=not args.no_browser,
    )


def command_freeze_benchmark(args: argparse.Namespace) -> None:
    benchmark_directory = Path(args.benchmark)
    pool = list(read_jsonl(benchmark_directory / "pool.jsonl"))
    annotation_paths = [Path(value) for value in args.annotations]
    adjudication_paths = [Path(value) for value in args.adjudication]
    decisions, unresolved = collect_resolved_decisions(annotation_paths, adjudication_paths)
    expected = {row["pair_id"] for row in pool}
    missing = expected - set(decisions)
    uncertain = {
        pair_id
        for pair_id, decision in decisions.items()
        if decision.label.value == "UNCERTAIN"
    }
    if unresolved or missing or uncertain:
        raise RuntimeError(
            "Cannot freeze benchmark: "
            f"{len(unresolved)} disagreements, {len(missing)} missing, "
            f"{len(uncertain)} uncertain"
        )
    gold = [
        {
            **row,
            "schema_version": "dedup-gold-pair-v1",
            "label": decisions[row["pair_id"]].label.value,
            "preferred_record_key": decisions[row["pair_id"]].preferred_record_key,
        }
        for row in pool
    ]
    gold_path = benchmark_directory / "gold.jsonl"
    write_immutable_jsonl(gold_path, gold)
    manifest = read_json(benchmark_directory / "manifest.json")
    frozen = {
        **manifest,
        "schema_version": "dedup-benchmark-frozen-v1",
        "frozen": True,
        "gold_sha256": file_sha256(gold_path),
        "annotation_hashes": {
            path.as_posix(): file_sha256(path)
            for path in sorted((*annotation_paths, *adjudication_paths))
        },
    }
    write_immutable_json(benchmark_directory / "frozen_manifest.json", frozen)
    _print({"gold": str(gold_path), "pair_count": len(gold)})


def command_freeze_calibration(args: argparse.Namespace) -> None:
    config = _config(args)
    calibration_directory = Path(args.calibration).resolve()
    pool = list(read_jsonl(calibration_directory / "pool.jsonl"))
    manifest = read_json(calibration_directory / "manifest.json")
    if manifest.get("evaluation_scope") != "DEVELOPMENT_ONLY":
        raise ValueError("The supplied artifact is not a development-only calibration")
    if any(row.get("split") != "development" for row in pool):
        raise ValueError("A calibration pool cannot contain test pairs")

    annotation_paths = [Path(value) for value in args.annotations]
    adjudication_paths = [Path(value) for value in args.adjudication]
    batch_ids = [str(batch["review_batch_id"]) for batch in manifest["review_batches"]]
    missing_reviews = missing_assigned_reviews(
        config.artifacts_path,
        batch_ids,
        annotation_paths,
    )
    waived_reviews: set[tuple[str, str]] = set()
    if args.waive_second_review:
        audit_reviewer = manifest.get("audit_reviewer")
        if not isinstance(audit_reviewer, str) or not audit_reviewer:
            raise ValueError("This calibration does not declare an audit reviewer to waive")
        waived_reviews = {
            item for item in missing_reviews if item[1] == audit_reviewer
        }
        missing_reviews -= waived_reviews
    decisions, unresolved = collect_resolved_decisions(annotation_paths, adjudication_paths)
    expected = {row["pair_id"] for row in pool}
    missing = expected - set(decisions)
    extra = set(decisions) - expected
    uncertain = {
        pair_id
        for pair_id, decision in decisions.items()
        if pair_id in expected and decision.label.value == "UNCERTAIN"
    }
    if missing_reviews or unresolved or missing or extra or uncertain:
        raise RuntimeError(
            "Cannot freeze calibration: "
            f"{len(missing_reviews)} assigned reviews missing, "
            f"{len(unresolved)} disagreements, {len(missing)} pairs missing, "
            f"{len(extra)} out-of-scope, {len(uncertain)} uncertain"
        )
    gold = [
        {
            **row,
            "schema_version": "dedup-calibration-gold-pair-v1",
            "label": decisions[row["pair_id"]].label.value,
            "preferred_record_key": decisions[row["pair_id"]].preferred_record_key,
        }
        for row in pool
    ]
    gold_path = calibration_directory / "calibration_gold.jsonl"
    write_immutable_jsonl(gold_path, gold)
    frozen = {
        **manifest,
        "schema_version": "dedup-calibration-frozen-v1",
        "frozen": True,
        "evaluation_scope": "DEVELOPMENT_ONLY",
        "test_metrics_allowed": False,
        "independent_hard_audit_completed": not waived_reviews,
        "second_review_waived": bool(waived_reviews),
        "waived_reviewer": manifest.get("audit_reviewer") if waived_reviews else None,
        "waived_assigned_review_count": len(waived_reviews),
        "gold_sha256": file_sha256(gold_path),
        "annotation_hashes": {
            path.as_posix(): file_sha256(path)
            for path in sorted((*annotation_paths, *adjudication_paths))
        },
    }
    write_immutable_json(calibration_directory / "frozen_manifest.json", frozen)
    _print(
        {
            "calibration_gold": str(gold_path),
            "pair_count": len(gold),
            "evaluation_scope": "DEVELOPMENT_ONLY",
            "independent_hard_audit_completed": not waived_reviews,
            "second_review_waived": bool(waived_reviews),
            "waived_assigned_review_count": len(waived_reviews),
        }
    )


def command_evaluate(args: argparse.Namespace) -> None:
    evidence_path = Path(args.evidence)
    evidence = _load_evidence([str(evidence_path)])
    gold_path = Path(args.gold)
    metrics = evaluate_evidence(evidence, load_gold(gold_path), score_feature=args.score_feature)
    run_manifest_path = evidence_path.parent / "manifest.json"
    if run_manifest_path.exists():
        manifest = read_json(run_manifest_path)
        metrics["run_id"] = manifest.get("run_id")
        metrics["dataset_fingerprint"] = manifest.get("dataset_fingerprint")
        metrics["configuration_fingerprint"] = manifest.get("configuration_fingerprint")
        metrics["preprocessing_fingerprint"] = manifest.get("preprocessing_fingerprint")
        metrics["model_fingerprints"] = manifest.get("model_fingerprints", {})
        metrics["runtime_seconds"] = manifest.get("runtime_seconds")
        metrics["peak_rss_mb"] = manifest.get("peak_rss_mb")
        metrics["package_versions"] = manifest.get("package_versions", {})
        metrics["seed"] = manifest.get("seed")
    metrics["gold_fingerprint"] = file_sha256(gold_path)
    output = (
        evidence_path.parent
        / "evaluation"
        / metrics["gold_fingerprint"][:16]
        / args.score_feature.replace("/", "_")
    )
    write_evaluation_report(output, metrics)
    _print({"evaluation_directory": str(output), "status": metrics["status"]})


def command_evaluate_calibration(args: argparse.Namespace) -> None:
    evidence_path = Path(args.evidence)
    evidence = _load_evidence([str(evidence_path)])
    gold_path = Path(args.gold)
    metrics = evaluate_calibration_evidence(
        evidence,
        load_calibration_gold(gold_path),
        score_feature=args.score_feature,
    )
    run_manifest_path = evidence_path.parent / "manifest.json"
    if run_manifest_path.exists():
        run_manifest = read_json(run_manifest_path)
        metrics["run_id"] = run_manifest.get("run_id")
        metrics["dataset_fingerprint"] = run_manifest.get("dataset_fingerprint")
        metrics["configuration_fingerprint"] = run_manifest.get(
            "configuration_fingerprint"
        )
        metrics["preprocessing_fingerprint"] = run_manifest.get(
            "preprocessing_fingerprint"
        )
        metrics["model_fingerprints"] = run_manifest.get("model_fingerprints", {})
        metrics["runtime_seconds"] = run_manifest.get("runtime_seconds")
        metrics["peak_rss_mb"] = run_manifest.get("peak_rss_mb")
        metrics["package_versions"] = run_manifest.get("package_versions", {})
        metrics["seed"] = run_manifest.get("seed")
    metrics["calibration_gold_fingerprint"] = file_sha256(gold_path)
    output = (
        evidence_path.parent
        / "calibration_evaluation"
        / metrics["calibration_gold_fingerprint"][:16]
        / args.score_feature.replace("/", "_")
    )
    write_calibration_report(output, metrics)
    _print(
        {
            "calibration_evaluation_directory": str(output),
            "status": metrics["status"],
            "evaluation_scope": "DEVELOPMENT_ONLY",
        }
    )


def command_finalize(args: argparse.Namespace) -> None:
    config = _config(args)
    dataset = _dataset(config)
    annotation_paths = [Path(value) for value in args.annotations]
    adjudication_paths = [Path(value) for value in args.adjudication]
    decisions, unresolved = collect_resolved_decisions(annotation_paths, adjudication_paths)
    if unresolved:
        raise RuntimeError(f"Cannot finalize with {len(unresolved)} unresolved review disagreements")
    endpoint_map: dict[str, tuple[str, str]] = {}
    for item in _load_evidence(args.evidence):
        endpoint_map[item.pair_id] = (item.left_record_key, item.right_record_key)
    for catalog_path in args.pair_catalog:
        for row in read_jsonl(Path(catalog_path)):
            endpoint_map[row["pair_id"]] = tuple(
                sorted((row["left_record_key"], row["right_record_key"]))
            )
    grouping = build_duplicate_groups(
        dataset.records, decisions, config, pair_endpoints=endpoint_map
    )
    if grouping.pending_semantic_groups:
        raise RuntimeError(
            f"Cannot finalize semantic groups; {len(grouping.closure_pair_ids)} closure pairs need review "
            f"and {len(grouping.blocked_pair_ids)} pairs block merging"
        )
    run_id = args.run_id or sha256_json(
        {
            "dataset": dataset.fingerprint,
            "decisions": sorted(decisions),
            "mode": "human-confirmed-semantic-v1" if decisions else "exact-only-v1",
            "automatic_exact_key": "nfkc-casefold-whitespace-terminal-v1",
            "representative_policy": "representative-precedence-v1",
        }
    )
    finalized, processed = finalize_and_publish(
        config,
        dataset_fingerprint=dataset.fingerprint,
        run_id=run_id,
        records=dataset.records,
        grouping=grouping,
        dataset_version=args.dataset_version,
    )
    _print({"finalized": str(finalized), "processed": str(processed), "active_corpus_changed": False})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Question-bank preprocessing and deduplication")
    parser.add_argument("--config", help="YAML or JSON configuration path")
    commands = parser.add_subparsers(required=True)
    prepare = commands.add_parser("prepare", help="Validate and prepare immutable source records")
    prepare.set_defaults(handler=command_prepare)

    run = commands.add_parser("run", help="Run one independently evaluable candidate method")
    run.add_argument(
        "method",
        choices=[
            "exact",
            "fuzzy",
            "tfidf-word",
            "tfidf-char",
            "tfidf-combined",
            "embedding-minilm",
            "embedding-mpnet",
            "embedding-snowflake",
        ],
    )
    run.set_defaults(handler=command_run)

    cross = commands.add_parser("cross-encoder", help="Score only a fused shortlist")
    cross.add_argument("--evidence", nargs="+", required=True)
    cross.add_argument("--pairs", help="Optional benchmark pool whose pairs must all be scored")
    cross.set_defaults(handler=command_cross_encoder)

    benchmark = commands.add_parser("benchmark", help="Create the blinded stratified benchmark")
    benchmark.add_argument("--evidence", nargs="+", required=True)
    benchmark.set_defaults(handler=command_benchmark)

    calibration = commands.add_parser(
        "calibration",
        help="Create development-only review batches while preserving the source benchmark",
    )
    calibration.add_argument(
        "benchmark", help="Immutable benchmark directory containing manifest.json and pool.jsonl"
    )
    calibration.set_defaults(handler=command_calibration)

    review_init = commands.add_parser("review-init", help="Create an editable reviewer draft")
    review_init.add_argument("batch_id")
    review_init.add_argument("reviewer_id")
    review_init.set_defaults(handler=command_review_init)

    review_submit = commands.add_parser("review-submit", help="Validate and freeze a reviewer draft")
    review_submit.add_argument("batch_id")
    review_submit.add_argument("reviewer_id")
    review_submit.set_defaults(handler=command_review_submit)

    review_ui = commands.add_parser(
        "review-ui", help="Open a local blinded browser interface for one review batch"
    )
    review_ui.add_argument("batch_id")
    review_ui.add_argument("reviewer_id")
    review_ui.add_argument("--port", type=int, default=8765)
    review_ui.add_argument("--no-browser", action="store_true")
    review_ui.set_defaults(handler=command_review_ui)

    review_followup = commands.add_parser(
        "review-followup", help="Double-label all UNCERTAIN decisions"
    )
    review_followup.add_argument("reviewer_id")
    review_followup.add_argument("--annotations", nargs="+", required=True)
    review_followup.set_defaults(handler=command_review_followup)

    adjudication = commands.add_parser("adjudication-queue", help="Create disagreement adjudication work")
    adjudication.add_argument("batch_id")
    adjudication.add_argument("--annotations", nargs="+", required=True)
    adjudication.set_defaults(handler=command_adjudication_queue)

    calibration_adjudication = commands.add_parser(
        "calibration-adjudication-queue",
        help="Create one adjudication queue for unresolved calibration decisions",
    )
    calibration_adjudication.add_argument("calibration")
    calibration_adjudication.add_argument("--annotations", nargs="+", required=True)
    calibration_adjudication.set_defaults(handler=command_calibration_adjudication_queue)

    adjudication_init = commands.add_parser(
        "adjudication-init", help="Create an editable adjudication draft"
    )
    adjudication_init.add_argument("batch_id")
    adjudication_init.add_argument("adjudicator_id")
    adjudication_init.set_defaults(handler=command_adjudication_init)

    adjudication_submit = commands.add_parser(
        "adjudication-submit", help="Validate and freeze adjudication decisions"
    )
    adjudication_submit.add_argument("batch_id")
    adjudication_submit.add_argument("adjudicator_id")
    adjudication_submit.set_defaults(handler=command_adjudication_submit)

    adjudication_ui = commands.add_parser(
        "adjudication-ui", help="Open a local browser interface for final binary adjudication"
    )
    adjudication_ui.add_argument("adjudication_id")
    adjudication_ui.add_argument("adjudicator_id")
    adjudication_ui.add_argument("--port", type=int, default=8765)
    adjudication_ui.add_argument("--no-browser", action="store_true")
    adjudication_ui.set_defaults(handler=command_adjudication_ui)

    freeze = commands.add_parser(
        "freeze-benchmark", help="Freeze fully adjudicated benchmark gold labels"
    )
    freeze.add_argument("benchmark", help="Benchmark directory containing pool.jsonl")
    freeze.add_argument("--annotations", nargs="+", required=True)
    freeze.add_argument("--adjudication", nargs="*", default=[])
    freeze.set_defaults(handler=command_freeze_benchmark)

    freeze_calibration = commands.add_parser(
        "freeze-calibration", help="Freeze fully adjudicated development-only calibration labels"
    )
    freeze_calibration.add_argument(
        "calibration", help="Calibration directory containing manifest.json and pool.jsonl"
    )
    freeze_calibration.add_argument("--annotations", nargs="+", required=True)
    freeze_calibration.add_argument("--adjudication", nargs="*", default=[])
    freeze_calibration.add_argument(
        "--waive-second-review",
        action="store_true",
        help=(
            "Proceed without missing audit-reviewer annotations and record the "
            "calibration as single-review rather than independent double-review"
        ),
    )
    freeze_calibration.set_defaults(handler=command_freeze_calibration)

    evaluate = commands.add_parser(
        "evaluate", help="Tune on development and evaluate once on held-out test"
    )
    evaluate.add_argument("--evidence", required=True)
    evaluate.add_argument("--gold", required=True)
    evaluate.add_argument("--score-feature", required=True)
    evaluate.set_defaults(handler=command_evaluate)

    evaluate_calibration = commands.add_parser(
        "evaluate-calibration",
        help="Tune a threshold on calibration pairs without producing test metrics",
    )
    evaluate_calibration.add_argument("--evidence", required=True)
    evaluate_calibration.add_argument("--gold", required=True)
    evaluate_calibration.add_argument("--score-feature", required=True)
    evaluate_calibration.set_defaults(handler=command_evaluate_calibration)

    finalize = commands.add_parser("finalize", help="Build a separate, inactive processed corpus")
    finalize.add_argument("--annotations", nargs="*", default=[])
    finalize.add_argument("--adjudication", nargs="*", default=[])
    finalize.add_argument("--evidence", nargs="*", default=[])
    finalize.add_argument("--pair-catalog", nargs="*", default=[])
    finalize.add_argument("--run-id")
    finalize.add_argument("--dataset-version")
    finalize.set_defaults(handler=command_finalize)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.handler(args)


__all__ = ["build_parser", "main"]
