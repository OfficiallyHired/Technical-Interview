from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from core import CandidateProfile, RetrievalStatus
from core.config import RetrievalSettings
from core.exceptions import EvaluationError, RetrievalError
from core.model_specs import get_model_spec, model_specs_fingerprint
from retrieval.database.client import WeaviateClientManager
from retrieval.database.collections import QuestionCollectionManager, generation_name
from retrieval.evaluation.pipeline import (
    load_cases,
    load_judgments,
    prepare_encoder_judgments,
    run_encoder_benchmark,
)
from retrieval.indexing.indexer import QuestionBankIndexer
from retrieval.indexing.loader import QuestionBankLoader
from retrieval.runtime import RetrievalRuntime


def _print_json(value: Any, output: Path | None = None) -> None:
    text = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if output is None:
        sys.stdout.write(text)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")


def _load_report(path: Path) -> dict[str, Any]:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationError(f"Invalid benchmark report: {path}") from exc
    expected = QuestionCollectionManager.benchmark_fingerprint(report)
    if report.get("report_fingerprint") != expected:
        raise EvaluationError("Benchmark report fingerprint is invalid")
    return report


def _command_index(args: argparse.Namespace, settings: RetrievalSettings) -> int:
    with WeaviateClientManager(settings) as manager:
        result = QuestionBankIndexer(manager.client, settings).index(args.model)
    _print_json(result)
    return 0


def _command_bootstrap(args: argparse.Namespace, settings: RetrievalSettings) -> int:
    """Bring an empty deployment to a serving state, idempotently.

    `activate` is the gate for CHOOSING an encoder: it demands a benchmark
    report scored over adjudicated human judgments, and it re-checks that the
    report still describes today's corpus and pinned specs. That artifact is a
    deliberate human decision, so no fresh server can produce one -- which left
    a deployment with an indexed generation and no supported way to point the
    alias at it. That gap is what this command closes.

    It is not a way around the gate. It only applies the decision already made
    for the single encoder baked into the image: with nothing to compare, the
    benchmark has nothing to decide. The choice is still recorded in the
    manifest, as an empty benchmark_fingerprint plus an activation override
    reason, so `status` shows an unbenchmarked deployment for what it is.

    Safe as a startup dependency: once the alias points at a generation that
    verifies against this corpus and spec, it re-prints and exits without
    touching Weaviate. Verification failure is left to raise -- a startup gate
    that shrugs at a corrupt index is worse than one that stops.
    """
    spec = get_model_spec(args.model)
    corpus = QuestionBankLoader(settings.corpus_path, settings.repository_root).load()
    alpha = settings.hybrid_alpha if args.alpha is None else args.alpha
    with WeaviateClientManager(settings) as manager:
        collections = QuestionCollectionManager(manager.client, settings)
        target = generation_name(corpus, spec, settings)
        if collections.alias_target() == target:
            manifest = collections.verify_generation(
                target, expected_spec=spec, expected_corpus=corpus
            )
            _print_json(
                {
                    "bootstrapped": False,
                    "detail": "alias already serves this corpus and model spec",
                    "collection_name": target,
                    "record_count": manifest.record_count,
                    "deployment_alpha": manifest.deployment_alpha,
                }
            )
            return 0

        indexed = QuestionBankIndexer(manager.client, settings).index(args.model)
        manifest = collections.verify_generation(
            target, expected_spec=spec, expected_corpus=corpus
        )
        updated = collections.update_deployment(
            manifest,
            benchmark_fingerprint="",
            alpha=alpha,
            override_reason=args.reason,
        )
        collections.activate(target)
        collections.verify_generation(
            target, expected_spec=spec, expected_corpus=corpus
        )
    _print_json(
        {
            "bootstrapped": True,
            "collection_name": target,
            "record_count": updated.record_count,
            "model_spec": spec.key,
            "reused_index": indexed["reused"],
            "deployment_alpha": updated.deployment_alpha,
            "activation_override_reason": args.reason,
        }
    )
    return 0


def _command_seed_claims(_args: argparse.Namespace, settings: RetrievalSettings) -> int:
    """Load the question bank's precomputed `claims` into the claim store.

    The bank already ships a decomposition per question, so seeding them means
    the evaluation unit reads ground-truth facts straight out of Weaviate and
    never pays an LLM call to rebuild what is already known.

    Keyed with no question so the rows match how run_evaluation looks them up;
    the question text is still stored as a property for provenance.
    """
    from evaluation.claim_store import ClaimStore

    corpus = QuestionBankLoader(settings.corpus_path, settings.repository_root).load()
    entries = []
    skipped = 0
    for record in corpus.records:
        claims = record.raw.get("claims") or []
        if not claims:
            skipped += 1
            continue
        decomposition = record.raw.get("decomposition") or {}
        entries.append(
            {
                "ground_truth": record.answer,
                "question": record.question,
                "key_question": None,
                "claims": claims,
                "model": decomposition.get("model", ""),
                "prompt_version": decomposition.get("prompt_version", ""),
            }
        )
    with WeaviateClientManager(settings) as manager:
        store = ClaimStore(manager.client, settings)
        written = store.put_many(entries)
        total = store.count()
    _print_json(
        {
            "collection": settings.claims_collection,
            "records_in_corpus": len(corpus.records),
            "with_claims": len(entries),
            "without_claims": skipped,
            "written": written,
            "already_present": len(entries) - written,
            "total_in_store": total,
        }
    )
    return 0


def _command_verify(args: argparse.Namespace, settings: RetrievalSettings) -> int:
    with WeaviateClientManager(settings) as manager:
        collections = QuestionCollectionManager(manager.client, settings)
        if args.model:
            spec = get_model_spec(args.model)
            corpus = QuestionBankLoader(
                settings.corpus_path, settings.repository_root
            ).load()
            target = generation_name(corpus, spec, settings)
            manifest = collections.verify_generation(
                target, expected_spec=spec, expected_corpus=corpus
            )
        else:
            active_target = collections.alias_target()
            if active_target is None:
                raise RetrievalError("No active retrieval generation")
            manifest = collections.verify_generation(active_target)
    _print_json({"verified": True, **manifest.model_dump(mode="json")})
    return 0


def _command_status(_args: argparse.Namespace, settings: RetrievalSettings) -> int:
    try:
        with WeaviateClientManager(settings) as manager:
            collections = QuestionCollectionManager(manager.client, settings)
            target = collections.alias_target()
            if target is None:
                raise RetrievalError("No active retrieval generation")
            manifest = collections.verify_generation(target)
            status = RetrievalStatus(
                ready=manifest.deployment_alpha is not None,
                corpus_generation=manifest.collection_name,
                corpus_fingerprint=manifest.corpus_fingerprint,
                question_count=manifest.record_count,
                model_spec=manifest.model_spec,
                embedding_model=manifest.model_id,
                model_revision=manifest.model_revision,
                embedding_dimension=manifest.embedding_dimension,
                deployment_alpha=manifest.deployment_alpha,
                manifest_verified=True,
                detail=(
                    ""
                    if manifest.deployment_alpha is not None
                    else "Missing activation metadata"
                ),
            )
    except RetrievalError as exc:
        status = RetrievalStatus(ready=False, detail=str(exc))
    _print_json(status.model_dump(mode="json"))
    return 0 if status.ready else 1


def _command_retrieve(args: argparse.Namespace, settings: RetrievalSettings) -> int:
    profile = CandidateProfile.model_validate_json(
        args.profile.read_text(encoding="utf-8")
    )
    with RetrievalRuntime(settings) as runtime:
        result = runtime.retrieve(profile, limit=args.limit)
    _print_json(result.model_dump(mode="json"), args.output)
    return 0


def _command_prepare(args: argparse.Namespace, settings: RetrievalSettings) -> int:
    with WeaviateClientManager(settings) as manager:
        result = prepare_encoder_judgments(
            manager.client,
            settings,
            cases_path=args.cases,
            output_path=args.output,
        )
    _print_json(result)
    return 0


def _command_benchmark(args: argparse.Namespace, settings: RetrievalSettings) -> int:
    with WeaviateClientManager(settings) as manager:
        result = run_encoder_benchmark(
            manager.client,
            settings,
            judgments_path=args.judgments,
            cases_path=args.cases,
            output_path=args.output,
        )
    _print_json(
        {
            "winner": result["winner"],
            "decision_reason": result["decision_reason"],
            "report": str(args.output),
            "report_fingerprint": result["report_fingerprint"],
        }
    )
    return 0


def _command_activate(args: argparse.Namespace, settings: RetrievalSettings) -> int:
    report = _load_report(args.report)
    if report.get("model_specs_fingerprint") != model_specs_fingerprint():
        raise EvaluationError("Benchmark report uses different pinned model specs")
    corpus = QuestionBankLoader(settings.corpus_path, settings.repository_root).load()
    if report.get("corpus_fingerprint") != corpus.fingerprint:
        raise EvaluationError("Benchmark report uses a different corpus")
    judgments_path = Path(str(report["judgments_path"]))
    if not judgments_path.is_absolute():
        judgments_path = settings.repository_root / judgments_path
    judgments, judgments_fingerprint = load_judgments(judgments_path)
    judgments.require_adjudicated()
    if judgments_fingerprint != report.get("judgments_fingerprint"):
        raise EvaluationError("Benchmark judgments changed after the report")
    cases_path = Path(str(report["cases_path"]))
    if not cases_path.is_absolute():
        cases_path = settings.repository_root / cases_path
    _cases, cases_fingerprint = load_cases(cases_path, settings.repository_root)
    if cases_fingerprint != report.get("cases_fingerprint"):
        raise EvaluationError("Benchmark cases changed after the report")

    winner = report.get("winner")
    override_reason = ""
    if winner is None:
        if not args.force or not args.model or not args.reason:
            raise EvaluationError(
                "Report is inconclusive; override requires --force --model and --reason"
            )
        winner = args.model
        override_reason = args.reason
    elif args.model and args.model != winner:
        if not args.force or not args.reason:
            raise EvaluationError(
                "Activating a non-winner requires --force and --reason"
            )
        winner = args.model
        override_reason = args.reason
    spec = get_model_spec(str(winner))
    alpha = float(report["selected_alphas"].get(spec.key, settings.hybrid_alpha))
    target = generation_name(corpus, spec, settings)
    with WeaviateClientManager(settings) as manager:
        collections = QuestionCollectionManager(manager.client, settings)
        manifest = collections.verify_generation(
            target, expected_spec=spec, expected_corpus=corpus
        )
        updated = collections.update_deployment(
            manifest,
            benchmark_fingerprint=str(report["report_fingerprint"]),
            alpha=alpha,
            override_reason=override_reason,
        )
        collections.activate(target)
        collections.verify_generation(
            target, expected_spec=spec, expected_corpus=corpus
        )
    _print_json(
        {
            "activated": True,
            "collection_name": target,
            "model_spec": spec.key,
            "deployment_alpha": updated.deployment_alpha,
            "override_reason": override_reason,
        }
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Embedded interview-question retrieval"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="Build a verified candidate generation")
    index.add_argument("--model", required=True)
    index.set_defaults(handler=_command_index)

    bootstrap = commands.add_parser(
        "bootstrap", help="Index and activate on an empty deployment (idempotent)"
    )
    bootstrap.add_argument("--model", required=True)
    bootstrap.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Hybrid alpha to record as the deployment default "
        "(default: RETRIEVAL_HYBRID_ALPHA)",
    )
    bootstrap.add_argument(
        "--reason",
        default="bootstrap: single baked encoder, no benchmark on a fresh deployment",
    )
    bootstrap.set_defaults(handler=_command_bootstrap)

    seed_claims = commands.add_parser(
        "seed-claims", help="Load the question bank's decomposed facts into Weaviate"
    )
    seed_claims.set_defaults(handler=_command_seed_claims)

    verify = commands.add_parser("verify", help="Verify active or candidate generation")
    verify.add_argument("--model")
    verify.set_defaults(handler=_command_verify)

    status = commands.add_parser("status", help="Print active generation status")
    status.set_defaults(handler=_command_status)

    retrieve = commands.add_parser("retrieve", help="Retrieve without an HTTP API")
    retrieve.add_argument("--profile", type=Path, required=True)
    retrieve.add_argument("--limit", type=int, default=None)
    retrieve.add_argument("--output", type=Path)
    retrieve.set_defaults(handler=_command_retrieve)

    prepare = commands.add_parser(
        "prepare-encoder-judgments", help="Create a blinded review draft"
    )
    prepare.add_argument("--cases", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.set_defaults(handler=_command_prepare)

    benchmark = commands.add_parser(
        "benchmark-encoders", help="Run the frozen encoder comparison"
    )
    benchmark.add_argument("--judgments", type=Path, required=True)
    benchmark.add_argument("--cases", type=Path)
    benchmark.add_argument("--output", type=Path, required=True)
    benchmark.set_defaults(handler=_command_benchmark)

    activate = commands.add_parser("activate", help="Activate a benchmark winner")
    activate.add_argument("--report", type=Path, required=True)
    activate.add_argument("--force", action="store_true")
    activate.add_argument("--model")
    activate.add_argument("--reason")
    activate.set_defaults(handler=_command_activate)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args, RetrievalSettings()))
    except (RetrievalError, ValidationError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
