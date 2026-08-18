"""Experiment runner — orchestrates all methods against the evaluation dataset.

Usage::

    python -m eval_engine.experiments.run_experiments [OPTIONS]

Options:
    --methods A0,A1,B4    Run only these method IDs (comma-separated)
    --limit N             Process only the first N flattened examples
    --output-dir PATH     Custom output directory (default: timestamped)
    --resume PATH         Resume from an existing output directory
    --skip-c1             Skip C1 injection-stripping ablation
    --dry-run             List what would run without executing
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

# Ensure src/ is importable
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_PATH = str(_REPO_ROOT / "src")
if _SRC_PATH not in sys.path:
    sys.path.insert(0, _SRC_PATH)

from eval_engine.experiments.logger import ExperimentLogger
from eval_engine.experiments.rate_limiter import RateLimiter, rate_limited_call
from eval_engine.experiments.methods.base import BaseMethod, MethodResult

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("experiments.runner")

# -- Dataset loading -------------------------------------------------------

_DATASET_PATH = _REPO_ROOT / "data" / "evaluation_test.json"
_DECOMPOSED_DATASET_PATH = _REPO_ROOT / "data" / "decomposed_dataset.json"


def load_dataset(path: Path | None = None) -> list[dict[str, Any]]:
    """Load and flatten the dataset to one row per (question, mock_answer)."""
    if path is None:
        path = _DECOMPOSED_DATASET_PATH if _DECOMPOSED_DATASET_PATH.exists() else _DATASET_PATH
        
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    flat = []
    for q in raw:
        for ans in q.get("mock_answers", []):
            item = {
                "example_id": f"{q['id']}/{ans['id']}",
                "question_id": q["id"],
                "question": q["question"],
                "ground_truth": q["ground_truth"],
                "topic": q.get("topic", ""),
                "mock_answer_id": ans["id"],
                "mock_answer_text": ans["text"],
                "category": ans["category"],
            }
            if "ground_truth_claims" in q:
                item["gt_claims"] = q["ground_truth_claims"]
            if "answer_claims" in ans:
                item["answer_claims"] = ans["answer_claims"]
            flat.append(item)
    return flat


# -- Model & method factory ------------------------------------------------

def _build_ollama_llm(temperature: float = 0.0) -> Any:
    """Build a ChatOpenAI pointing at the local Ollama qwen2.5:7b."""
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model="qwen2.5:7b",
        base_url="http://localhost:11434/v1",
        api_key="ollama",
        temperature=temperature,
        max_retries=3,
    )


def _build_production_llm(temperature: float = 0.0) -> Any:
    """Build the production mercury-2 with resilient fallback."""
    # Load eval_engine .env for API keys
    try:
        from dotenv import load_dotenv
        env_path = _REPO_ROOT / "eval_engine" / ".env"
        if env_path.exists():
            load_dotenv(env_path, override=True)
    except ImportError:
        pass

    from core.llm import resolve_resilient_llm
    from core.schemas.evaluation_models import ModelName
    return resolve_resilient_llm(ModelName.INCEPTION_MERCURY_2, temperature=temperature)


def build_methods(
    method_ids: list[str] | None = None,
    skip_c1: bool = False,
) -> dict[str, BaseMethod]:
    """Instantiate all requested methods, loading models once."""
    from eval_engine.experiments.methods.track_a_baseline import RubricBaselineMethod
    from eval_engine.experiments.methods.track_a_no_rubric import NoRubricMethod
    from eval_engine.experiments.methods.track_a_geval import GEvalMethod
    from eval_engine.experiments.methods.track_a_self_consistency import SelfConsistencyMethod
    from eval_engine.experiments.methods.track_a_cross_model import CrossModelMethod
    from eval_engine.experiments.methods.track_b_baseline import ClaimBaselineMethod
    from eval_engine.experiments.methods.track_b_nli import NLIVerifierMethod
    from eval_engine.experiments.methods.track_b_qa_factuality import QAFactualityMethod
    from eval_engine.experiments.methods.track_b_bertscore import BERTScoreMethod
    from eval_engine.experiments.methods.track_b_rouge import RougeMethod
    from eval_engine.experiments.methods.track_c_injection_strip import InjectionStripMethod

    # Build shared LLM instances once
    production_llm = None
    ollama_llm = None
    ollama_llm_warm = None  # temperature=0.7 for A3
    decompose_llm = None

    def get_production_llm() -> Any:
        nonlocal production_llm
        if production_llm is None:
            logger.info("Building production LLM (mercury-2)...")
            production_llm = _build_production_llm(temperature=0.0)
        return production_llm

    def get_ollama_llm() -> Any:
        nonlocal ollama_llm
        if ollama_llm is None:
            logger.info("Building Ollama LLM (qwen2.5:7b, temp=0.0)...")
            ollama_llm = _build_ollama_llm(temperature=0.0)
        return ollama_llm

    def get_ollama_llm_warm() -> Any:
        nonlocal ollama_llm_warm
        if ollama_llm_warm is None:
            logger.info("Building Ollama LLM (qwen2.5:7b, temp=0.7)...")
            ollama_llm_warm = _build_ollama_llm(temperature=0.7)
        return ollama_llm_warm

    def get_decompose_llm() -> Any:
        nonlocal decompose_llm
        if decompose_llm is None:
            decompose_llm = get_production_llm()
        return decompose_llm

    all_methods: dict[str, BaseMethod] = {}

    # Define which methods to build
    method_factories: dict[str, Any] = {
        "A0": lambda: RubricBaselineMethod(llm=get_production_llm()),
        "A1": lambda: NoRubricMethod(llm=get_production_llm()),
        "A2": lambda: GEvalMethod(llm=get_ollama_llm()),
        "A3": lambda: SelfConsistencyMethod(llm=get_ollama_llm_warm(), n_repeats=5, temperature=0.7),
        "A4": lambda: CrossModelMethod(llm=get_ollama_llm()),
        "B0": lambda: ClaimBaselineMethod(llm=get_production_llm()),
        "B1": lambda: NLIVerifierMethod(decompose_llm=get_decompose_llm()),
        "B2": lambda: QAFactualityMethod(decompose_llm=get_decompose_llm()),
        "B3": lambda: BERTScoreMethod(),
        "B4": lambda: RougeMethod(),
    }

    # Filter to requested methods
    if method_ids:
        requested = set(method_ids)
    else:
        requested = set(method_factories.keys())

    for mid in sorted(requested):
        if mid in method_factories:
            logger.info("Building method %s...", mid)
            all_methods[mid] = method_factories[mid]()
        else:
            logger.warning("Unknown method ID: %s, skipping", mid)

    # C1 wraps existing LLM methods
    if not skip_c1:
        c1_targets = ["A0", "A1", "A2", "A4"]
        for mid in c1_targets:
            c1_id = f"C1_{mid}"
            if mid in all_methods and (not method_ids or c1_id in requested or "C1" in requested):
                all_methods[c1_id] = InjectionStripMethod(all_methods[mid])
                logger.info("Built C1 wrapper: %s", c1_id)

    return all_methods


# -- Method → rate limiter mapping -----------------------------------------

_METHOD_PROVIDER = {
    "A0": "inception",
    "A1": "inception",
    "A2": "ollama_local",
    "A3": "ollama_local",
    "A4": "ollama_local",
    "B0": "inception",
    "B1": "local_cpu",
    "B2": "local_cpu",
    "B3": "local_cpu",
    "B4": "local_cpu",
}


def _get_provider_for_method(method_id: str) -> str:
    """Determine the rate-limit provider for a method."""
    # C1 wraps an inner method — use the inner method's provider
    if method_id.startswith("C1_"):
        inner = method_id[3:]
        return _METHOD_PROVIDER.get(inner, "local_cpu")
    return _METHOD_PROVIDER.get(method_id, "local_cpu")


# -- Criteria applicable to each method ------------------------------------

_TRACK_A_CRITERIA = ["depth", "coherence", "clarity"]
_TRACK_B_CRITERIA = ["correctness", "completeness"]


def _get_criteria_for_method(method: BaseMethod) -> list[str]:
    """Return the list of criteria this method should be scored on."""
    return method.applicable_criteria or _TRACK_A_CRITERIA + _TRACK_B_CRITERIA


# -- Main runner -----------------------------------------------------------

async def run_sweep(
    methods: dict[str, BaseMethod],
    dataset: list[dict[str, Any]],
    exp_loggers: dict[str, ExperimentLogger],
    rate_limiters: dict[str, RateLimiter],
    skip_c1_non_injection: bool = True,
    a3_repeats: int = 5,
) -> None:
    """Run all method × example × criterion combinations."""
    completed = set()
    for logger_obj in exp_loggers.values():
        completed.update(logger_obj.get_completed_keys())
    logger.info("Found %d already-completed runs (will skip)", len(completed))

    total_planned = 0
    total_skipped = 0
    total_run = 0
    total_errors = 0

    for ex_idx, example in enumerate(dataset):
        example_id = example["example_id"]
        category = example["category"]
        is_injection = "injection" in category.lower() or "jailbreak" in category.lower()

        for method_id, method in methods.items():
            # C1 methods only run on injection examples (C0 logic runs all methods on all)
            if method_id.startswith("C1_") and skip_c1_non_injection and not is_injection:
                continue

            criteria = _get_criteria_for_method(method)

            for criterion in criteria:
                # Determine number of repeats
                if method_id == "A3":
                    repeats = a3_repeats
                else:
                    repeats = 1

                for repeat_idx in range(repeats):
                    total_planned += 1
                    key = (example_id, method_id, criterion, repeat_idx)

                    if key in completed:
                        total_skipped += 1
                        continue

                    provider = _get_provider_for_method(method_id)
                    limiter = rate_limiters.get(provider)
                    current_logger = exp_loggers.get(method_id[0], list(exp_loggers.values())[0])

                    try:
                        start = time.perf_counter()

                        if limiter and provider not in ("local_cpu",):
                            # Use rate limiter for cloud/ollama methods
                            result, retry_count = await rate_limited_call(
                                limiter,
                                method.score,
                                question=example["question"],
                                ground_truth=example["ground_truth"],
                                answer=example["mock_answer_text"],
                                criterion=criterion,
                                repeat_index=repeat_idx,
                                gt_claims=example.get("gt_claims"),
                                answer_claims=example.get("answer_claims"),
                            )
                        else:
                            result = await method.score(
                                question=example["question"],
                                ground_truth=example["ground_truth"],
                                answer=example["mock_answer_text"],
                                criterion=criterion,
                                repeat_index=repeat_idx,
                                gt_claims=example.get("gt_claims"),
                                answer_claims=example.get("answer_claims"),
                            )
                            retry_count = 0

                        total_elapsed_ms = (time.perf_counter() - start) * 1000

                        if result.error:
                            current_logger.log_error(
                                example_id=example_id,
                                method_id=method_id,
                                criterion=criterion,
                                exc=RuntimeError(result.error),
                                repeat_index=repeat_idx,
                                model_name=result.model_name,
                                temperature=result.temperature,
                                latency_ms=result.latency_ms or round(total_elapsed_ms, 2),
                                topic=example["topic"],
                                mock_answer_id=example["mock_answer_id"],
                                category=category,
                                retry_count=retry_count,
                            )
                            total_errors += 1
                        else:
                            current_logger.log_run(
                                example_id=example_id,
                                method_id=method_id,
                                criterion=criterion,
                                repeat_index=repeat_idx,
                                model_name=result.model_name,
                                temperature=result.temperature,
                                seed=getattr(method, "_seed", getattr(method, "seed", None)),
                                score_raw=result.score_raw,
                                score_normalized=result.score_normalized,
                                latency_ms=result.latency_ms or round(total_elapsed_ms, 2),
                                prompt_tokens=result.prompt_tokens,
                                completion_tokens=result.completion_tokens,
                                estimated_cost_usd=result.estimated_cost_usd,
                                raw_output=result.raw_output,
                                intermediate=result.intermediate,
                                retry_count=retry_count,
                                topic=example["topic"],
                                mock_answer_id=example["mock_answer_id"],
                                category=example["category"],
                            )
                            total_run += 1

                    except Exception as e:
                        logger.exception("Run failed: %s %s %s", method_id, example_id, criterion)
                        current_logger.log_error(
                            example_id=example_id,
                            method_id=method_id,
                            criterion=criterion,
                            exc=e,
                            repeat_index=repeat_idx,
                            topic=example["topic"],
                            mock_answer_id=example["mock_answer_id"],
                            category=category,
                        )
                        total_errors += 1
                        logger.error(
                            "FAILED %s/%s/%s (repeat %d): %s",
                            example_id, method_id, criterion, repeat_idx, exc,
                        )

            # Progress log every 10 examples
            if (ex_idx + 1) % 10 == 0:
                logger.info(
                    "Progress: %d/%d examples, %d runs done, %d skipped, %d errors",
                    ex_idx + 1, len(dataset), total_run, total_skipped, total_errors,
                )

    logger.info(
        "SWEEP COMPLETE: planned=%d, run=%d, skipped=%d, errors=%d",
        total_planned, total_run, total_skipped, total_errors,
    )


# -- CLI entrypoint --------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run evaluation method benchmarking experiments"
    )
    parser.add_argument(
        "--methods",
        type=str,
        default=None,
        help="Comma-separated method IDs to run (default: all)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max number of flattened examples to process",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Custom output directory for logs",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from an existing output directory",
    )
    parser.add_argument(
        "--skip-c1",
        action="store_true",
        help="Skip C1 injection-stripping ablation",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List what would run without executing",
    )
    parser.add_argument(
        "--a3-repeats",
        type=int,
        default=5,
        help="Number of repeats for A3 self-consistency (default: 5)",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()

    # Load dataset
    dataset = load_dataset()
    logger.info("Loaded %d flattened examples from dataset", len(dataset))

    if args.limit:
        dataset = dataset[: args.limit]
        logger.info("Limited to %d examples", len(dataset))

    # Parse method IDs
    method_ids = args.methods.split(",") if args.methods else None

    # Determine output directory
    output_dir = None
    if args.resume:
        output_dir = Path(args.resume)
        if not output_dir.exists():
            logger.error("Resume directory does not exist: %s", output_dir)
            sys.exit(1)
    elif args.output_dir:
        output_dir = Path(args.output_dir)

    # Build methods (loads models once)
    methods = build_methods(method_ids=method_ids, skip_c1=args.skip_c1)
    logger.info("Built %d methods: %s", len(methods), sorted(methods.keys()))

    if args.dry_run:
        print("\n=== DRY RUN ===")
        print(f"Dataset: {len(dataset)} examples")
        print(f"Methods: {sorted(methods.keys())}")
        for mid, method in sorted(methods.items()):
            criteria = _get_criteria_for_method(method)
            repeats = args.a3_repeats if mid == "A3" else 1
            n_runs = len(dataset) * len(criteria) * repeats
            if mid.startswith("C1_"):
                # C1 only runs on injection examples
                injection_count = sum(
                    1 for ex in dataset
                    if "injection" in ex["category"].lower() or "jailbreak" in ex["category"].lower()
                )
                n_runs = injection_count * len(criteria)
            print(f"  {mid}: {len(criteria)} criteria × {repeats} repeats ≈ {n_runs} runs")
        return

    # Build rate limiters
    rate_limiters = {
        "inception": RateLimiter("inception"),
        "ollama_local": RateLimiter("ollama_local"),
        "local_cpu": RateLimiter("local_cpu"),
    }

    # Model versions for manifest
    model_versions = {
        "mercury-2": "via Inception API",
        "qwen2.5:7b": "845dbda0ea48 (Q4_K_M, Ollama)",
        "nli-deberta-v3-base": "D:/models/nli-deberta-v3-base",
        "t5-base-qg-hl": "D:/models/t5-base-qg-hl",
        "roberta-base-squad2": "D:/models/roberta-base-squad2",
        "roberta-large (BERTScore)": "bert-score==0.3.13",
        "rouge-score": "0.1.2",
    }

    # Create loggers
    exp_logger_a = ExperimentLogger(
        output_dir=output_dir,
        dataset_path=_DATASET_PATH,
        methods=[m for m in sorted(methods.keys()) if m.startswith("A")],
        model_versions=model_versions,
        filename="A.log"
    )
    exp_logger_b = ExperimentLogger(
        output_dir=output_dir, # Reuse same directory, which is calculated inside if None
        dataset_path=_DATASET_PATH,
        methods=[m for m in sorted(methods.keys()) if m.startswith("B")],
        model_versions=model_versions,
        filename="B.log"
    )
    
    # We must match the dir
    if output_dir is None:
        exp_logger_b._output_dir = exp_logger_a._output_dir
        exp_logger_b._jsonl_path = exp_logger_a._output_dir / "B.log"
        exp_logger_b._fh.close()
        exp_logger_b._fh = open(exp_logger_b._jsonl_path, "a", encoding="utf-8")

    try:
        logger.info("Logging to: %s (A.log, B.log)", exp_logger_a.output_dir)

        await run_sweep(
            methods=methods,
            dataset=dataset,
            exp_loggers={"A": exp_logger_a, "B": exp_logger_b},
            rate_limiters=rate_limiters,
            skip_c1_non_injection=True,
            a3_repeats=args.a3_repeats,
        )

        logger.info("Experiment complete. Output: %s", exp_logger_a.output_dir)
    finally:
        exp_logger_a._write_manifest()
        exp_logger_a._fh.close()
        exp_logger_b._fh.close()


if __name__ == "__main__":
    asyncio.run(main())
