#!/usr/bin/env python3
"""Decompose Ready DS reference answers into atomic facts with Mercury 2.

Accepts one JSON dataset or a directory of JSON datasets. Results go to a
separate aggregate JSON file; an append-only JSONL checkpoint makes long runs
resumable without repeating successful paid requests.

Run from the repository root:
    python scripts/decompose_dataset.py --dry-run
    python scripts/decompose_dataset.py --limit 10
    python scripts/decompose_dataset.py --rate-tier payg
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core.llm import resolve_llm
from evaluation.claims import decompose

DEFAULT_INPUT = Path("data/AI_QA_DS/AI_QA/Ready DS")
DEFAULT_OUTPUT = Path("data/AI_QA_DS/AI_QA/ready_ds_facts_mercury_2.json")
SCHEMA_VERSION = "ready-ds-facts-v1"
PROMPT_VERSION = "atomic-facts-with-question-v1"

# Official Inception limits as documented on 2026-08-19. Enterprise limits
# are account-specific and can be supplied with the explicit override flags.
RATE_TIERS: dict[str, tuple[int, int, int]] = {
    "free": (100, 100_000, 10_000),
    "payg": (1_000, 1_000_000, 100_000),
}


@dataclass(frozen=True)
class DatasetItem:
    record_key: str
    payload: dict[str, Any]
    source_file: str
    source_index: int


@dataclass(frozen=True)
class RatePlan:
    requests_per_minute: int
    input_tokens_per_minute: int
    output_tokens_per_minute: int
    effective_requests_per_minute: int
    interval_seconds: float
    max_estimated_input_tokens: int
    max_output_tokens: int
    headroom: float


class StartRateLimiter:
    """Space all request attempts at the globally computed safe interval."""

    def __init__(self, interval_seconds: float) -> None:
        self.interval_seconds = interval_seconds
        self._next_start = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        loop = asyncio.get_running_loop()
        async with self._lock:
            now = loop.time()
            scheduled = max(now, self._next_start)
            self._next_start = scheduled + self.interval_seconds
        delay = scheduled - loop.time()
        if delay > 0:
            await asyncio.sleep(delay)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Decompose every reference answer into atomic facts with Mercury 2, "
            "using a resumable checkpoint and tier-aware rate limiting."
        )
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=(
            "Input JSON file or directory of JSON files "
            f"(default: {DEFAULT_INPUT.as_posix()})."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Final aggregate JSON file (default: {DEFAULT_OUTPUT.as_posix()}).",
    )
    parser.add_argument("-s", "--offset", type=int, default=0)
    parser.add_argument("-n", "--limit", type=int, default=None)
    parser.add_argument(
        "-b",
        "--batch-size",
        type=int,
        default=None,
        help="Optional number of items per scheduling batch.",
    )
    parser.add_argument(
        "-d",
        "--delay",
        type=float,
        default=0.0,
        help="Optional extra delay in seconds between scheduling batches.",
    )
    parser.add_argument(
        "-c",
        "--concurrency",
        type=int,
        default=5,
        help="Maximum in-flight requests (request starts remain globally paced).",
    )
    parser.add_argument("--model", default="mercury-2")
    parser.add_argument(
        "--rate-tier",
        choices=sorted(RATE_TIERS),
        default="free",
        help="Inception account tier used for documented limits (default: free).",
    )
    parser.add_argument("--requests-per-minute", type=int, default=None)
    parser.add_argument("--input-tokens-per-minute", type=int, default=None)
    parser.add_argument("--output-tokens-per-minute", type=int, default=None)
    parser.add_argument(
        "--rate-limit-headroom",
        type=float,
        default=0.9,
        help="Fraction of each ceiling available to this run (default: 0.9).",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=1200,
        help="Maximum Mercury output tokens reserved per request (default: 1200).",
    )
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--retry-base-delay", type=float, default=2.0)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint path (default: <output>.checkpoint.jsonl).",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume successful items from a compatible checkpoint (default: true).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace an existing output/checkpoint and start over.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the rate/ETA plan without calling Mercury.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10,
        help="Print progress after this many processed items (default: 10).",
    )
    return parser.parse_args()


def _array_from_json(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in '{path}': {exc}") from exc

    if isinstance(data, dict):
        for key in ("questions", "items", "data"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            raise ValueError(
                f"JSON object in '{path}' must contain an array under "
                "'questions', 'items', or 'data'."
            )
    if not isinstance(data, list):
        raise TypeError(
            f"Input '{path}' must contain a JSON array or supported object."
        )
    if not all(isinstance(item, dict) for item in data):
        raise ValueError(f"Every dataset item in '{path}' must be a JSON object.")
    return data


def answer_text(item: dict[str, Any]) -> str:
    return str(
        item.get("ground_truth")
        or item.get("reference_answer")
        or item.get("answer")
        or ""
    )


def _record_key(item: dict[str, Any], source_file: str, source_index: int) -> str:
    item_id = item.get("id")
    if item_id is not None and str(item_id).strip():
        return f"id:{item_id}"
    material = json.dumps(
        [source_file, source_index, item.get("question")],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return "sha256:" + hashlib.sha256(material.encode("utf-8")).hexdigest()


def load_dataset(
    input_path: Path, excluded_paths: set[Path] | None = None
) -> tuple[list[DatasetItem], list[dict[str, Any]]]:
    input_path = input_path.resolve()
    excluded = {path.resolve() for path in (excluded_paths or set())}
    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset not found: '{input_path}'.")

    if input_path.is_dir():
        files = [
            path
            for path in sorted(input_path.glob("*.json"), key=lambda value: value.name)
            if path.resolve() not in excluded
        ]
        if not files:
            raise ValueError(f"No JSON files found directly under '{input_path}'.")
    elif input_path.suffix.lower() == ".json":
        files = [input_path]
    else:
        raise ValueError(
            "--input must be a JSON file or a directory containing JSON files."
        )

    loaded: list[DatasetItem] = []
    sources: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for path in files:
        raw_items = _array_from_json(path)
        source_name = path.name if input_path.is_dir() else str(path)
        sources.append(
            {
                "file": source_name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "items": len(raw_items),
            }
        )
        for index, payload in enumerate(raw_items):
            if not str(payload.get("question") or "").strip():
                raise ValueError(
                    f"Missing question in '{source_name}' at index {index}."
                )
            if not answer_text(payload).strip():
                raise ValueError(f"Missing answer in '{source_name}' at index {index}.")
            key = _record_key(payload, source_name, index)
            if key in seen_keys:
                raise ValueError(
                    f"Duplicate record key '{key}'. IDs must be unique across input files."
                )
            seen_keys.add(key)
            
            # Remove unnecessary metadata to ensure they are not fed into LLM
            keys_to_remove = [
                "section", "source_url", "source_title", "source_focus", 
                "seniority", "primary_topic", "topics", "topic_labels", 
                "topic_scores", "rejected_topics", "topic_method", "categories"
            ]
            for k in keys_to_remove:
                payload.pop(k, None)

            loaded.append(DatasetItem(key, payload, source_name, index))
    return loaded, sources


def input_fingerprint(sources: list[dict[str, Any]]) -> str:
    canonical = json.dumps(sources, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def estimate_input_tokens(item: DatasetItem) -> int:
    # Conservative for English/code; the fixed allowance covers instructions
    # and the structured-output JSON schema.
    chars = len(str(item.payload["question"])) + len(answer_text(item.payload))
    return math.ceil(chars / 3) + 750


def build_rate_plan(args: argparse.Namespace, items: list[DatasetItem]) -> RatePlan:
    if not 0 < args.rate_limit_headroom < 1:
        raise ValueError(
            "--rate-limit-headroom must be greater than 0 and less than 1."
        )
    if args.max_output_tokens <= 0:
        raise ValueError("--max-output-tokens must be positive.")

    tier_rpm, tier_input_tpm, tier_output_tpm = RATE_TIERS[args.rate_tier]
    rpm = tier_rpm if args.requests_per_minute is None else args.requests_per_minute
    input_tpm = (
        tier_input_tpm
        if args.input_tokens_per_minute is None
        else args.input_tokens_per_minute
    )
    output_tpm = (
        tier_output_tpm
        if args.output_tokens_per_minute is None
        else args.output_tokens_per_minute
    )
    if min(rpm, input_tpm, output_tpm) <= 0:
        raise ValueError("All rate-limit ceilings must be positive.")

    max_input = max((estimate_input_tokens(item) for item in items), default=1)
    effective_rpm = min(
        math.floor(rpm * args.rate_limit_headroom),
        math.floor(input_tpm * args.rate_limit_headroom / max_input),
        math.floor(output_tpm * args.rate_limit_headroom / args.max_output_tokens),
    )
    if effective_rpm < 1:
        raise ValueError(
            "A request cannot fit within the configured limits and headroom. "
            "Raise the tier/limits or lower --max-output-tokens."
        )
    return RatePlan(
        requests_per_minute=rpm,
        input_tokens_per_minute=input_tpm,
        output_tokens_per_minute=output_tpm,
        effective_requests_per_minute=effective_rpm,
        interval_seconds=60.0 / effective_rpm,
        max_estimated_input_tokens=max_input,
        max_output_tokens=args.max_output_tokens,
        headroom=args.rate_limit_headroom,
    )


def checkpoint_header(
    *, fingerprint: str, model: str, input_path: Path
) -> dict[str, Any]:
    return {
        "type": "run",
        "schema_version": SCHEMA_VERSION,
        "prompt_version": PROMPT_VERSION,
        "input_fingerprint": fingerprint,
        "input": str(input_path),
        "model": model,
        "created_at": utc_now(),
    }


def _compatible_header(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    fields = ("schema_version", "prompt_version", "input_fingerprint", "model")
    return actual.get("type") == "run" and all(
        actual.get(field) == expected.get(field) for field in fields
    )


def load_checkpoint(
    checkpoint_path: Path, expected_header: dict[str, Any]
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    completed: dict[str, dict[str, Any]] = {}
    failures: dict[str, dict[str, Any]] = {}
    if not checkpoint_path.exists():
        return completed, failures

    with checkpoint_path.open(encoding="utf-8") as handle:
        lines = [line for line in handle if line.strip()]
    if not lines:
        raise ValueError(f"Checkpoint '{checkpoint_path}' is empty.")
    try:
        header = json.loads(lines[0])
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Checkpoint header is invalid JSON: {checkpoint_path}"
        ) from exc
    if not _compatible_header(header, expected_header):
        raise ValueError(
            f"Checkpoint '{checkpoint_path}' belongs to a different input, model, "
            "schema, or prompt. Use another --output or pass --overwrite."
        )

    for line_number, line in enumerate(lines[1:], start=2):
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            if line_number == len(lines):
                print(
                    f"Ignoring an incomplete final checkpoint line in '{checkpoint_path}'.",
                    file=sys.stderr,
                )
                break
            raise ValueError(
                f"Invalid JSON in checkpoint '{checkpoint_path}' at line {line_number}."
            ) from exc
        key = event.get("record_key")
        if not key:
            continue
        if event.get("status") == "completed" and isinstance(event.get("item"), dict):
            completed[key] = event["item"]
            failures.pop(key, None)
        elif event.get("status") == "failed":
            failures[key] = event
    return completed, failures


def append_checkpoint(checkpoint_path: Path, event: dict[str, Any]) -> None:
    with checkpoint_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    value = headers.get("retry-after") or headers.get("Retry-After")
    try:
        return max(0.0, float(value)) if value is not None else None
    except (TypeError, ValueError):
        return None


def write_final_output(
    *,
    output_path: Path,
    input_path: Path,
    sources: list[dict[str, Any]],
    fingerprint: str,
    model: str,
    rate_tier: str,
    rate_plan: RatePlan,
    selected: list[DatasetItem],
    completed: dict[str, dict[str, Any]],
    failures: dict[str, dict[str, Any]],
) -> None:
    ordered_items = [
        completed[item.record_key] for item in selected if item.record_key in completed
    ]
    ordered_failures = [
        failures[item.record_key]
        for item in selected
        if item.record_key not in completed and item.record_key in failures
    ]
    document = {
        "metadata": {
            "schema_version": SCHEMA_VERSION,
            "prompt_version": PROMPT_VERSION,
            "status": "complete" if len(ordered_items) == len(selected) else "partial",
            "generated_at": utc_now(),
            "input": str(input_path),
            "input_fingerprint": fingerprint,
            "sources": sources,
            "model": model,
            "rate_tier": rate_tier,
            "rate_plan": {
                "requests_per_minute": rate_plan.requests_per_minute,
                "input_tokens_per_minute": rate_plan.input_tokens_per_minute,
                "output_tokens_per_minute": rate_plan.output_tokens_per_minute,
                "effective_requests_per_minute": rate_plan.effective_requests_per_minute,
                "max_estimated_input_tokens": rate_plan.max_estimated_input_tokens,
                "max_output_tokens": rate_plan.max_output_tokens,
                "headroom": rate_plan.headroom,
            },
            "selected_items": len(selected),
            "completed_items": len(ordered_items),
            "failed_items": len(ordered_failures),
        },
        "items": ordered_items,
        "failures": ordered_failures,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    temporary_path.replace(output_path)


async def process_item(
    *,
    item: DatasetItem,
    llm: Any,
    limiter: StartRateLimiter,
    args: argparse.Namespace,
    checkpoint_path: Path,
) -> tuple[str, dict[str, Any]]:
    question = str(item.payload["question"])
    answer = answer_text(item.payload)
    claim_objects = None
    for attempt in range(args.max_retries + 1):
        await limiter.acquire()
        try:
            claim_objects = await decompose(
                answer, llm, question=question, use_cache=False
            )
            break
        # Provider/client versions expose several unrelated exception classes;
        # all failed API attempts need identical checkpoint and retry treatment.
        except Exception as exc:  # noqa: BLE001
            if attempt >= args.max_retries:
                event = {
                    "type": "item",
                    "record_key": item.record_key,
                    "status": "failed",
                    "source_file": item.source_file,
                    "source_index": item.source_index,
                    "question_id": item.payload.get("id"),
                    "attempts": attempt + 1,
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:2000],
                    "failed_at": utc_now(),
                }
                append_checkpoint(checkpoint_path, event)
                return "failed", event

            server_delay = retry_after_seconds(exc)
            exponential_delay = min(
                60.0, args.retry_base_delay * (2**attempt) + random.uniform(0.0, 1.0)
            )
            delay = max(server_delay or 0.0, exponential_delay)
            print(
                f"Retrying {item.record_key} after {type(exc).__name__} "
                f"(attempt {attempt + 2}/{args.max_retries + 1}, wait {delay:.1f}s).",
                file=sys.stderr,
            )
            await asyncio.sleep(delay)

    if claim_objects is None:
        raise AssertionError("unreachable")
    result = dict(item.payload)
    result["claims"] = [claim.model_dump() for claim in claim_objects]
    result["decomposition"] = {
        "status": "completed",
        "model": args.model,
        "prompt_version": PROMPT_VERSION,
        "source_file": item.source_file,
        "source_index": item.source_index,
        "completed_at": utc_now(),
    }
    event = {
        "type": "item",
        "record_key": item.record_key,
        "status": "completed",
        "item": result,
    }
    # A local checkpoint failure must stop the run instead of repeating a
    # successful paid API request whose result could not be persisted.
    append_checkpoint(checkpoint_path, event)
    return "completed", event


async def main() -> None:
    args = parse_args()
    if args.offset < 0 or (args.limit is not None and args.limit < 0):
        raise ValueError("--offset and --limit cannot be negative.")
    if args.concurrency < 1 or args.max_retries < 0 or args.progress_every < 1:
        raise ValueError(
            "Concurrency/progress must be positive; retries cannot be negative."
        )
    if args.batch_size is not None and args.batch_size < 1:
        raise ValueError("--batch-size must be positive when supplied.")
    if args.delay < 0 or args.retry_base_delay < 0:
        raise ValueError("Delay values cannot be negative.")

    input_path = args.input.resolve()
    output_path = args.output.resolve()
    checkpoint_path = (
        args.checkpoint.resolve()
        if args.checkpoint
        else output_path.with_suffix(output_path.suffix + ".checkpoint.jsonl")
    )

    if output_path == input_path or checkpoint_path == input_path:
        raise ValueError("Output and checkpoint paths must not replace the input path.")
    if (
        input_path.is_dir()
        and output_path.parent == input_path
        and output_path.exists()
    ):
        try:
            existing_output = json.loads(output_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Refusing to replace an existing JSON file inside the input directory. "
                "Choose an output path outside Ready DS."
            ) from exc
        if not (
            isinstance(existing_output, dict)
            and existing_output.get("metadata", {}).get("schema_version")
            == SCHEMA_VERSION
        ):
            raise ValueError(
                "Refusing to replace an input JSON file. Choose an output path outside "
                "Ready DS."
            )

    if args.overwrite:
        if not args.dry_run:
            output_path.unlink(missing_ok=True)
            checkpoint_path.unlink(missing_ok=True)
    elif not args.resume and (output_path.exists() or checkpoint_path.exists()):
        raise ValueError(
            "Output or checkpoint already exists. Use --resume, choose a new --output, "
            "or explicitly pass --overwrite."
        )

    all_items, sources = load_dataset(input_path, {output_path, checkpoint_path})
    end = args.offset + args.limit if args.limit is not None else len(all_items)
    selected = all_items[args.offset : end]
    if not selected:
        raise ValueError("The selected offset/limit window contains no items.")

    fingerprint = input_fingerprint(sources)
    expected_header = checkpoint_header(
        fingerprint=fingerprint, model=args.model, input_path=input_path
    )
    completed: dict[str, dict[str, Any]] = {}
    failures: dict[str, dict[str, Any]] = {}
    if args.resume and not args.overwrite:
        completed, failures = load_checkpoint(checkpoint_path, expected_header)
    selected_keys = {item.record_key for item in selected}
    completed = {key: value for key, value in completed.items() if key in selected_keys}
    failures = {key: value for key, value in failures.items() if key in selected_keys}
    pending = [item for item in selected if item.record_key not in completed]

    rate_plan = build_rate_plan(args, selected)
    estimated_minutes = max(0, len(pending) - 1) * rate_plan.interval_seconds / 60.0
    print(f"Loaded {len(all_items)} items from {len(sources)} JSON files.")
    print(
        f"Selected {len(selected)} items; {len(completed)} already completed; "
        f"{len(pending)} pending."
    )
    print(
        "Rate plan: "
        f"tier={args.rate_tier}, effective={rate_plan.effective_requests_per_minute} "
        f"request starts/minute, interval={rate_plan.interval_seconds:.2f}s, "
        f"headroom={rate_plan.headroom:.0%}."
    )
    print(
        f"Worst-case request budgets: estimated input={rate_plan.max_estimated_input_tokens} "
        f"tokens, maximum output={rate_plan.max_output_tokens} tokens."
    )
    print(
        f"Minimum pacing time for pending items: about {estimated_minutes:.1f} minutes."
    )
    print(f"Output: {output_path}")
    print(f"Checkpoint: {checkpoint_path}")
    if args.dry_run:
        print("Dry run complete; no API requests or files were written.")
        return

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if not checkpoint_path.exists():
        append_checkpoint(checkpoint_path, expected_header)

    if pending:
        # Internal retries are disabled: every retry must pass through our global
        # limiter so hidden client retries cannot cause a request burst.
        llm = resolve_llm(args.model, max_retries=0, max_tokens=args.max_output_tokens)
        limiter = StartRateLimiter(rate_plan.interval_seconds)
        semaphore = asyncio.Semaphore(args.concurrency)
        processed_this_run = 0

        async def guarded(item: DatasetItem) -> tuple[str, dict[str, Any]]:
            async with semaphore:
                return await process_item(
                    item=item,
                    llm=llm,
                    limiter=limiter,
                    args=args,
                    checkpoint_path=checkpoint_path,
                )

        chunk_size = args.batch_size or len(pending)
        for start in range(0, len(pending), chunk_size):
            chunk = pending[start : start + chunk_size]
            for status, event in await asyncio.gather(
                *(guarded(item) for item in chunk)
            ):
                key = event["record_key"]
                if status == "completed":
                    completed[key] = event["item"]
                    failures.pop(key, None)
                else:
                    failures[key] = event
                processed_this_run += 1
                if (
                    processed_this_run % args.progress_every == 0
                    or processed_this_run == len(pending)
                ):
                    print(
                        f"Progress: {processed_this_run}/{len(pending)} processed this run; "
                        f"{len(completed)}/{len(selected)} completed overall."
                    )
            if start + chunk_size < len(pending) and args.delay > 0:
                await asyncio.sleep(args.delay)

    write_final_output(
        output_path=output_path,
        input_path=input_path,
        sources=sources,
        fingerprint=fingerprint,
        model=args.model,
        rate_tier=args.rate_tier,
        rate_plan=rate_plan,
        selected=selected,
        completed=completed,
        failures=failures,
    )
    missing = len(selected) - len(completed)
    if missing:
        print(
            f"Finished with {missing} failed item(s). Re-run the command to retry them.",
            file=sys.stderr,
        )
    else:
        print(f"Successfully decomposed all {len(selected)} selected items.")
    print(f"Saved aggregate JSON to: {output_path}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print(
            "Interrupted. Completed items remain in the checkpoint for --resume.",
            file=sys.stderr,
        )
        raise SystemExit(130)
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
