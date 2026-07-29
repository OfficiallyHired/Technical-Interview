#!/usr/bin/env python3
"""Run evaluation on the test dataset with pre-decomposed claims and mock spoken answers.

Usage:
    python tests/test_dataset.py
    python tests/test_dataset.py --delay 5
    python tests/test_dataset.py --model gemini-2.0-flash
"""

import asyncio
import json
import sys
import time
from pathlib import Path

# Ensure src is in python path when running test_dataset.py directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eval_engine import ModelName, run_evaluation

# -- Dataset loading ----------------------------------------------------------

def load_test_dataset(path: Path) -> list[dict]:
    """Load the test dataset JSON file."""
    if not path.exists():
        raise FileNotFoundError(f"Test dataset not found: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# -- Pretty printing ----------------------------------------------------------

def print_report(item: dict, report, item_idx: int, total: int, elapsed: float) -> None:
    """Pretty-print a single evaluation report to stdout."""
    case_title = f" - {item['case_name']}" if "case_name" in item else ""
    hdr = f"  [{item_idx}/{total}] {item['id']}{case_title}: {item['question'][:70]}"
    print(f"\n{'=' * 80}")
    print(hdr)
    print(f"{'=' * 80}")
    if "target_criteria" in item:
        print(f"  Target Case  : {item['target_criteria']}")
    print(f"  Ground truth : {item['ground_truth'][:90]}...")
    print(f"  Mock answer  : {item['mock_answer'][:90]}...")
    print(f"  Claims used  : {len(item.get('claims', []))} (precomputed)")
    print(f"  Time elapsed : {elapsed:.2f}s")
    print()

    for criterion, result in report.results.items():
        score_bar = "#" * int(result.score) + "." * (5 - int(result.score))
        print(f"  {criterion:<15} [{score_bar}]  {result.score:.2f}/5.00")
        # Truncate reasoning for console readability
        reasoning_lines = result.reasoning.strip().split("\n")
        for line in reasoning_lines[:3]:
            print(f"    > {line.strip()[:100]}")
        if len(reasoning_lines) > 3:
            print(f"    > ... ({len(reasoning_lines) - 3} more lines)")
        print()

    print(f"  {'-' * 40}")
    print(f"  Overall score: {report.overall():.2f}/5.00")


def print_summary(reports: list, total_time: float) -> None:
    """Print aggregate summary across all evaluated items."""
    print(f"\n{'=' * 80}")
    print(f"  SUMMARY -- {len(reports)} items evaluated in {total_time:.2f}s")
    print(f"{'=' * 80}\n")

    # Collect per-criterion averages
    criteria: dict[str, list[float]] = {}
    overalls: list[float] = []
    for _item, report in reports:
        overalls.append(report.overall())
        for criterion, result in report.results.items():
            criteria.setdefault(criterion, []).append(result.score)

    print(f"  {'Criterion':<15} {'Avg':>6}  {'Min':>6}  {'Max':>6}")
    print(f"  {'-' * 40}")
    for name, scores in criteria.items():
        avg = sum(scores) / len(scores)
        print(f"  {name:<15} {avg:>6.2f}  {min(scores):>6.2f}  {max(scores):>6.2f}")

    avg_overall = sum(overalls) / len(overalls) if overalls else 0
    print(f"  {'-' * 40}")
    print(f"  {'OVERALL':<15} {avg_overall:>6.2f}  {min(overalls):>6.2f}  {max(overalls):>6.2f}")
    print(f"\n  Avg time per item: {total_time / len(reports):.2f}s")
    print(f"{'=' * 80}\n")


# -- Main --------------------------------------------------------------------

async def evaluate_with_retry(item: dict, model: str = "gemini-2.0-flash", max_retries: int = 3) -> object:
    """Run evaluation for a single item with retry on rate limit errors."""
    for attempt in range(1, max_retries + 1):
        try:
            report = await run_evaluation(
                question=item["question"],
                ground_truth=item["ground_truth"],
                answer=item["mock_answer"],
                llm=model,
                precomputed_claims=item.get("claims"),
            )
            return report
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                import re
                wait_time = 60 * attempt
                match = re.search(r"retry in (\d+(?:\.\d+)?)", error_msg.lower())
                if match:
                    wait_time = max(float(match.group(1)) + 5, wait_time)

                print(
                    f"  [RATE LIMITED] Attempt {attempt}/{max_retries}. "
                    f"Waiting {wait_time:.0f}s before retry..."
                )
                await asyncio.sleep(wait_time)
            else:
                raise
    raise RuntimeError(f"Failed after {max_retries} retries for item {item['id']}")


async def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run eval on test dataset with pre-decomposed claims.")
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "data" / "test_dataset.json"),
        help="Path to test dataset JSON.",
    )
    parser.add_argument(
        "--id",
        "-i",
        type=str,
        default=None,
        help="Run evaluation for a specific item ID only (e.g., q1, q2, q3).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Delay in seconds between evaluating each item (helps with rate limits).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Max retries per item on rate limit errors (default: 3).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-2.0-flash",
        help="LLM model name to use for all evaluation steps (default: gemini-2.0-flash).",
    )
    args = parser.parse_args()

    print(f"  Dataset : {args.dataset}")
    print(f"  Model   : {args.model}")
    if args.id:
        print(f"  Filter  : Item ID '{args.id}'")
    if args.delay > 0:
        print(f"  Delay   : {args.delay}s between items")
    print()

    dataset = load_test_dataset(Path(args.dataset))

    if args.id:
        filtered = [item for item in dataset if item["id"].lower() == args.id.lower()]
        if not filtered:
            print(f"  ERROR: No item found matching ID '{args.id}'. Available IDs: {[x['id'] for x in dataset]}")
            return
        dataset = filtered

    print(f"  Loaded {len(dataset)} items to evaluate\n")

    reports: list[tuple[dict, object]] = []
    total_start = time.perf_counter()

    for idx, item in enumerate(dataset, 1):
        print(f"  --- Evaluating [{idx}/{len(dataset)}] {item['id']}: {item['question'][:60]} ---")

        # Add delay between items (not before the first one)
        if idx > 1 and args.delay > 0:
            print(f"  Waiting {args.delay:.1f}s before next evaluation...")
            await asyncio.sleep(args.delay)

        item_start = time.perf_counter()
        try:
            report = await evaluate_with_retry(item, model=args.model, max_retries=args.max_retries)
            item_elapsed = time.perf_counter() - item_start
            reports.append((item, report))
            print_report(item, report, idx, len(dataset), item_elapsed)
        except Exception as e:
            item_elapsed = time.perf_counter() - item_start
            print(
                f"  FAILED [{idx}/{len(dataset)}] {item['id']} "
                f"after {item_elapsed:.2f}s: {e}"
            )

    total_elapsed = time.perf_counter() - total_start

    if reports:
        print_summary(reports, total_elapsed)
    else:
        print("\n  ERROR: No items were successfully evaluated.\n")

    print(f"  Total time: {total_elapsed:.2f}s")


if __name__ == "__main__":
    asyncio.run(main())
