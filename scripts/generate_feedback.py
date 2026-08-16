"""Add candidate-facing feedback to an existing full-simulation JSON report.

Example:
    python scripts/generate_feedback.py data/full_simulations/1.json
    python scripts/generate_feedback.py data/full_simulations/1.json -o data/feedback/1.json
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.llm import resolve_llm
from core.schemas.evaluation_models import EvaluationFeedback, EvaluationReport
from report.feedback import generate_feedback

DEFAULT_FEEDBACK_MODEL = "mercury-2"


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        type=Path,
        help="Full-simulation JSON containing a transcript array.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output path (default: <input_stem>_feedback.json beside the input).",
    )
    parser.add_argument(
        "--feedback-model",
        default=DEFAULT_FEEDBACK_MODEL,
        help=f"Inception feedback model (default: {DEFAULT_FEEDBACK_MODEL}).",
    )
    parser.add_argument(
        "--concurrency",
        type=_positive_int,
        default=1,
        help=(
            "Questions processed concurrently (default: 1). Each question already "
            "runs its three criterion calls in parallel."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output file. The input file is never overwritten.",
    )
    return parser.parse_args(argv)


def default_output_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}_feedback{input_path.suffix}")


def load_simulation(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError("Input JSON must be an object containing a transcript array.")
    transcript = payload.get("transcript")
    if not isinstance(transcript, list):
        raise TypeError("Input JSON must contain a 'transcript' array.")
    if not transcript:
        raise ValueError("The transcript array is empty; there is nothing to process.")
    return payload


def _report_from_record(record: Any, index: int) -> EvaluationReport:
    if not isinstance(record, dict):
        raise TypeError(f"transcript[{index}] must be a JSON object.")
    # "main_answer"/"final_scores" are the pre-rename names, still found in older
    # simulation dumps under data/.
    answer = (
        record.get("combined_answer")
        or record.get("answer")
        or record.get("main_answer")
    )
    try:
        return EvaluationReport.model_validate(
            {
                "question": record.get("question"),
                "ground_truth": record.get("ground_truth"),
                "answer": answer,
                "results": record.get("evaluation") or record.get("final_scores"),
            }
        )
    except ValidationError as exc:
        raise ValueError(
            f"transcript[{index}] does not match the expected simulation schema: {exc}"
        ) from exc


async def enrich_simulation(
    payload: dict[str, Any],
    llm: Any,
    *,
    concurrency: int = 1,
) -> dict[str, Any]:
    """Return a copy of a simulation payload with feedback on every transcript item."""
    transcript = payload.get("transcript")
    if not isinstance(transcript, list) or not transcript:
        raise ValueError("Input JSON must contain a non-empty 'transcript' array.")

    reports = [
        _report_from_record(record, index) for index, record in enumerate(transcript)
    ]
    enriched = copy.deepcopy(payload)
    semaphore = asyncio.Semaphore(concurrency)

    async def process(
        index: int, report: EvaluationReport
    ) -> tuple[int, EvaluationFeedback]:
        async with semaphore:
            feedback = await generate_feedback(report, llm)
            return index, feedback

    completed = await asyncio.gather(
        *(process(index, report) for index, report in enumerate(reports))
    )
    for index, feedback in completed:
        enriched["transcript"][index]["feedback"] = feedback.model_dump(mode="json")
    return enriched


def write_result(payload: dict[str, Any], path: Path, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Output file already exists: {path}. Pass --overwrite to replace it."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    input_path = args.input.resolve()
    output_path = (args.output or default_output_path(args.input)).resolve()
    if input_path == output_path:
        print(
            "Error: output must differ from input; the source file is preserved.",
            file=sys.stderr,
        )
        return 2
    if output_path.exists() and not args.overwrite:
        print(
            f"Error: output file already exists: {output_path}. "
            "Pass --overwrite to replace it.",
            file=sys.stderr,
        )
        return 1

    try:
        payload = load_simulation(input_path)
        llm = resolve_llm(args.feedback_model, temperature=0.0)
        enriched = asyncio.run(
            enrich_simulation(payload, llm, concurrency=args.concurrency)
        )
        enriched["feedback_model"] = args.feedback_model
        write_result(enriched, output_path, overwrite=args.overwrite)
    except (
        FileNotFoundError,
        FileExistsError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Generated feedback for {len(enriched['transcript'])} question(s).\n"
        f"Saved: {output_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
