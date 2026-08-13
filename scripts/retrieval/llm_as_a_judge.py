#!/usr/bin/env python3
"""LLM-as-a-Judge adjudication for the encoder judgment pool.

Turns a draft data/retrieval/encoder_judgments.json (candidates pooled but
ungraded) into an adjudicated one the benchmark can consume, by asking the LLM
gateway to grade every pooled candidate against its query:

  relevance (0-3), seniority_appropriate (bool), answer_usable (bool)

Integrity, not mocking:
  * Every candidate is graded by the model -- no random values.
  * A >= 20% sample of cases is graded a second, independent time; the measured
    weighted agreement between the two passes is recorded (weighted_agreement).
    First-pass grades stay the labels; the second pass exists to quantify how
    reliable the judge is, which is what EncoderJudgments.second_review_fraction
    and require_adjudicated() are there to guarantee.
  * Grading is cached per (query_id, question_id, pass) so a re-run resumes for
    free after an interruption or quota wall.

    uv run python scripts/retrieval/llm_as_a_judge.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

from core import (
    LLMGatewayError,
    Settings,
    build_chat_model,
    get_settings,
    structured_completion,
)
from retrieval.evaluation import EncoderJudgments
from retrieval.evaluation.schemas import JudgmentCandidate, JudgmentCase

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_JUDGMENTS = REPO_ROOT / "data/retrieval/encoder_judgments.json"
MIN_SECOND_REVIEW_FRACTION = 0.20

# Default to the local llama.cpp OpenAI-compatible server so the judge runs with no
# quota or per-call cost. Override with the --llm-* flags (e.g. to use hosted Gemini).
DEFAULT_LLM_PROVIDER = "openai"
DEFAULT_LLM_MODEL = "qwen2.5-7b-instruct"
DEFAULT_LLM_BASE_URL = "http://127.0.0.1:8080/v1"

JudgeFn = Callable[[JudgmentCase, JudgmentCandidate, int], "JudgmentVerdict"]

SYSTEM_PROMPT = (
    "You are a senior technical interviewer building a gold-standard relevance "
    "set for an interview-question retrieval benchmark. For one retrieval query "
    "(an interview focus topic at a target seniority) you judge a single "
    "candidate question and its reference answer. Judge only this pair; do not "
    "assume anything about other candidates. Grade strictly and consistently.\n\n"
    "relevance:\n"
    "  0 = Irrelevant: different subject from the query.\n"
    "  1 = Marginally relevant: adjacent topic or only tangentially related.\n"
    "  2 = Highly relevant: squarely on the query's topic.\n"
    "  3 = Perfect match: directly assesses exactly what the query asks, at the "
    "right depth.\n"
    "seniority_appropriate: is the question's difficulty right for the requested "
    "seniority (not trivial, not far beyond it)?\n"
    "answer_usable: is the reference answer technically accurate, complete enough, "
    "and usable as ground truth?"
)


class JudgmentVerdict(BaseModel):
    relevance: int = Field(
        ge=0,
        le=3,
        description="0: Irrelevant, 1: Marginally relevant, 2: Highly relevant, "
        "3: Perfect match to the query",
    )
    seniority_appropriate: bool = Field(
        description="Is the difficulty of this question appropriate for the "
        "requested seniority level?"
    )
    answer_usable: bool = Field(
        description="Is the provided answer technically accurate, complete, and "
        "usable as a ground-truth reference?"
    )


def build_user_content(case: JudgmentCase, candidate: JudgmentCandidate) -> str:
    return (
        f"Retrieval query: {case.query}\n"
        f"Query topic/domain: {case.domain}\n"
        f"Requested seniority: {case.seniority}\n\n"
        f"Candidate question:\n{candidate.question}\n\n"
        f"Reference answer:\n{candidate.answer}"
    )


class CachingJudge:
    """Grades a candidate via the LLM gateway, memoized to a JSON sidecar."""

    def __init__(
        self, cache_path: Path, settings: Settings, *, min_interval: float = 0.0
    ) -> None:
        self.cache_path = cache_path
        self.settings = settings
        self.min_interval = min_interval  # seconds between new calls (rate limit)
        self.chat_model = build_chat_model(settings)
        self._cache: dict[str, dict[str, object]] = {}
        if cache_path.exists():
            self._cache = json.loads(cache_path.read_text(encoding="utf-8"))
        self.calls = 0
        self._last_call = 0.0

    def _throttle(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def __call__(
        self, case: JudgmentCase, candidate: JudgmentCandidate, pass_index: int
    ) -> JudgmentVerdict:
        key = f"{case.query_id}|{candidate.question_id}|{pass_index}"
        cached = self._cache.get(key)
        if cached is not None:
            return JudgmentVerdict.model_validate(cached)
        self._throttle()
        verdict = structured_completion(
            system=SYSTEM_PROMPT,
            user_content=build_user_content(case, candidate),
            response_model=JudgmentVerdict,
            call_name=f"judge-{case.query_id}-{candidate.question_id}-p{pass_index}",
            settings=self.settings,
            chat_model=self.chat_model,
        )
        self.calls += 1
        self._cache[key] = verdict.model_dump()
        return verdict

    @property
    def cached_count(self) -> int:
        return len(self._cache)

    def flush(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.cache_path.with_name(
            f".{self.cache_path.name}.{os.getpid()}.tmp"
        )
        temporary.write_text(json.dumps(self._cache, indent=2), encoding="utf-8")
        os.replace(temporary, self.cache_path)


def apply_verdict(candidate: JudgmentCandidate, verdict: JudgmentVerdict) -> None:
    candidate.relevance = verdict.relevance
    candidate.seniority_appropriate = verdict.seniority_appropriate
    candidate.answer_usable = verdict.answer_usable


def verdict_agreement(first: JudgmentVerdict, second: JudgmentVerdict) -> float:
    """Fraction of the three fields the two passes agree on, in [0, 1]."""
    matches = (
        (first.relevance == second.relevance)
        + (first.seniority_appropriate == second.seniority_appropriate)
        + (first.answer_usable == second.answer_usable)
    )
    return matches / 3


def second_review_cases(
    cases: list[JudgmentCase], fraction: float, seed: int
) -> set[int]:
    """Deterministic case indices to re-grade; at least `fraction` of all cases."""
    count = min(len(cases), max(1, math.ceil(fraction * len(cases))))
    indices = list(range(len(cases)))
    random.Random(seed).shuffle(indices)
    return set(indices[:count])


def adjudicate(
    judgments: EncoderJudgments,
    judge: JudgeFn,
    *,
    second_review_fraction: float,
    on_case: Callable[[int, JudgmentCase], None] | None = None,
) -> EncoderJudgments:
    """Fill every candidate grade (pass 1) and measure agreement on a sample."""
    review = second_review_cases(
        judgments.cases, second_review_fraction, judgments.shuffle_seed
    )
    agreements: list[float] = []
    for index, case in enumerate(judgments.cases):
        for candidate in case.candidates:
            first = judge(case, candidate, 1)
            apply_verdict(candidate, first)
            if index in review:
                second = judge(case, candidate, 2)
                agreements.append(verdict_agreement(first, second))
        if on_case is not None:
            on_case(index, case)

    judgments.status = "adjudicated"
    judgments.second_review_fraction = len(review) / len(judgments.cases)
    judgments.weighted_agreement = (
        sum(agreements) / len(agreements) if agreements else None
    )
    return judgments


def atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_JUDGMENTS)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Where to write the adjudicated file (defaults to --input, in place).",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="Verdict cache sidecar (defaults to <input>.judge_cache.json).",
    )
    parser.add_argument(
        "--second-review-fraction",
        type=float,
        default=MIN_SECOND_REVIEW_FRACTION,
        help="Fraction of cases graded a second time to measure agreement.",
    )
    parser.add_argument(
        "--requests-per-minute",
        type=float,
        default=0.0,
        help="Client-side throttle to stay under a provider quota (0 disables, the "
        "default for the local server). Set e.g. 10 when pointing at Gemini free tier.",
    )
    parser.add_argument(
        "--llm-provider",
        default=DEFAULT_LLM_PROVIDER,
        help="Gateway provider: 'openai' for the local llama.cpp server (default), "
        "'google_genai' for hosted Gemini.",
    )
    parser.add_argument(
        "--llm-model",
        default=DEFAULT_LLM_MODEL,
        help="Model id the server advertises (llama.cpp ignores it and serves the "
        "loaded model; check GET <base-url>/models).",
    )
    parser.add_argument(
        "--llm-base-url",
        default=DEFAULT_LLM_BASE_URL,
        help="Base URL of the OpenAI-compatible server (used when provider is 'openai').",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.second_review_fraction < MIN_SECOND_REVIEW_FRACTION:
        print(
            f"error: --second-review-fraction must be >= {MIN_SECOND_REVIEW_FRACTION} "
            "for the file to pass require_adjudicated()"
        )
        return 1
    if not args.input.exists():
        print(f"error: judgments not found: {args.input}")
        return 1
    output = args.output or args.input
    cache_path = args.cache or args.input.with_suffix(".judge_cache.json")

    judgments = EncoderJudgments.model_validate_json(
        args.input.read_text(encoding="utf-8")
    )
    total_candidates = sum(len(case.candidates) for case in judgments.cases)
    print(
        f"Judging {total_candidates} candidates across {len(judgments.cases)} cases "
        f"(second review >= {args.second_review_fraction:.0%} of cases)."
    )

    settings = get_settings().model_copy(
        update={
            "llm_provider": args.llm_provider,
            "llm_model": args.llm_model,
            "llm_base_url": args.llm_base_url,
        }
    )
    endpoint = args.llm_base_url if args.llm_provider == "openai" else "hosted"
    print(f"Judge model: {args.llm_model} via {args.llm_provider} ({endpoint})")
    min_interval = 60.0 / args.requests_per_minute if args.requests_per_minute else 0.0
    judge = CachingJudge(cache_path, settings, min_interval=min_interval)

    def progress(index: int, case: JudgmentCase) -> None:
        judge.flush()  # checkpoint after every case so a crash never loses grades
        print(
            f"[{index + 1}/{len(judgments.cases)}] {case.query_id}: "
            f"{len(case.candidates)} candidates (LLM calls so far: {judge.calls})"
        )

    try:
        adjudicate(
            judgments,
            judge,
            second_review_fraction=args.second_review_fraction,
            on_case=progress,
        )
    except (LLMGatewayError, KeyboardInterrupt) as exc:
        judge.flush()  # persist every grade earned so far; re-run resumes from here
        reason = (
            "interrupted"
            if isinstance(exc, KeyboardInterrupt)
            else f"quota/gateway wall: {exc}"
        )
        print(
            f"\nStopped ({reason}).\n"
            f"Progress saved to {cache_path} ({judge.cached_count} verdicts cached). "
            "Re-run the same command to resume from the cache."
        )
        return 1
    judge.flush()

    try:
        judgments.require_adjudicated()
    except Exception as exc:  # noqa: BLE001  # surface the integrity failure plainly
        print(f"error: adjudicated file failed its own integrity gate: {exc}")
        return 1

    atomic_write_json(output, judgments.model_dump(mode="json"))
    agreement = judgments.weighted_agreement
    print(
        f"Wrote {output}: status={judgments.status}, "
        f"second_review_fraction={judgments.second_review_fraction:.2f}, "
        f"weighted_agreement="
        f"{'n/a' if agreement is None else f'{agreement:.3f}'}, "
        f"new LLM calls={judge.calls}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
