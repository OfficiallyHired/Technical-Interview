"""Full end-to-end interview simulation over stored candidate profiles.

Wires the last two phases together for every profile in data/retrieval/profiles/:

    profile.json --> retrieval (fetch questions) --> dialogue (interview + policy)
                 --> evaluation (score each answer) --> data/reports/full_simulations/{n}.json

The "candidate" is simulated deterministically: for each question we either answer
with the full reference (should satisfy the policy and move on) or with only the
first half of it -- withholding the rest so that, when the deterministic policy asks
a follow-up for the missing facts, we deliver the withheld half. That exercises the
follow-up FSM without any randomness.

The scoring and dialogue gateways share the evaluation model. Candidate feedback uses
an independently configurable Inception model and the INCEPTION_API_KEY environment
variable; when both model names match, the resolved model instance is reused.

Feedback is generated in one batch after the interview finishes rather than turn by
turn: a turn is a single request in the stateless protocol, so a background task
started mid-interview could not survive to the next one.

Run:  python scripts/simulate_interviews.py              # all profiles, len(topics)*2 questions each
      python scripts/simulate_interviews.py --only 1,2   # just a couple
      python scripts/simulate_interviews.py --eval-model mercury-2 --limit-questions 6
      python scripts/simulate_interviews.py --feedback-model mercury-2 --only 1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from core.schemas.dialogue import InterviewQuestion

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:  # allow `python scripts/simulate_interviews.py` standalone
    sys.path.insert(0, str(SRC))

import core.llm as core_llm
from core import CandidateProfile
from core.config import RetrievalSettings
from core.llm import resolve_llm
from core.schemas.retrieval import RetrievedQuestion
from dialogue.orchestrator import Interviewer, attach_feedback
from retrieval.runtime import RetrievalRuntime

PROFILES_DIR = ROOT / "data" / "retrieval" / "profiles"
OUT_DIR = ROOT / "data" / "full_simulations"
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def split_half(text: str) -> tuple[str, str]:
    """Sentence-aware halving so each half stays coherent (never a mid-sentence cut)."""
    sentences = [s for s in _SENTENCE_SPLIT.split(text.strip()) if s]
    if len(sentences) <= 1:
        return text.strip(), ""
    mid = (len(sentences) + 1) // 2  # first half gets the extra sentence on odds
    return " ".join(sentences[:mid]), " ".join(sentences[mid:])


def to_interview_questions(
    retrieved: Sequence[RetrievedQuestion],
) -> list[InterviewQuestion]:
    """Narrow the retrieval payload to what the interview reads.

    Order is preserved deliberately: the full-vs-half strategy is keyed on the question
    index, so reordering here would silently change which questions get a half answer
    and break comparability with the stored runs.
    """
    return [
        InterviewQuestion(
            id=q.id,
            text=q.question,
            ground_truth=q.answer,
            node_id=q.primary_topic or None,
        )
        for q in retrieved
    ]


def question_overall(evaluation: dict) -> float:
    scores = [s.score for s in evaluation.values()]
    return sum(scores) / len(scores) if scores else 0.0


async def run_interview(
    n: int,
    profile: CandidateProfile,
    questions: Sequence[InterviewQuestion],
    eval_llm,
    feedback_llm,
) -> dict:
    """Drive one interview to completion and return its transcript + strategy log."""
    interviewer = Interviewer(
        questions,
        profile=profile,
        eval_model=eval_llm,
        feedback_model=feedback_llm,
    )
    welcome = await asyncio.to_thread(interviewer.welcome)

    withheld: dict[int, str] = {}
    strategies: dict[int, str] = {}
    guard, guard_max = 0, len(questions) * 6 + 5

    while not interviewer.state.finished:
        guard += 1
        if (
            guard > guard_max
        ):  # policy caps follow-ups at 2/question; this is a hard stop
            break
        qi = interviewer.state.current_question_index
        if interviewer.state.pending_follow_up is None:
            # Fresh main question: deterministic full-vs-half choice (reproducible, no RNG).
            strat = "full" if (n + qi) % 2 == 0 else "half"
            strategies[qi] = strat
            gt = questions[qi].ground_truth
            if strat == "full":
                answer = gt
            else:
                answer, withheld[qi] = split_half(gt)
        else:
            # Answering a follow-up: hand over the half we held back (once), else a filler.
            answer = (
                withheld.pop(qi, "") or "That covers what I can recall on this one."
            )
        await interviewer.submit_answer(answer)

    transcript = interviewer.transcript
    # Feedback is no longer produced turn by turn -- the orchestrator batches it once the
    # interview ends -- so the records carry placeholders until this call replaces them.
    await attach_feedback(transcript, feedback_llm)
    per_q = [round(question_overall(r.evaluation), 3) for r in transcript]
    return {
        "welcome": welcome,
        "closing": interviewer.closing,
        "answer_strategies": {str(k): v for k, v in sorted(strategies.items())},
        "overall": round(sum(per_q) / len(per_q), 3) if per_q else 0.0,
        "per_question_overall": per_q,
        "transcript": [r.model_dump(mode="json") for r in transcript],
    }


async def simulate_profile(
    n: int,
    path: Path,
    runtime: RetrievalRuntime,
    eval_llm,
    feedback_llm,
    eval_model_name: str,
    feedback_model_name: str,
    cap: int,
) -> dict:
    profile = CandidateProfile.model_validate_json(path.read_text(encoding="utf-8"))
    n_topics = len(profile.interview_focus_topics)
    requested = n_topics * 2 if cap <= 0 else min(cap, n_topics * 2)
    requested = min(max(requested, 1), runtime.settings.max_limit)

    result = runtime.retrieve(profile, limit=requested)
    questions = to_interview_questions(result.questions)

    envelope: dict = {
        "profile": n,
        "source_file": path.name,
        "role": profile.jd_requirements.role_title,
        "seniority_level": getattr(
            profile.jd_requirements.seniority_level, "value", None
        ),
        "seniority_signal": getattr(
            profile.cv_analysis.seniority_signal, "value", None
        ),
        "years_of_experience": profile.cv_analysis.years_of_experience,
        "screening": profile.screening.outcome.value,
        "num_focus_topics": n_topics,
        "questions_requested": requested,
        "questions_retrieved": len(questions),
        "covered_focus_topics": result.covered_focus_topics,
        "uncovered_focus_topics": result.uncovered_focus_topics,
        "eval_model": eval_model_name,
        "feedback_model": feedback_model_name,
        "generated_at": datetime.now(UTC).isoformat(),
    }

    if not questions:
        envelope["note"] = "no questions retrieved for this profile; interview skipped"
        return envelope

    envelope.update(
        await run_interview(n, profile, questions, eval_llm, feedback_llm)
    )
    return envelope


def parse_only(raw: str | None, available: list[int]) -> list[int]:
    if not raw:
        return available
    want = {int(x) for x in raw.split(",") if x.strip()}
    return [i for i in available if i in want]


async def run_batch(
    numbers: list[int],
    args: argparse.Namespace,
    runtime: RetrievalRuntime,
    eval_llm,
    feedback_llm,
) -> None:
    """Drive every profile inside one event loop, writing each report as it lands."""
    for n in numbers:
        path = args.profiles_dir / f"{n}.json"
        t0 = time.perf_counter()
        try:
            envelope = await simulate_profile(
                n,
                path,
                runtime,
                eval_llm,
                feedback_llm,
                args.eval_model,
                args.feedback_model,
                args.limit_questions,
            )
        except Exception as exc:  # isolate: one bad profile must not sink the batch  # noqa: BLE001
            envelope = {
                "profile": n,
                "source_file": path.name,
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(
                f"  profile {n:>2}  ERROR: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
        (args.out_dir / f"{n}.json").write_text(
            json.dumps(envelope, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        dt = time.perf_counter() - t0
        q = envelope.get("questions_retrieved", "-")
        ov = envelope.get("overall", "-")
        print(
            f"  profile {n:>2}  questions={q}  overall={ov}  ({dt:.0f}s)  -> {n}.json"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-model",
        default="mercury-2",
        help="model for eval + dialogue persona/NLG (default: mercury-2)",
    )
    parser.add_argument(
        "--feedback-model",
        default="mercury-2",
        help="Inception model for candidate feedback (default: mercury-2)",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="comma-separated profile numbers, e.g. 1,2,5 (default: all)",
    )
    parser.add_argument(
        "--limit-questions",
        type=int,
        default=0,
        help="cap questions per profile (default 0 = len(focus_topics)*2)",
    )
    parser.add_argument("--profiles-dir", type=Path, default=PROFILES_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    numbers = sorted(int(p.stem) for p in args.profiles_dir.glob("*.json"))
    numbers = parse_only(args.only, numbers)
    if not numbers:
        print("No matching profiles.", file=sys.stderr)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # One resolved model drives BOTH gateways: eval engine (passed as eval_model) and the
    # dialogue persona/NLG, which otherwise builds from core settings (local server / gemini).
    eval_llm = resolve_llm(args.eval_model, temperature=0.0)
    feedback_llm = (
        eval_llm
        if args.feedback_model == args.eval_model
        else resolve_llm(args.feedback_model, temperature=0.0)
    )
    core_llm.build_chat_model = lambda settings=None: eval_llm

    print(
        f"Simulating {len(numbers)} profile(s) with eval-model={args.eval_model!r} "
        f"and feedback-model={args.feedback_model!r}\n"
    )
    settings = RetrievalSettings()
    started = time.perf_counter()
    with RetrievalRuntime(settings) as runtime:
        # One loop for the whole batch. A loop per profile closes underneath the async
        # HTTP/gRPC clients the model gateways cache at module level, so every profile
        # after the first would die with "Event loop is closed" regardless of its input.
        asyncio.run(run_batch(numbers, args, runtime, eval_llm, feedback_llm))

    print(f"\nDone in {time.perf_counter() - started:.0f}s. Reports in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
