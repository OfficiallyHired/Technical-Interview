#!/usr/bin/env python3
"""Generate candidate profiles from CVs and build a validated encoder_cases.json.

Two steps:

1. Build one CandidateProfile per CV (from data/generated_cvs and
   data/real_world_cvs) against a single job description, saving them as
   sequentially numbered 1.json .. N.json under data/retrieval/profiles/.
   Existing profile files are reused, so a re-run pays no model cost for a CV
   already processed -- delete a file to rebuild it.

2. Turn those profiles into data/retrieval/encoder_cases.json, one
   EvaluationCase per interview focus topic, split into dev/test with no
   profile leakage and the frozen 40/60 profile ratio that
   EncoderCases.validate_design enforces.

    uv run python scripts/prepare_retrieval_data.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

from pydantic import ValidationError

from core import CandidateProfile, build_chat_model, build_embeddings, get_settings
from parsing.pipeline import build_candidate_profile
from retrieval.evaluation import EncoderCases, EvaluationCase

REPO_ROOT = Path(__file__).resolve().parents[1]
CV_DIRS = (REPO_ROOT / "data/generated_cvs", REPO_ROOT / "data/real_world_cvs")
JD_PATH = REPO_ROOT / "data/jd_samples/junior_ml_engineer.txt"
PROFILE_DIR = REPO_ROOT / "data/retrieval/profiles"
CASES_PATH = REPO_ROOT / "data/retrieval/encoder_cases.json"
CV_SUFFIXES = {".pdf", ".docx", ".doc", ".txt", ".md"}
# Target near EncoderCases.validate_design's 60-case floor: fewer cases means far
# fewer pooled candidates to LLM-judge downstream. Raise to use more of each profile.
TARGET_CASES = 60


def discover_cvs() -> list[Path]:
    """CV files across both directories, ordered deterministically."""
    cvs: list[Path] = []
    for directory in CV_DIRS:
        if not directory.is_dir():
            print(f"warning: CV directory missing: {directory}")
            continue
        cvs.extend(
            sorted(
                path
                for path in directory.iterdir()
                if path.is_file() and path.suffix.lower() in CV_SUFFIXES
            )
        )
    return cvs


def generate_profiles(cvs: list[Path], jd_text: str) -> None:
    """Build (or reuse) a numbered profile JSON for every CV."""
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    settings = get_settings()
    chat_model = build_chat_model(settings)
    embeddings = build_embeddings(settings)
    for number, cv_path in enumerate(cvs, start=1):
        output = PROFILE_DIR / f"{number}.json"
        if output.exists():
            print(f"[{number}/{len(cvs)}] reuse {output.name} <- {cv_path.name}")
            continue
        try:
            profile = build_candidate_profile(
                cv_path, jd_text, settings, chat_model, embeddings
            )
        except Exception as exc:  # noqa: BLE001  # fault-isolate one bad CV from the run
            print(f"[{number}/{len(cvs)}] FAILED {cv_path.name}: {exc}")
            continue
        output.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
        print(
            f"[{number}/{len(cvs)}] wrote {output.name} "
            f"({len(profile.interview_focus_topics)} focus topics) <- {cv_path.name}"
        )


def load_profiles(count: int) -> list[tuple[str, CandidateProfile]]:
    """Load 1.json .. count.json that exist and carry at least one focus topic."""
    profiles: list[tuple[str, CandidateProfile]] = []
    for number in range(1, count + 1):
        path = PROFILE_DIR / f"{number}.json"
        if not path.exists():
            continue
        profile = CandidateProfile.model_validate_json(path.read_text(encoding="utf-8"))
        if profile.interview_focus_topics:
            profiles.append((str(number), profile))
    return profiles


def build_cases(profiles: list[tuple[str, CandidateProfile]]) -> list[EvaluationCase]:
    """One EvaluationCase per focus topic, split dev/test with no profile leakage.

    Caps focus topics per profile so the manifest lands near TARGET_CASES. With
    ~0.4N dev and ~0.6N test profiles, cap = ceil(TARGET_CASES / N) keeps both
    splits above their 20 dev / 30 test minimums while trimming the judge workload.
    """
    ordered = sorted(profiles, key=lambda item: int(item[0]))
    dev_profiles = round(len(ordered) * 0.40)
    cap = math.ceil(TARGET_CASES / len(ordered)) if ordered else 0
    cases: list[EvaluationCase] = []
    for index, (profile_id, profile) in enumerate(ordered):
        split = "dev" if index < dev_profiles else "test"
        profile_path = f"data/retrieval/profiles/{profile_id}.json"
        for position, topic in enumerate(profile.interview_focus_topics[:cap]):
            cases.append(
                EvaluationCase(
                    query_id=f"{profile_id}_q{position}",
                    profile_id=profile_id,
                    profile_path=profile_path,
                    focus_position=position,
                    split=split,
                    skill=topic.topic,
                )
            )
    return cases


def report_shortfall(profiles: int, cases: list[EvaluationCase]) -> list[str]:
    """Human-readable reasons the cases fall short of the schema's gates."""
    dev = sum(case.split == "dev" for case in cases)
    test = sum(case.split == "test" for case in cases)
    problems: list[str] = []
    if profiles < 12:
        problems.append(f"need >= 12 profiles with focus topics, have {profiles}")
    if len(cases) < 60:
        problems.append(f"need >= 60 total cases, have {len(cases)}")
    if dev < 20:
        problems.append(f"need >= 20 dev cases, have {dev}")
    if test < 30:
        problems.append(f"need >= 30 test cases, have {test}")
    return problems


def main() -> int:
    if not JD_PATH.exists():
        print(f"error: job description not found: {JD_PATH}")
        return 1
    jd_text = JD_PATH.read_text(encoding="utf-8")

    cvs = discover_cvs()
    if not cvs:
        print("error: no CVs found in", ", ".join(str(d) for d in CV_DIRS))
        return 1
    print(f"Step 1: building profiles for {len(cvs)} CVs against {JD_PATH.name}")
    generate_profiles(cvs, jd_text)

    print("Step 2: building encoder_cases.json")
    profiles = load_profiles(len(cvs))
    cases = build_cases(profiles)

    problems = report_shortfall(len(profiles), cases)
    if problems:
        print("WARNING: not enough data to build a valid encoder_cases.json:")
        for problem in problems:
            print(f"  - {problem}")
        print("Add more CVs (or richer ones with more focus topics) and re-run.")
        return 1

    try:
        encoder_cases = EncoderCases(cases=cases)
    except ValidationError as exc:
        print("WARNING: cases failed EncoderCases.validate_design; add more CVs:")
        print(exc)
        return 1

    CASES_PATH.parent.mkdir(parents=True, exist_ok=True)
    CASES_PATH.write_text(encoder_cases.model_dump_json(indent=2), encoding="utf-8")

    total = len(encoder_cases.cases)
    dev = sum(case.split == "dev" for case in encoder_cases.cases)
    print(
        f"Wrote {CASES_PATH} with {total} cases "
        f"from {len(profiles)} profiles ({dev} dev / {total - dev} test)."
    )
    assert total >= 60, f"expected >= 60 cases, wrote {total}"
    return 0


if __name__ == "__main__":
    sys.exit(main())
