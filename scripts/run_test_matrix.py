from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from corpus import is_cv

from core import (
    CandidateProfile,
    EmbeddingError,
    LLMGatewayError,
    build_chat_model,
    build_embeddings,
    get_settings,
)
from knowledge import load_ontology
from parsing.CV.extractors import ExtractionError
from parsing.pipeline import build_candidate_profile

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "data" / "test_samples"

PDF_DIR = REPO_ROOT / "data" / "generated_cvs"
REAL_DIR = REPO_ROOT / "data" / "real_world_cvs"
JD_DIR = REPO_ROOT / "data" / "jd_samples"

# The three graded pairs keep their short keys: the expected/*.yaml fixtures are named
# after them, so renaming these silently detaches the whole validation harness.
GRADED_CVS = {
    "full": PDF_DIR / "rania_khoury_ml_platform.pdf",
    "half": PDF_DIR / "tarek_mansour_mobile_ml.pdf",
    "none": PDF_DIR / "nadia_haddad_pastry_chef.pdf",
}
GRADED_JDS = {
    "full": JD_DIR / "staff_ml_platform_engineer.txt",
    "half": JD_DIR / "ml_mobile_product_engineer.txt",
    "none": JD_DIR / "executive_pastry_chef.txt",
}


def _discover(directory: Path, suffix: str, prefix: str = "") -> dict[str, Path]:
    """Every document in a directory, keyed by stem, minus the graded ones.

    Discovered rather than listed so dropping a new CV into data/real_world_cvs/
    puts it in the matrix without editing this file. `prefix` keeps the
    real-world stems ('1', '2', ...) from colliding with anything else and keeps
    the printed pair names readable.
    """
    graded = {p.name for p in (*GRADED_CVS.values(), *GRADED_JDS.values())}
    return {
        f"{prefix}{path.stem}": path
        for path in sorted(directory.glob(f"*{suffix}"))
        if path.name not in graded and is_cv(path)
    }


# Everything else in the corpus. The generated CVs the graded set does not use, the
# eight usable real-world CVs, and the two extra JDs -- so `--all` means the whole
# of data/, 14 CVs x 5 JDs = 70 pairs, not a hand-maintained subset that goes stale.
EXTRA_CVS = {
    **_discover(PDF_DIR, ".pdf"),
    **(_discover(REAL_DIR, ".pdf", prefix="real") if REAL_DIR.is_dir() else {}),
}
EXTRA_JDS = _discover(JD_DIR, ".txt")
CVS = {**GRADED_CVS, **EXTRA_CVS}
JDS = {**GRADED_JDS, **EXTRA_JDS}


def summarise(profile: CandidateProfile, seconds: float) -> dict:
    alignment = profile.alignment
    by_status: dict[str, int] = {}
    by_kind: dict[str, int] = {}
    for match in alignment.matches:
        by_status[match.status.value] = by_status.get(match.status.value, 0) + 1
        kind = match.provenance.kind.value
        by_kind[kind] = by_kind.get(kind, 0) + 1
    return {
        "elapsed_seconds": round(seconds, 2),
        "role_title": profile.jd_requirements.role_title,
        "overall_score": (
            None
            if alignment.overall_score is None
            else round(alignment.overall_score, 1)
        ),
        "scope_note": alignment.scope_note,
        "must_have_coverage": round(alignment.must_have_coverage, 3),
        "nice_to_have_coverage": round(alignment.nice_to_have_coverage, 3),
        "ontology_coverage": round(alignment.ontology_coverage, 3),
        "seniority_note": alignment.seniority_note,
        "requirements": len(alignment.matches),
        "cv_skills": len(profile.cv_analysis.skills),
        "status_counts": by_status,
        "evidence_kind_counts": by_kind,
        "rows": [
            {
                "topic": match.requirement.topic or match.requirement.text,
                "must_have": match.requirement.must_have,
                "status": match.status.value,
                "evidence": match.provenance.explanation,
            }
            for match in alignment.matches
        ],
        "screening": {
            "outcome": profile.screening.outcome.value,
            "reason": profile.screening.reason,
            "unmet_must_haves": profile.screening.unmet_must_haves,
        },
        "interview_focus_topics": [
            {
                "topic": topic.topic,
                "priority": topic.priority,
                "source": topic.source.value,
                "node_id": topic.node_id,
            }
            for topic in profile.interview_focus_topics
        ],
    }


def run_pair(
    cv_key: str,
    jd_key: str,
    cv_path: Path,
    jd_path: Path,
    settings,
    chat_model,
    embeddings,
) -> dict:
    started = time.perf_counter()
    profile = build_candidate_profile(
        cv_path, jd_path.read_text(encoding="utf-8"), settings, chat_model, embeddings
    )
    elapsed = time.perf_counter() - started

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{cv_key}_cv__{jd_key}_jd.json").write_text(
        profile.model_dump_json(indent=2), encoding="utf-8"
    )
    return summarise(profile, elapsed)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run every CV x JD pair through the pipeline and record the results."
    )
    parser.add_argument("--cv", choices=[*CVS, "all"], default="all")
    parser.add_argument("--jd", choices=[*JDS, "all"], default="all")
    parser.add_argument(
        "--all",
        action="store_true",
        help="every CV against every JD (%d pairs). Without it, 'all' means the %d "
        "graded pairs the expected/*.yaml fixtures cover."
        % (len(CVS) * len(JDS), len(GRADED_CVS) * len(GRADED_JDS)),
    )
    parser.add_argument(
        "--cv-file",
        type=Path,
        help="score an arbitrary CV (.pdf or .docx) instead of the built-in samples; "
        "results are keyed by its filename",
    )
    parser.add_argument(
        "--jd-file",
        type=Path,
        help="score against an arbitrary JD (.txt) instead of the built-in samples",
    )
    args = parser.parse_args()

    cvs = {args.cv_file.stem: args.cv_file} if args.cv_file else dict(CVS)
    jds = {args.jd_file.stem: args.jd_file} if args.jd_file else dict(JDS)
    missing = [str(p) for p in (*cvs.values(), *jds.values()) if not p.exists()]
    if missing:
        print("missing sample files:\n  " + "\n  ".join(missing))
        return 1

    settings = get_settings()
    graph = load_ontology(tuple(settings.ontology_packs))
    print(f"ontology: {len(graph)} nodes, {len(graph.edges)} edges")
    print(f"llm: {settings.llm_model} @ {settings.llm_base_url}")
    print(f"embeddings: {settings.embedding_model} @ {settings.embedding_base_url}\n")

    chat_model = build_chat_model(settings)
    embeddings = build_embeddings(settings)

    if args.cv_file:
        cv_keys = list(cvs)
    elif args.cv != "all":
        cv_keys = [args.cv]
    else:
        cv_keys = list(cvs) if args.all else list(GRADED_CVS)
    if args.jd_file:
        jd_keys = list(jds)
    elif args.jd != "all":
        jd_keys = [args.jd]
    else:
        jd_keys = list(jds) if args.all else list(GRADED_JDS)

    skipped = (set(cvs) - set(cv_keys), set(jds) - set(jd_keys))
    if skipped[0] or skipped[1]:
        print(
            f"running {len(cv_keys)}x{len(jd_keys)} pairs; "
            f"skipping CVs {sorted(skipped[0]) or '-'} and JDs {sorted(skipped[1]) or '-'} "
            f"(pass --all for every pair)\n"
        )

    results: dict[str, dict] = {}
    failures = 0
    for cv_key in cv_keys:
        for jd_key in jd_keys:
            pair = f"{cv_key}_cv__{jd_key}_jd"
            print(f"-> {pair} ...", flush=True)
            try:
                results[pair] = run_pair(
                    cv_key,
                    jd_key,
                    cvs[cv_key],
                    jds[jd_key],
                    settings,
                    chat_model,
                    embeddings,
                )
            except (
                EmbeddingError,
                ExtractionError,
                LLMGatewayError,
                ValueError,
            ) as exc:
                failures += 1
                results[pair] = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"   FAILED: {exc}")
                continue
            row = results[pair]
            score = row["overall_score"]
            print(
                f"   score={'  n/a' if score is None else f'{score:>5.1f}'}"
                f"  must_have={row['must_have_coverage']:.0%}"
                f"  ontology={row['ontology_coverage']:.0%}"
                f"  rows={row['requirements']}"
                f"  {row['elapsed_seconds']}s"
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "matrix_summary.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    print(f"\n{'':<12}" + "".join(f"{k + ' JD':>16}" for k in jd_keys))
    for cv_key in cv_keys:
        cells = []
        for jd_key in jd_keys:
            row = results[f"{cv_key}_cv__{jd_key}_jd"]
            if "error" in row:
                cells.append("ERROR".rjust(16))
                continue
            score = row["overall_score"]
            shown = "out of scope" if score is None else f"{score:.0f}"
            cells.append(f"{shown} / {row['ontology_coverage']:.0%}".rjust(16))
        cells_text = "".join(cells)
        print(f"{cv_key + ' CV':<12}{cells_text}")
    print("\ncells are overall_score / ontology_coverage")
    print(f"written to {OUT_DIR}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
