from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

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

CVS = {
    "full": REPO_ROOT / "data" / "pdfs" / "rania_khoury_ml_platform.pdf",
    "half": REPO_ROOT / "data" / "pdfs" / "tarek_mansour_mobile_ml.pdf",
    "none": REPO_ROOT / "data" / "pdfs" / "nadia_haddad_pastry_chef.pdf",
}
JDS = {
    "full": REPO_ROOT / "data" / "jd_samples" / "staff_ml_platform_engineer.txt",
    "half": REPO_ROOT / "data" / "jd_samples" / "ml_mobile_product_engineer.txt",
    "none": REPO_ROOT / "data" / "jd_samples" / "executive_pastry_chef.txt",
}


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
        "overall_score": round(alignment.overall_score, 1),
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


def run_pair(cv_key: str, jd_key: str, settings, chat_model, embeddings) -> dict:
    cv_path, jd_path = CVS[cv_key], JDS[jd_key]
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
    args = parser.parse_args()

    missing = [str(p) for p in (*CVS.values(), *JDS.values()) if not p.exists()]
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

    cv_keys = list(CVS) if args.cv == "all" else [args.cv]
    jd_keys = list(JDS) if args.jd == "all" else [args.jd]

    results: dict[str, dict] = {}
    failures = 0
    for cv_key in cv_keys:
        for jd_key in jd_keys:
            pair = f"{cv_key}_cv__{jd_key}_jd"
            print(f"-> {pair} ...", flush=True)
            try:
                results[pair] = run_pair(
                    cv_key, jd_key, settings, chat_model, embeddings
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
            print(
                f"   score={row['overall_score']:>5.1f}"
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
            cells.append(
                "ERROR".rjust(16)
                if "error" in row
                else f"{row['overall_score']:.0f} / {row['ontology_coverage']:.0%}".rjust(
                    16
                )
            )
        cells_text = "".join(cells)
        print(f"{cv_key + ' CV':<12}{cells_text}")
    print("\ncells are overall_score / ontology_coverage")
    print(f"written to {OUT_DIR}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
