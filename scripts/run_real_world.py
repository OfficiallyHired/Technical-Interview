"""Run every approach over a folder of real CVs and record what each one says.

This is the unlabeled counterpart to evaluate.py. The synthetic set has ground truth and
asks "how right is each approach?"; a folder of real CVs has none, so this asks the
question that can be answered without labels: given the same job description, what score
and what per-requirement verdicts does each approach produce, and where do they disagree?
The judging is left to a written analysis (see data/reports/real_world_analysis.md).

It runs the full production front end -- PDF extraction with the multimodal fallback for
scans, then LLM CV analysis -- so it also doubles as an extraction stress test against
formatting the synthetic corpus never contained: scans, non-Latin scripts, dense or
sparse layouts.

Two properties make it safe to leave running:

Resumable. Each CV's extraction and analysis is cached to <stem>.cv.json, so a re-run
pays no model cost for a CV already processed. Delete that file (or pass --refresh) to
re-analyse.

Fault-isolated. Every approach is wrapped on its own. A quota wall -- most often the
embedding daily cap -- is recorded against that one approach and the run continues, so a
blocked embedding call never costs you the ontology and judge results for that CV.

Scored baselines (fuzzy, bm25, embedding) are pinned to the recall-parity thresholds
swept on the labeled synthetic set, the only principled cut points available when the
data itself cannot be swept. Those thresholds are recorded in the summary.

    uv run python scripts/run_real_world.py                       # full run, all approaches
    uv run python scripts/run_real_world.py --offline             # skip anything needing the network
    uv run python scripts/run_real_world.py --jd data/jd_samples/senior_nlp_engineer.txt
    uv run python scripts/run_real_world.py --approach ontology   # one approach only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from evaluate import sweep

from core import (
    CVAnalysis,
    EmbeddingError,
    JDRequirements,
    MatchStatus,
    Settings,
    build_chat_model,
    build_embeddings,
    get_settings,
)
from knowledge import load_ontology
from parsing.CV.cv_analyzer import analyze_cv
from parsing.CV.extractors import ExtractionError, extract_with_fallback
from parsing.JD.jd_analyzer import analyze_jd
from parsing.alignment.graph_alignment import compute_graph_alignment
from parsing.approaches import APPROACHES, NETWORKED
from parsing.approaches.base import ScoredApproach

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CV_DIR = REPO_ROOT / "data" / "real_world_cvs"
DEFAULT_JD = REPO_ROOT / "data" / "jd_samples" / "junior_ml_engineer.txt"
DEFAULT_OUT = REPO_ROOT / "data" / "reports" / "real_world"
EMBED_APPROACHES = frozenset({"embedding", "embedding_document"})


def status_counts(statuses: dict[str, MatchStatus]) -> dict[str, int]:
    counts = {status.value: 0 for status in MatchStatus}
    for status in statuses.values():
        counts[status.value] += 1
    return counts


def load_or_analyze(
    pdf: Path, out: Path, settings: Settings, chat, *, refresh: bool
) -> tuple[dict, CVAnalysis]:
    """Extraction metadata and the CV analysis, cached to disk so re-runs are free."""
    cache = out / f"{pdf.stem}.cv.json"
    if cache.exists() and not refresh:
        blob = json.loads(cache.read_text(encoding="utf-8"))
        return blob["extraction"], CVAnalysis.model_validate(blob["cv_analysis"])
    doc = extract_with_fallback(pdf, settings, chat)
    extraction = {
        "method": doc.extraction_method.value,
        "chars": doc.char_count,
        "pages": doc.page_count,
        "suspiciously_short": doc.is_suspiciously_short,
        "non_ascii": sum(1 for character in doc.extracted_text if ord(character) > 127),
        "text": doc.extracted_text,
    }
    cv = analyze_cv(doc.extracted_text, settings, chat)
    cache.write_text(
        json.dumps(
            {"extraction": extraction, "cv_analysis": cv.model_dump()},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return extraction, cv


def embeddings_live(embeddings) -> bool:
    """One cheap probe so a dead daily quota is skipped, not hammered nine times over."""
    try:
        embeddings.embed_texts(["quota probe"])
    except EmbeddingError:
        return False
    return True


def tune_thresholds(
    names: list[str], settings: Settings, embeddings, *, live: bool
) -> dict[str, dict]:
    """Pin each scored baseline to its recall-parity cut point from the labeled set."""
    tuned: dict[str, dict] = {}
    for name in names:
        approach = APPROACHES[name]
        if not isinstance(approach, ScoredApproach):
            continue
        if name in EMBED_APPROACHES and not live:
            continue
        if hasattr(approach, "embeddings"):
            approach.embeddings = embeddings # type: ignore
        best, parity, _ = sweep(approach, settings)
        point = parity or best
        if point is not None:
            approach.matched_at = point.matched_at
            approach.partial_at = point.partial_at
            tuned[name] = {
                "matched_at": round(point.matched_at, 4),
                "partial_at": round(point.partial_at, 4),
                "source": "recall_parity" if parity else "best_available",
            }
    return tuned


def ontology_detail(cv: CVAnalysis, jd: JDRequirements, cv_text, settings, graph) -> dict:
    """The engine's full result: coverage, the out-of-scope gate, and per-row provenance.

    embeddings=None on purpose -- this matches the deterministic OntologyApproach and the
    thesis's determinism claim, so messy real surfaces resolve lexically or not at all
    rather than being rescued by a non-reproducible cosine fallback.
    """
    alignment = compute_graph_alignment(cv, jd, None, settings, graph, cv_text=cv_text)
    coverage = alignment.ontology_coverage
    in_scope = coverage >= settings.min_ontology_coverage
    return {
        "overall_score": (
            round(alignment.table.overall_score, 1) if in_scope else None
        ),
        "raw_score": round(alignment.table.overall_score, 1),
        "in_scope": in_scope,
        "ontology_coverage": round(coverage, 3),
        "must_have_coverage": round(alignment.table.must_have_coverage, 3),
        "unresolved_cv_skills": sorted(set(alignment.unresolved_cv_skills)),
        "rows": [
            {
                "topic": match.requirement.topic or match.requirement.text,
                "must_have": match.requirement.must_have,
                "status": match.status.value,
                "evidence": match.provenance.explanation,
            }
            for match in alignment.table.matches
        ],
    }


def score_cv(
    record: dict,
    cv: CVAnalysis,
    jd: JDRequirements,
    cv_text: str,
    names: list[str],
    *,
    live: bool,
) -> None:
    """Run each selected approach over one CV, isolating failures per approach."""
    record["approaches"] = {}
    for name in names:
        approach = APPROACHES[name]
        if name in EMBED_APPROACHES and not live:
            record["approaches"][name] = {"skipped": "embedding quota unavailable"}
            continue
        try:
            started = time.perf_counter()
            result = approach.run(cv, jd, cv_text=cv_text)
            record["approaches"][name] = {
                "overall_score": (
                    None
                    if result.overall_score is None
                    else round(result.overall_score, 1)
                ),
                "scores_requirements": result.scores_requirements,
                "status_counts": status_counts(result.statuses),
                "elapsed_s": round(time.perf_counter() - started, 2),
            }
        except Exception as exc:  # noqa: BLE001 -- isolate per approach, never per CV
            record["approaches"][name] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"   {name} failed: {type(exc).__name__}", flush=True)


def print_table(cvs: list[dict], names: list[str]) -> None:
    """A compact score board so a run is legible without opening the JSON."""
    header = f"{'cv':<10}{'extract':<12}{'skills':>7}"
    header += "".join(f"{name[:8]:>9}" for name in names)
    print(f"\n{header}")
    for record in cvs:
        cells = ""
        for name in names:
            entry = record.get("approaches", {}).get(name, {})
            if "status_counts" in entry:
                score = entry["overall_score"]
                cells += f"{'-' if score is None else f'{score:.0f}':>9}"
            else:
                cells += f"{'x':>9}"
        skills = record.get("cv_analysis", {}).get("skill_count", "?")
        method = record.get("extraction", {}).get("method", "?")[:11]
        print(f"{record['file'][:9]:<10}{method:<12}{skills:>7}{cells}")
    print("\nscore is 0-100 against the JD; '-' out of scope; 'x' not run")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv-dir", type=Path, default=DEFAULT_CV_DIR)
    parser.add_argument("--jd", type=Path, default=DEFAULT_JD)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--approach", default="all", choices=[*APPROACHES, "all"])
    parser.add_argument(
        "--offline",
        action="store_true",
        help="skip approaches that reach the network (embedding, llm_judge)",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="re-extract and re-analyse every CV, ignoring the cached analysis",
    )
    args = parser.parse_args()

    pdfs = sorted(args.cv_dir.glob("*.pdf"))
    if not pdfs:
        print(f"no PDFs found in {args.cv_dir}", file=sys.stderr)
        return 1

    names = list(APPROACHES) if args.approach == "all" else [args.approach]
    if args.offline:
        names = [name for name in names if name not in NETWORKED]

    settings = get_settings()
    graph = load_ontology(tuple(settings.ontology_packs))
    chat = build_chat_model(settings)
    embeddings = build_embeddings(settings)
    for approach in APPROACHES.values():
        if hasattr(approach, "graph"):
            approach.graph = graph # type: ignore
        if hasattr(approach, "chat_model"):
            approach.chat_model = chat # type: ignore

    live = False if args.offline else embeddings_live(embeddings)
    print(f"cvs={len(pdfs)} approaches={names} embeddings_available={live}", flush=True)

    tuned = tune_thresholds(names, settings, embeddings, live=live)
    jd = analyze_jd(args.jd.read_text(encoding="utf-8"), settings, chat)
    args.out.mkdir(parents=True, exist_ok=True)

    cvs: list[dict] = []
    for pdf in pdfs:
        print(f"-> {pdf.name}", flush=True)
        record: dict = {"file": pdf.name}
        try:
            extraction, cv = load_or_analyze(
                pdf, args.out, settings, chat, refresh=args.refresh
            )
        except (ExtractionError, ValueError) as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            print(f"   extraction/analysis failed: {exc}", flush=True)
            (args.out / f"{pdf.stem}.json").write_text(
                json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            cvs.append(record)
            continue

        cv_text = extraction.pop("text", "")
        record["extraction"] = extraction
        record["cv_analysis"] = {
            "summary": cv.professional_summary,
            "skills": [
                {
                    "name": skill.name,
                    "category": skill.category.value,
                    "depth": skill.depth.value,
                    "claimed_only": skill.claimed_only,
                }
                for skill in cv.skills
            ],
            "skill_count": len(cv.skills),
            "project_count": len(cv.projects),
            "years_of_experience": cv.years_of_experience,
        }
        record["ontology_detail"] = ontology_detail(cv, jd, cv_text, settings, graph)
        score_cv(record, cv, jd, cv_text, names, live=live)

        (args.out / f"{pdf.stem}.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        cvs.append(record)

    summary = {
        "jd_file": str(args.jd),
        "jd_role": jd.role_title,
        "jd_requirements": len(jd.requirements),
        "approaches": names,
        "embeddings_available": live,
        "tuned_thresholds": tuned,
        "min_ontology_coverage": settings.min_ontology_coverage,
        "cvs": cvs,
    }
    (args.out.parent / "real_world_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print_table(cvs, names)
    print(f"\nwrote {len(cvs)} CV reports to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
