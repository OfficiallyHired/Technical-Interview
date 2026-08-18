"""Split the error budget between the language models and the deterministic engine.

Phase B measured the system end to end and found four errors, all of them rows whose
labels were already annotated as extraction residue. That is a hypothesis, not a
measurement: it rests on reading the notes rather than on removing the suspected cause
and seeing whether the errors go with it.

This does the removal. Each of the two LLM stages is replaced, in turn, by a
hand-authored oracle read from the source document, giving four variants:

    shipped      LLM CV extraction   + LLM JD analysis      -- what ships
    oracle-cv    hand-authored CV    + LLM JD analysis      -- isolates CV extraction
    oracle-jd    LLM CV extraction   + corrected JD         -- isolates JD analysis
    oracle-both  hand-authored CV    + corrected JD         -- the engine alone

Errors surviving `oracle-both` are the engine's, and nothing else's. Everything the
oracles remove was the model's. The four numbers subtract cleanly because all four run
identical grading code over identical labels; only the inputs move.

Oracles live in data/eval/oracle/ and are authored from the source documents, not from
system output -- see the header of each file for the rules and for what a JD oracle can
honestly assert. Zero LLM calls and zero network: the CV oracles are files and the JD
oracles are overrides applied to the frozen stored analysis.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass

import yaml
from check_matrix import REPO_ROOT
from evaluate import Metrics, PairOutcome, bind_graph, collect, fixtures, score_pair

from core import (
    CVAnalysis,
    JDRequirements,
    MatchStatus,
    SeniorityLevel,
    Settings,
    SkillDepth,
    SkillEvidence,
    get_settings,
)
from parsing.approaches import APPROACHES

ORACLE_DIR = REPO_ROOT / "data" / "eval" / "oracle"
VARIANTS = ("shipped", "oracle-cv", "oracle-jd", "oracle-both")

CV_DIRS = ("generated_cvs", "real_world_cvs")
JD_SRC = REPO_ROOT / "data" / "jd_samples"


def corpus_coverage() -> tuple[list[str], list[str], list[str], list[str]]:
    """What the oracle set covers, against every document in data/.

    An ablation can only score a pair that has all three of a stored profile, a
    label file and an oracle. Printing the three sets separately makes the
    difference between "the oracle is missing" and "the pair was never run or
    never labeled" visible, instead of letting a pair vanish from the totals.
    """
    cvs, jds = [], []
    for folder in CV_DIRS:
        directory = REPO_ROOT / "data" / folder
        prefix = "real" if folder == "real_world_cvs" else ""
        cvs += [f"{prefix}{p.stem}" for p in sorted(directory.glob("*.pdf"))]
    jds = [p.stem for p in sorted(JD_SRC.glob("*.txt"))]
    have_cv = {p.stem for p in (ORACLE_DIR / "cv").glob("*.yaml")}
    have_jd = {p.stem for p in (ORACLE_DIR / "jd").glob("*.yaml")}
    # The graded three are stored under their document names, not their short keys.
    return cvs, jds, sorted(have_cv), sorted(have_jd)


def print_coverage(scored_pairs: int, out) -> None:
    cvs, jds, have_cv, have_jd = corpus_coverage()
    missing_cv = [c for c in cvs if c not in have_cv]
    missing_jd = [j for j in jds if j not in have_jd]
    print("=== oracle coverage over data/ ===\n", file=out)
    print(
        f"  CV oracles  {len(have_cv):>2}/{len(cvs):<2}"
        + (f"   missing: {missing_cv}" if missing_cv else "   complete"),
        file=out,
    )
    print(
        f"  JD oracles  {len(have_jd):>2}/{len(jds):<2}"
        + (f"   missing: {missing_jd}" if missing_jd else "   complete"),
        file=out,
    )
    print(
        f"  pairs scored below: {scored_pairs} of {len(cvs) * len(jds)} possible.\n"
        "  The rest have no stored profile and no labels: the ablation grades\n"
        "  against ground truth, so an unlabeled pair cannot enter it. Run\n"
        "  run_test_matrix.py --all and author expected/*.yaml to widen this.\n",
        file=out,
    )


@dataclass
class OracleWarning:
    pair: str
    message: str


def load_oracle_cv(name: str) -> CVAnalysis | None:
    path = ORACLE_DIR / "cv" / f"{name}.yaml"
    if not path.exists():
        return None
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    skills = []
    for row in raw.get("skills") or []:
        evidence = str(row.get("evidence") or "")
        skills.append(
            SkillEvidence(
                name=str(row["name"]),
                category=row["category"],
                evidence_snippet=evidence,
                # Both derived from `evidence` rather than stated, so the file cannot
                # contradict itself: a quote means the document demonstrates the skill.
                depth=SkillDepth(
                    row.get("depth")
                    or (SkillDepth.HANDS_ON if evidence else SkillDepth.MENTIONED)
                ),
                claimed_only=not evidence,
            )
        )
    return CVAnalysis(
        professional_summary=str(raw.get("note") or "").strip()
        or f"oracle extraction for {name}",
        skills=skills,
        # Projects are omitted deliberately: every project technology already appears in
        # `skills`, and cv_corpus still receives the raw document text, so the fallback
        # loses nothing while the claim list avoids counting the same skill twice.
        projects=[],
        years_of_experience=raw.get("years_of_experience"),
    )


def apply_oracle_jd(
    name: str, jd: JDRequirements
) -> tuple[JDRequirements, list[str], list[str]]:
    """Overlay the document's stated ground truth onto the stored analysis.

    Returns the corrected requirements, the topics the oracle names that the analysis
    never produced, and the topics whose must_have the oracle had to flip. Both lists
    are reported: a silent oracle that names nothing real would look like a perfect
    score.
    """
    path = ORACLE_DIR / "jd" / f"{name}.yaml"
    if not path.exists():
        return jd, [], []
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    must = set(raw.get("must_have_topics") or [])
    topics = {(r.topic or r.text) for r in jd.requirements}
    corrected = [
        r.model_copy(update={"must_have": (r.topic or r.text) in must})
        for r in jd.requirements
    ]
    flipped = [
        (before.topic or before.text)
        for before, after in zip(jd.requirements, corrected, strict=True)
        if before.must_have != after.must_have
    ]
    update: dict[str, object] = {"requirements": corrected}
    # Present-and-null and absent mean different things: the first asserts the document
    # states no level, the second declines to make a claim either way. Only the JD whose
    # title carries a literal rung asserts one.
    if "seniority" in raw:
        seniority = raw["seniority"]
        update["seniority_level"] = SeniorityLevel(seniority) if seniority else None
    return jd.model_copy(update=update), sorted(must - topics), flipped


def run_variant(
    variant: str, settings: Settings
) -> tuple[Metrics, list[OracleWarning]]:
    approach = bind_graph(APPROACHES["ontology"], settings)
    outcomes: list[PairOutcome] = []
    warnings: list[OracleWarning] = []
    for expectation, profile in fixtures():
        cv = profile.cv_analysis
        jd = profile.jd_requirements
        if variant in ("oracle-cv", "oracle-both"):
            oracle = load_oracle_cv(expectation.cv)
            if oracle is None:
                warnings.append(
                    OracleWarning(
                        expectation.pair, f"no CV oracle for {expectation.cv}"
                    )
                )
            else:
                cv = oracle
        if variant in ("oracle-jd", "oracle-both"):
            jd, missing, flipped = apply_oracle_jd(expectation.jd, jd)
            if missing:
                warnings.append(
                    OracleWarning(
                        expectation.pair,
                        f"oracle names topics the analysis never produced: {missing}",
                    )
                )
            if flipped:
                warnings.append(
                    OracleWarning(
                        expectation.pair, f"must_have corrected on: {flipped}"
                    )
                )
        outcome = score_pair(approach, expectation, cv, jd, settings)
        if outcome is not None:
            outcomes.append(outcome)
    return collect(outcomes), warnings


def summarise(variant: str, metrics: Metrics) -> dict:
    predicted_matched = metrics.predicted(MatchStatus.MATCHED)
    false_matched = predicted_matched - metrics.hits(MatchStatus.MATCHED)
    deltas = [
        abs((o.system_score or 0.0) - o.gold_score)
        for o in metrics.outcomes
        if o.system_score is not None
    ]
    return {
        "variant": variant,
        "rows": metrics.total,
        "errors": sum(len(o.errors) for o in metrics.outcomes),
        "false_matched": false_matched,
        "predicted_matched": predicted_matched,
        "false_matched_rate": (
            false_matched / predicted_matched if predicted_matched else None
        ),
        "accuracy": metrics.correct / metrics.total if metrics.total else 0.0,
        "mean_abs_score_error": sum(deltas) / len(deltas) if deltas else 0.0,
        "error_topics": sorted(
            {topic for o in metrics.outcomes for topic, _w, _g in o.errors}
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    settings = get_settings()

    rows = []
    per_variant: dict[str, Metrics] = {}
    for variant in VARIANTS:
        metrics, warnings = run_variant(variant, settings)
        if not metrics.total:
            print(f"{variant}: no labeled rows scored", file=sys.stderr)
            continue
        per_variant[variant] = metrics
        rows.append(summarise(variant, metrics))
        for warning in warnings:
            print(
                f"  note [{variant}] {warning.pair}: {warning.message}", file=sys.stderr
            )

    out = sys.stderr if args.json else sys.stdout
    print(file=out)
    print_coverage(len(per_variant["shipped"].outcomes) if per_variant else 0, out)
    print("=== error budget: LLM stages vs deterministic engine ===\n", file=out)
    print(
        f"{'variant':<14}{'rows':>6}{'errors':>8}{'false-MATCHED':>16}"
        f"{'accuracy':>10}{'mean |score err|':>18}",
        file=out,
    )
    for row in rows:
        rate = (
            "n/a"
            if row["false_matched_rate"] is None
            else f"{row['false_matched']}/{row['predicted_matched']} "
            f"{row['false_matched_rate']:.1%}"
        )
        print(
            f"{row['variant']:<14}{row['rows']:>6}{row['errors']:>8}{rate:>16}"
            f"{row['accuracy']:>9.1%}{row['mean_abs_score_error']:>18.1f}",
            file=out,
        )

    by_variant = {row["variant"]: row for row in rows}
    shipped = by_variant["shipped"]
    budget = {
        variant: shipped["errors"] - by_variant[variant]["errors"]
        for variant in ("oracle-cv", "oracle-jd", "oracle-both")
        if variant in by_variant
    }
    engine = by_variant.get("oracle-both", {}).get("errors", 0)

    print(f"\nof {shipped['errors']} shipped errors:", file=out)
    print(
        f"  {budget.get('oracle-cv', 0):>3} removed by a perfect CV extractor", file=out
    )
    print(
        f"  {budget.get('oracle-jd', 0):>3} removed by a perfect JD analyzer", file=out
    )
    print(f"  {engine:>3} survive both oracles -- attributable to the engine", file=out)

    print("\nper-variant surviving errors", file=out)
    for row in rows:
        print(f"  {row['variant']:<14}{row['error_topics'] or '-'}", file=out)

    print("\nper-pair score error against the label-implied score", file=out)
    print(f"{'pair':<22}" + "".join(f"{v:>13}" for v in per_variant), file=out)
    for index, outcome in enumerate(per_variant["shipped"].outcomes):
        cells = "".join(
            f"{(m.outcomes[index].system_score or 0.0) - m.outcomes[index].gold_score:>+13.1f}"
            for m in per_variant.values()
        )
        print(f"{outcome.pair:<22}{cells}", file=out)

    if args.json:
        print(json.dumps({"variants": rows, "error_budget": budget}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
