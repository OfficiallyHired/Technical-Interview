"""Measure an approach against the labeled ground truth.

`check_matrix.py` answers "did anything change?". This answers "how right is it?", which
is a different question and needs different output: a confusion matrix rather than a
diff, and rates rather than a pass/fail.

Two design points worth knowing before reading the numbers.

The headline metric is the FALSE-MATCHED RATE, reported on its own. The two errors are
not symmetric. A false GAP costs one wasted interview question; a false MATCHED tells a
recruiter a candidate is qualified when they are not, and it is the failure class the
graph rewrite existed to eliminate. Folding both into one accuracy figure hides exactly
the number that matters.

Ranking is scored against a LABEL-IMPLIED ordering, not human preference. Feeding the
labeled statuses through the same weighted arithmetic the engine uses gives the score
the system would have produced had it classified every row correctly. Kendall tau
between that and the real score answers a narrow, honest question: do the status errors
actually perturb the ordering of candidates, or do they cancel? Human pairwise
preference is a separate label and belongs to a later phase.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field

from check_matrix import (
    EXPECTED_DIR,
    SAMPLES_DIR,
    Expectation,
    cv_text_for,
    load_expectation,
    paired,
)

from core import (
    CandidateProfile,
    CVAnalysis,
    JDRequirements,
    MatchStatus,
    Settings,
    get_settings,
)
from core.schemas.constants import STATUS_CREDIT
from knowledge import load_ontology
from parsing.alignment.scoring import _effective_weight
from parsing.approaches import APPROACHES, NETWORKED, RANKING_ONLY, Approach
from parsing.approaches.base import ScoredApproach
from parsing.approaches.scoring import threshold_status

ORDER = (MatchStatus.MATCHED, MatchStatus.PARTIAL, MatchStatus.GAP)

# The engine's MATCHED recall on the labeled set: 36 of 39, the 3 misses being known
# extraction residue rather than engine errors. Baselines are additionally reported at
# the cut point where they first reach this, which is the apples-to-apples question --
# at equal recall, how many false positives does each approach make?
ONTOLOGY_MATCHED_RECALL = 36 / 39

# Below this MATCHED recall an operating point is flagged as near-abstaining. The
# zero-guard in Operating.viable rejects predicting no matches at all; it cannot reject
# predicting almost none, and under a lexicographic objective that is a live way to buy
# a flattering false-MATCHED rate. 50% is deliberately generous: an approach answering
# fewer than half the questions it is asked is not competing on the same task.
NEAR_ABSTENTION_RECALL = 0.5
LABELED_MATCHED = 39


@dataclass
class PairOutcome:
    pair: str
    jd: str
    rows: list[tuple[str, MatchStatus, MatchStatus | None]]
    residue: set[str]
    system_score: float | None
    gold_score: float
    unpinned: int = 0

    @property
    def errors(self) -> list[tuple[str, MatchStatus, MatchStatus | None]]:
        return [row for row in self.rows if row[2] is not row[1]]


@dataclass
class Metrics:
    matrix: Counter[tuple[str, str]] = field(default_factory=Counter)
    outcomes: list[PairOutcome] = field(default_factory=list)

    @property
    def total(self) -> int:
        return sum(self.matrix.values())

    @property
    def correct(self) -> int:
        return sum(n for (want, got), n in self.matrix.items() if want == got)

    def predicted(self, status: MatchStatus) -> int:
        return sum(n for (_w, got), n in self.matrix.items() if got == status.value)

    def labeled(self, status: MatchStatus) -> int:
        return sum(n for (want, _g), n in self.matrix.items() if want == status.value)

    def hits(self, status: MatchStatus) -> int:
        return self.matrix[(status.value, status.value)]

    @property
    def predicted_absent(self) -> int:
        """Pinned topics the run produced no requirement for. Non-zero means the
        labels have drifted from the stored JD analysis, not that the engine erred."""
        return sum(n for (_w, got), n in self.matrix.items() if got == "absent")


def pinned_scores(
    expectation: Expectation,
    jd: JDRequirements,
    statuses: dict[str, MatchStatus],
    settings: Settings,
) -> tuple[float | None, float]:
    """Score the pinned subset twice: from the predictions, and from the labels.

    Restricting both to pinned rows keeps them comparable -- an unpinned row would move
    the system score and leave the gold score untouched, which would show up as a
    ranking error that is really a labeling gap.
    """
    weights = {
        (r.topic or r.text): _effective_weight(r, settings) for r in jd.requirements
    }
    total = earned_gold = earned_system = 0.0
    for topic, wanted, got in paired(expectation, statuses):
        weight = weights.get(topic)
        if weight is None:
            continue
        total += weight
        earned_gold += weight * STATUS_CREDIT[wanted]
        if got is not None:
            earned_system += weight * STATUS_CREDIT[got]
    if total == 0.0:
        return None, 0.0
    return 100.0 * earned_system / total, 100.0 * earned_gold / total


def kendall_tau(xs: list[float], ys: list[float]) -> float | None:
    """Tau-b. Ties are common here -- three pairs can share a 0.0 gold score -- and
    tau-a would silently punish the system for them."""
    n = len(xs)
    if n < 2:
        return None
    concordant = discordant = tied_x = tied_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = xs[i] - xs[j], ys[i] - ys[j]
            if dx == 0:
                tied_x += 1
            if dy == 0:
                tied_y += 1
            if dx == 0 or dy == 0:
                continue
            if (dx > 0) == (dy > 0):
                concordant += 1
            else:
                discordant += 1
    pairs = n * (n - 1) / 2
    denominator = math.sqrt((pairs - tied_x) * (pairs - tied_y))
    if denominator == 0:
        return None
    return (concordant - discordant) / denominator


def fixtures() -> list[tuple[Expectation, CandidateProfile]]:
    """Every labeled pair with its stored profile. The profile carries the frozen LLM
    output, so replaying it needs no network and no model."""
    loaded = []
    for path in sorted(EXPECTED_DIR.glob("*.yaml")):
        expectation = load_expectation(path)
        profile_path = SAMPLES_DIR / f"{expectation.pair}.json"
        if not profile_path.exists():
            print(f"  SKIP {expectation.pair}: no stored profile", file=sys.stderr)
            continue
        loaded.append(
            (
                expectation,
                CandidateProfile.model_validate_json(
                    profile_path.read_text(encoding="utf-8")
                ),
            )
        )
    return loaded


def score_pair(
    approach: Approach,
    expectation: Expectation,
    cv: CVAnalysis,
    jd: JDRequirements,
    settings: Settings,
) -> PairOutcome | None:
    """Run one approach over one pair and grade it against the labels.

    Takes `cv` and `jd` rather than reading them off the profile so the ablation can
    substitute an oracle for either side without a second copy of the grading code.
    """
    result = approach.run(cv, jd, cv_text_for(expectation))
    if not result.scores_requirements:
        return None
    rows = paired(expectation, result.statuses)
    system, gold = pinned_scores(expectation, jd, result.statuses, settings)
    return PairOutcome(
        pair=expectation.pair,
        jd=expectation.pair.split("__")[-1],
        rows=rows,
        residue=set(expectation.residue),
        system_score=system,
        gold_score=gold,
        unpinned=len(result.statuses) - len(rows),
    )


def collect(outcomes: list[PairOutcome]) -> Metrics:
    metrics = Metrics(outcomes=outcomes)
    for outcome in outcomes:
        for _topic, wanted, got in outcome.rows:
            metrics.matrix[(wanted.value, got.value if got else "absent")] += 1
    return metrics


def bind_graph(approach: Approach, settings: Settings) -> Approach:
    if hasattr(approach, "graph"):
        approach.graph = load_ontology(tuple(settings.ontology_packs))  # type:ignore
    return approach


def evaluate(approach_name: str, settings: Settings) -> Metrics:
    approach = bind_graph(APPROACHES[approach_name], settings)
    outcomes = [
        outcome
        for expectation, profile in fixtures()
        if (
            outcome := score_pair(
                approach,
                expectation,
                profile.cv_analysis,
                profile.jd_requirements,
                settings,
            )
        )
        is not None
    ]
    return collect(outcomes)


# ---------------------------------------------------------------------------
# Threshold sweep
#
# A similarity baseline reported at a hand-picked cut point is a strawman, and an
# examiner will say so. Every scored approach is therefore tuned to its own optimum
# before the comparison is drawn -- on the same 159 rows it is then scored against,
# which overfits IN THE BASELINE'S FAVOUR, since the engine has no threshold to tune at
# all. The comparison is deliberately conservative in that direction.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Operating:
    """One candidate threshold pair and what it achieves."""

    matched_at: float
    partial_at: float
    false_matched: int
    predicted_matched: int
    accuracy: float
    matched_recall: float

    @property
    def false_matched_rate(self) -> float | None:
        """None when the approach predicted no MATCHED at all -- see `viable`."""
        if self.predicted_matched == 0:
            return None
        return self.false_matched / self.predicted_matched

    @property
    def viable(self) -> bool:
        """Whether this operating point is admissible for the sweep.

        A threshold high enough that nothing is predicted MATCHED scores 0/0. Treated as
        a rate of 0.0 that is a *perfect* false-MATCHED rate achieved purely by
        abstaining, and under the lexicographic objective below every baseline would
        collapse onto it, tie the engine on the headline metric and render the whole
        comparison meaningless. A scorer that never says MATCHED has no false-MATCHED
        rate; it has declined to answer. Such points are disqualified, not scored 0.0.
        """
        return self.predicted_matched > 0

    @property
    def rank(self) -> tuple[float, float]:
        """The lexicographic objective: minimise false-MATCHED, then maximise accuracy.

        Tuning for accuracy alone would let a baseline post a strong headline number
        while hiding an unacceptable false-positive rate. False-MATCHED is the project's
        binding constraint, so it is primary and accuracy only separates points already
        tied on it. Sorted ascending, hence the negated accuracy.
        """
        rate = self.false_matched_rate
        return (rate if rate is not None else 1.0, -self.accuracy)


def _grade(
    scores: dict[str, dict[str, float]],
    labels: dict[str, dict[str, MatchStatus]],
    matched_at: float,
    partial_at: float,
) -> Operating:
    false_matched = predicted_matched = correct = total = 0
    labeled_matched = hit_matched = 0
    for pair, topic_scores in scores.items():
        for topic, score in topic_scores.items():
            wanted = labels[pair].get(topic)
            if wanted is None:
                continue
            got = threshold_status(score, matched_at, partial_at)
            total += 1
            correct += got is wanted
            labeled_matched += wanted is MatchStatus.MATCHED
            if got is MatchStatus.MATCHED:
                predicted_matched += 1
                if wanted is MatchStatus.MATCHED:
                    hit_matched += 1
                else:
                    false_matched += 1
    return Operating(
        matched_at=matched_at,
        partial_at=partial_at,
        false_matched=false_matched,
        predicted_matched=predicted_matched,
        accuracy=correct / total if total else 0.0,
        matched_recall=hit_matched / labeled_matched if labeled_matched else 0.0,
    )


def sweep(
    approach: ScoredApproach, settings: Settings, steps: int = 40
) -> tuple[Operating | None, Operating | None, int]:
    """Tune one approach and return (lexicographic best, recall-parity point, tried).

    Candidate cut points come from the quantiles of the scores the approach actually
    produces, not from a fixed 0..1 grid: BM25 is unbounded and cosine over a modern
    embedding model rarely drops below ~0.5, so a fixed grid would spend most of its
    candidates outside the range where either approach discriminates at all.
    """
    scores: dict[str, dict[str, float]] = {}
    labels: dict[str, dict[str, MatchStatus]] = {}
    for expectation, profile in fixtures():
        scores[expectation.pair] = approach.raw_scores(
            profile.cv_analysis, profile.jd_requirements, cv_text_for(expectation)
        )
        labels[expectation.pair] = dict(expectation.statuses)

    observed = sorted(
        {score for topics in scores.values() for score in topics.values()}
    )
    if not observed:
        return None, None, 0
    quantiles = sorted(
        {
            observed[min(int(index * len(observed) / steps), len(observed) - 1)]
            for index in range(steps + 1)
        }
    )

    points = [
        _grade(scores, labels, matched_at, partial_at)
        for position, matched_at in enumerate(quantiles)
        for partial_at in quantiles[: position + 1]
    ]
    viable = [point for point in points if point.viable]
    if not viable:
        return None, None, len(points)

    best = min(viable, key=lambda point: point.rank)
    # Recall parity: the honest side-by-side. At the cut point where this approach first
    # reaches the engine's MATCHED recall, how many false positives does it make?
    at_parity = [
        point for point in viable if point.matched_recall >= ONTOLOGY_MATCHED_RECALL
    ]
    parity = min(at_parity, key=lambda point: point.rank) if at_parity else None
    return best, parity, len(points)


def report(name: str, metrics: Metrics) -> dict:
    labels = [status.value for status in ORDER]
    columns = labels + (["absent"] if metrics.predicted_absent else [])

    print(f"\n=== {name} ===\n")
    print(f"confusion matrix ({metrics.total} labeled rows)   predicted ->")
    print(f"{'labeled':>10} " + "".join(f"{c:>9}" for c in columns) + f"{'recall':>9}")
    for want in labels:
        row = [metrics.matrix[(want, got)] for got in columns]
        total = sum(row)
        recall = f"{row[columns.index(want)] / total:.0%}" if total else "-"
        print(f"{want:>10} " + "".join(f"{n:>9}" for n in row) + f"{recall:>9}")
    precisions = []
    for got in columns:
        column_total = sum(metrics.matrix[(want, got)] for want in labels)
        hit = metrics.matrix[(got, got)] if got in labels else 0
        precisions.append(f"{hit / column_total:.0%}" if column_total else "-")
    print(f"{'precision':>10} " + "".join(f"{p:>9}" for p in precisions))

    accuracy = metrics.correct / metrics.total if metrics.total else 0.0
    predicted_matched = metrics.predicted(MatchStatus.MATCHED)
    false_matched = predicted_matched - metrics.hits(MatchStatus.MATCHED)
    missed_matched = metrics.labeled(MatchStatus.MATCHED) - metrics.hits(
        MatchStatus.MATCHED
    )
    residue_errors = sum(
        1
        for outcome in metrics.outcomes
        for topic, _w, _g in outcome.errors
        if topic in outcome.residue
    )
    total_errors = sum(len(outcome.errors) for outcome in metrics.outcomes)

    print(
        f"\nFALSE-MATCHED RATE   {false_matched}/{predicted_matched} = "
        f"{false_matched / predicted_matched:.1%}   <- headline"
        if predicted_matched
        else "\nFALSE-MATCHED RATE   n/a (nothing predicted MATCHED)"
    )
    print(
        f"missed MATCHED       {missed_matched}/{metrics.labeled(MatchStatus.MATCHED)}"
        f" = {missed_matched / metrics.labeled(MatchStatus.MATCHED):.1%}"
        if metrics.labeled(MatchStatus.MATCHED)
        else ""
    )
    print(f"exact accuracy       {metrics.correct}/{metrics.total} = {accuracy:.1%}")

    binary_correct = sum(
        n
        for (want, got), n in metrics.matrix.items()
        if (want == "matched") == (got == "matched")
    )
    print(
        f"binary (matched/not) {binary_correct}/{metrics.total} = "
        f"{binary_correct / metrics.total:.1%}"
        if metrics.total
        else ""
    )
    print(
        f"errors               {total_errors}, of which {residue_errors} are known "
        f"extraction residue (engine-attributable: {total_errors - residue_errors})"
    )

    print("\nper-pair scores and ranking")
    print(
        f"{'pair':<22}{'system':>9}{'gold':>9}{'delta':>9}{'errors':>9}"
        f"{'unpinned':>10}{'false-MATCHED':>15}"
    )
    for outcome in metrics.outcomes:
        system = outcome.system_score or 0.0
        wrong = sum(
            1
            for _t, want, got in outcome.rows
            if got is MatchStatus.MATCHED and want is not MatchStatus.MATCHED
        )
        claimed = sum(1 for _t, _w, got in outcome.rows if got is MatchStatus.MATCHED)
        print(
            f"{outcome.pair:<22}{system:>9.1f}{outcome.gold_score:>9.1f}"
            f"{system - outcome.gold_score:>+9.1f}{len(outcome.errors):>9}"
            f"{outcome.unpinned:>10}{f'{wrong}/{claimed}':>15}"
        )
    # Where the false positives sit matters as much as how many there are. A rate driven
    # by one pair is a different problem from one spread evenly, and the out-of-scope
    # pastry pair is a known confound: its labels encode the ENGINE's deliberate refusal
    # to score an out-of-domain role, so an approach that reads the CV on its merits and
    # calls the pastry chef qualified is marked wrong for being substantively right.
    # Splitting the rate makes that visible instead of letting it inflate one headline.
    in_scope = [o for o in metrics.outcomes if not o.pair.endswith("none_jd")]
    if in_scope and len(in_scope) != len(metrics.outcomes):
        wrong = sum(
            1
            for o in in_scope
            for _t, want, got in o.rows
            if got is MatchStatus.MATCHED and want is not MatchStatus.MATCHED
        )
        claimed = sum(
            1 for o in in_scope for _t, _w, got in o.rows if got is MatchStatus.MATCHED
        )
        if claimed:
            print(
                f"\n  false-MATCHED excluding the out-of-scope pastry JD: "
                f"{wrong}/{claimed} = {wrong / claimed:.1%}"
            )

    taus = {}
    for jd in sorted({outcome.jd for outcome in metrics.outcomes}):
        group = [o for o in metrics.outcomes if o.jd == jd]
        tau = kendall_tau(
            [o.system_score or 0.0 for o in group], [o.gold_score for o in group]
        )
        taus[jd] = tau
        shown = "n/a (all tied)" if tau is None else f"{tau:+.3f}"
        print(f"  kendall tau-b  {jd:<12} n={len(group)}  {shown}")
    pooled = kendall_tau(
        [o.system_score or 0.0 for o in metrics.outcomes],
        [o.gold_score for o in metrics.outcomes],
    )
    taus["pooled"] = pooled
    print(
        f"  kendall tau-b  {'pooled':<12} n={len(metrics.outcomes)}  "
        f"{'n/a' if pooled is None else f'{pooled:+.3f}'}"
    )

    return {
        "approach": name,
        "rows": metrics.total,
        "accuracy": accuracy,
        "false_matched_rate": (
            false_matched / predicted_matched if predicted_matched else None
        ),
        "false_matched": false_matched,
        "missed_matched": missed_matched,
        "errors": total_errors,
        "errors_extraction_residue": residue_errors,
        "confusion": {f"{w}->{g}": n for (w, g), n in sorted(metrics.matrix.items())},
        "kendall_tau_b": taus,
        "pairs": [
            {
                "pair": o.pair,
                "system_score": o.system_score,
                "gold_score": o.gold_score,
                "errors": [
                    {
                        "topic": t,
                        "labeled": w.value,
                        "predicted": g.value if g else None,
                    }
                    for t, w, g in o.errors
                ],
            }
            for o in metrics.outcomes
        ],
    }


def report_ranking_only(name: str, settings: Settings) -> dict:
    """Report an approach that scores but cannot classify.

    `score_pair` returns None for these, so without this path they would silently vanish
    from the comparison -- which would quietly suppress the most informative thing about
    them. Whole-document cosine ranks candidates and cannot explain a single row, and a
    comparison that omitted it would be hiding a result rather than reporting one.
    """
    approach = bind_graph(APPROACHES[name], settings)
    rows = []
    for expectation, profile in fixtures():
        result = approach.run(
            profile.cv_analysis, profile.jd_requirements, cv_text_for(expectation)
        )
        gold = pinned_scores(
            expectation,
            profile.jd_requirements,
            dict(expectation.statuses),
            settings,
        )[1]
        rows.append((expectation.pair, result.overall_score, gold))

    print(f"\n=== {name} ===\n")
    print("RANKING ONLY -- produces no per-requirement verdicts, so it cannot enter a")
    print("confusion matrix. This is a property of the technique, not a gap in the")
    print(
        "harness: one document-level number cannot be decomposed into per-row calls.\n"
    )
    print(f"{'pair':<22}{'score':>9}{'gold':>9}")
    for pair, score, gold in rows:
        shown = "n/a" if score is None else f"{score:.1f}"
        print(f"{pair:<22}{shown:>9}{gold:>9.1f}")
    tau = kendall_tau(
        [score or 0.0 for _pair, score, _gold in rows],
        [gold for _pair, _score, gold in rows],
    )
    print(
        f"\n  kendall tau-b vs gold   n={len(rows)}  "
        f"{'n/a' if tau is None else f'{tau:+.3f}'}"
    )
    print("  false-MATCHED rate      n/a -- predicts no MATCHED rows at all")

    # Discrimination, which is the thing a ranking-only score has to be good at if it is
    # to be good at anything. A narrow band means every candidate looks alike: document
    # cosine is dominated by the shared register of professional prose, so two CVs from
    # different planets still read as similar documents.
    scored = [(pair, score) for pair, score, _gold in rows if score is not None]
    if len(scored) > 1:
        low = min(scored, key=lambda row: row[1])
        high = max(scored, key=lambda row: row[1])
        span = high[1] - low[1]
        print(
            f"\n  score range             {low[1]:.1f} ({low[0]}) .. "
            f"{high[1]:.1f} ({high[0]})   span {span:.1f} points"
        )
        best_gold = max(rows, key=lambda row: row[2])
        inversions = [
            pair
            for pair, score, _gold in rows
            if score is not None and score > (best_gold[1] or 0.0)
        ]
        if inversions:
            print(
                f"  INVERTED: {inversions} outrank {best_gold[0]}, the pair the "
                f"labels rate highest."
            )
            print(
                "  A document-level score cannot tell an unqualified candidate from a"
            )
            print("  qualified one when both write like professionals.")
    return {
        "approach": name,
        "ranking_only": True,
        "kendall_tau_b": {"pooled": tau},
        "pairs": [{"pair": p, "system_score": s, "gold_score": g} for p, s, g in rows],
    }


def report_sweep(name: str, settings: Settings) -> dict:
    approach = APPROACHES[name]
    if not isinstance(approach, ScoredApproach):
        return {}
    best, parity, tried = sweep(approach, settings)
    print(f"\n--- {name}: threshold sweep ({tried} candidate cut points) ---")
    if best is None:
        print(
            "  no viable operating point: every threshold predicted zero MATCHED rows"
        )
        return {"approach": name, "sweep": None}
    print("  objective: minimise false-MATCHED, then maximise accuracy")
    print(
        f"  best        matched>={best.matched_at:.4g} partial>={best.partial_at:.4g}"
        f"  false-MATCHED {best.false_matched}/{best.predicted_matched}"
        f" = {(best.false_matched_rate or 0.0):.1%}"
        f"  accuracy {best.accuracy:.1%}  matched-recall {best.matched_recall:.0%}"
    )
    if best.matched_recall < NEAR_ABSTENTION_RECALL:
        # The zero-guard rejects predicting NO matches; it cannot reject predicting
        # almost none. Under a lexicographic objective a scorer can still buy a low
        # false-MATCHED rate by keeping its threshold so high that it answers only where
        # it is certain. Reported without this line, such a row would read as though the
        # baseline had tied the engine on the headline metric, when it has really
        # declined most of the questions. The parity row below is the meaningful number.
        print(
            f"              ^ NEAR-ABSTAINING: buys that rate by matching only "
            f"{best.predicted_matched} of {LABELED_MATCHED} labeled MATCHED "
            f"rows. Not comparable to the engine; read the parity row."
        )
    if parity is None:
        print(
            f"  at recall parity: UNREACHABLE -- this approach never attains the "
            f"engine's {ONTOLOGY_MATCHED_RECALL:.0%} MATCHED recall at any threshold"
        )
    else:
        print(
            f"  at parity   matched>={parity.matched_at:.4g} "
            f"partial>={parity.partial_at:.4g}"
            f"  false-MATCHED {parity.false_matched}/{parity.predicted_matched}"
            f" = {(parity.false_matched_rate or 0.0):.1%}"
            f"  accuracy {parity.accuracy:.1%}"
            f"  matched-recall {parity.matched_recall:.0%}"
        )
    # Adopt the tuned thresholds so the confusion matrix that follows shows this
    # approach at its own optimum rather than at an arbitrary default.
    approach.matched_at = best.matched_at
    approach.partial_at = best.partial_at
    return {
        "approach": name,
        "sweep": {
            "candidates": tried,
            "best": asdict(best),
            "recall_parity": asdict(parity) if parity else None,
        },
    }


def instability(name: str, settings: Settings, runs: int) -> dict:
    """Run an approach N times on identical inputs and count verdicts that moved.

    Reproducibility is a claim, and a claim needs a measurement. The engine is zero by
    construction (tests/parsing/test_determinism.py proves it never reaches the
    network); anything with a model in the loop has to earn the number.
    """
    approach = bind_graph(APPROACHES[name], settings)
    if hasattr(approach, "use_cache"):
        # Caching a non-deterministic process and reporting it as stable would be
        # measuring the cache, not the approach.
        approach.use_cache = False
    loaded = fixtures()
    baseline: dict[str, dict[str, MatchStatus]] = {}
    flips = 0
    compared = 0
    for run in range(runs):
        for expectation, profile in loaded:
            result = approach.run(
                profile.cv_analysis, profile.jd_requirements, cv_text_for(expectation)
            )
            if run == 0:
                baseline[expectation.pair] = dict(result.statuses)
                continue
            first = baseline[expectation.pair]
            for topic, status in result.statuses.items():
                if topic in first:
                    compared += 1
                    flips += status is not first[topic]
    rate = flips / compared if compared else 0.0
    print(
        f"  {name:<20} {runs} runs, {compared} repeated verdicts, "
        f"{flips} flips = {rate:.2%}"
    )
    return {"approach": name, "runs": runs, "compared": compared, "flips": flips}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approach", default="ontology", choices=[*APPROACHES, "all"])
    parser.add_argument("--json", action="store_true", help="emit JSON, no tables")
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="tune each scored approach to its own optimum before comparing "
        "(minimise false-MATCHED, then maximise accuracy)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=0,
        metavar="N",
        help="run each approach N times and report the verdict flip rate",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="skip approaches that reach the network on a cache miss",
    )
    args = parser.parse_args()

    settings = get_settings()
    names = list(APPROACHES) if args.approach == "all" else [args.approach]
    if args.offline:
        names = [name for name in names if name not in NETWORKED]
    payload: list[dict] = []
    # --json owns stdout; the tables still render, to stderr, so a piped run stays
    # readable without duplicating every print behind a flag.
    sink = sys.stderr if args.json else sys.stdout
    with contextlib.redirect_stdout(sink):
        if args.sweep:
            for name in names:
                tuned = report_sweep(name, settings)
                if tuned:
                    payload.append(tuned)
        for name in names:
            if name in RANKING_ONLY:
                payload.append(report_ranking_only(name, settings))
                continue
            metrics = evaluate(name, settings)
            if not metrics.total:
                print(f"{name}: no labeled rows scored", file=sys.stderr)
                continue
            payload.append(report(name, metrics))
        if args.runs > 1:
            print(f"\n=== determinism: {args.runs} identical runs ===\n")
            for name in names:
                payload.append(instability(name, settings, args.runs))
    if args.json:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
