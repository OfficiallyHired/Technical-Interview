from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from core import CandidateProfile, MatchStatus, Settings, get_settings
from core.schemas.alignment import ScoreTable
from knowledge import SkillGraph, load_ontology
from parsing import compute_graph_alignment

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = REPO_ROOT / "data" / "test_samples"
EXPECTED_DIR = SAMPLES_DIR / "expected"
CV_TEXT_DIR = REPO_ROOT / "data" / "cv_samples"


@dataclass(frozen=True)
class Expectation:
    pair: str
    cv: str
    jd: str
    statuses: dict[str, MatchStatus]
    reasons: dict[str, str]
    residue: dict[str, str]
    score_min: float | None
    score_max: float | None


@dataclass(frozen=True)
class Divergence:
    topic: str
    expected: str
    actual: str
    reason: str
    accepted: str = ""


def load_expectation(path: Path) -> Expectation:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    statuses: dict[str, MatchStatus] = {}
    reasons: dict[str, str] = {}
    residue: dict[str, str] = {}
    for row in raw.get("requirements") or []:
        topic = str(row["topic"])
        statuses[topic] = MatchStatus(row["status"])
        reasons[topic] = str(row.get("why", ""))
        if row.get("accepted_residue"):
            residue[topic] = str(row["accepted_residue"])
    score = raw.get("overall_score") or {}
    return Expectation(
        pair=str(raw.get("pair") or path.stem),
        cv=str(raw.get("cv") or ""),
        jd=str(raw.get("jd") or ""),
        statuses=statuses,
        reasons=reasons,
        residue=residue,
        score_min=score.get("min"),
        score_max=score.get("max"),
    )


def cv_text_for(expectation: Expectation) -> str:
    source = CV_TEXT_DIR / f"{expectation.cv}.txt"
    return source.read_text(encoding="utf-8") if source.exists() else ""


def replay(
    profile: CandidateProfile, settings: Settings, graph: SkillGraph, cv_text: str
) -> ScoreTable:
    return compute_graph_alignment(
        profile.cv_analysis,
        profile.jd_requirements,
        None,
        settings,
        graph,
        cv_text=cv_text,
    ).table


def statuses_of(table: ScoreTable) -> dict[str, MatchStatus]:
    return {
        (match.requirement.topic or match.requirement.text): match.status
        for match in table.matches
    }


def paired(
    expectation: Expectation, statuses: Mapping[str, MatchStatus]
) -> list[tuple[str, MatchStatus, MatchStatus | None]]:
    """Every pinned row as (topic, expected, actual), agreements included.

    `compare` wants only the disagreements; the metrics script wants all of them to
    fill a confusion matrix. Both read the same pairing so a row cannot be counted one
    way here and another way there. `actual` is None when the run produced no such
    requirement.
    """
    return [
        (topic, wanted, statuses.get(topic))
        for topic, wanted in expectation.statuses.items()
    ]


def compare(expectation: Expectation, table: ScoreTable) -> list[Divergence]:
    actual = statuses_of(table)
    divergences = [
        Divergence(
            topic,
            wanted.value,
            got.value if got is not None else "NO SUCH REQUIREMENT",
            expectation.reasons.get(topic, ""),
            expectation.residue.get(topic, ""),
        )
        for topic, wanted, got in paired(expectation, actual)
        if got is not wanted
    ]
    divergences += [
        Divergence(
            topic,
            expectation.statuses[topic].value,
            "now agrees",
            "",
            f"STALE accepted_residue, delete it: {note}",
        )
        for topic, note in expectation.residue.items()
        if actual.get(topic) is expectation.statuses.get(topic)
    ]
    score = table.overall_score
    if expectation.score_min is not None and score < expectation.score_min:
        divergences.append(
            Divergence(
                "<overall_score>", f">= {expectation.score_min}", f"{score:.1f}", ""
            )
        )
    if expectation.score_max is not None and score > expectation.score_max:
        divergences.append(
            Divergence(
                "<overall_score>", f"<= {expectation.score_max}", f"{score:.1f}", ""
            )
        )
    return divergences


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Replay stored profiles through the alignment engine and check "
        "them against the authored ground truth. Deterministic: no LLM or embedding "
        "calls, so it reflects only the code under test."
    )
    parser.add_argument(
        "--pair", default="all", help="check one pair by name, e.g. full_cv__full_jd"
    )
    args = parser.parse_args()

    if not EXPECTED_DIR.is_dir():
        print(f"no expectations at {EXPECTED_DIR}")
        return 1

    settings = get_settings()
    graph = load_ontology(tuple(settings.ontology_packs))
    fixtures = sorted(EXPECTED_DIR.glob("*.yaml"))
    if args.pair != "all":
        fixtures = [p for p in fixtures if p.stem == args.pair]
        if not fixtures:
            print(f"no expectation named {args.pair}")
            return 1

    total_failures = 0
    total_checked = 0
    unchecked: list[str] = []
    for path in fixtures:
        expectation = load_expectation(path)
        profile_path = SAMPLES_DIR / f"{expectation.pair}.json"
        if not profile_path.exists():
            print(
                f"{expectation.pair}: MISSING {profile_path.name}, run the matrix first"
            )
            total_failures += 1
            continue
        profile = CandidateProfile.model_validate_json(
            profile_path.read_text(encoding="utf-8")
        )
        cv_text = cv_text_for(expectation)
        if expectation.cv and not cv_text:
            print(
                f"  WARN {expectation.pair}: no {expectation.cv}.txt, fallback is blind"
            )
        table = replay(profile, settings, graph, cv_text)
        divergences = compare(expectation, table)
        total_checked += len(expectation.statuses)
        pinned = set(expectation.statuses)
        unchecked += [
            f"{expectation.pair}: {match.requirement.topic}"
            for match in table.matches
            if (match.requirement.topic or match.requirement.text) not in pinned
        ]
        failures = [d for d in divergences if not d.accepted]
        accepted = [d for d in divergences if d.accepted]
        if not failures:
            tail = f"  +{len(accepted)} accepted residue" if accepted else ""
            print(
                f"  PASS {expectation.pair:22} "
                f"{len(expectation.statuses)} pinned  "
                f"score={table.overall_score:.1f}{tail}"
            )
        else:
            total_failures += len(failures)
            print(f"  FAIL {expectation.pair:22} {len(failures)} divergence(s)")
        for d in failures:
            print(f"       {d.topic:32} expected {d.expected:8} got {d.actual}")
            if d.reason:
                print(f"       {'':32} ground truth: {d.reason}")
        for d in accepted:
            print(
                f"       residue: {d.topic:23} expected {d.expected:8} "
                f"got {d.actual}  -- {d.accepted}"
            )

    print(
        f"\n{total_checked} pinned rows across {len(fixtures)} pair(s); "
        f"{len(unchecked)} row(s) not pinned; {total_failures} divergence(s)"
    )
    return 1 if total_failures else 0


if __name__ == "__main__":
    sys.exit(main())
