"""Can an approach tell "holds PyTorch, needs Python" from "holds Python, needs PyTorch"?

The engine's central claim is that skill evidence runs one way. Holding a specialisation
satisfies a requirement for the general skill; holding the general skill does not satisfy
a requirement for the specialisation. Everything else in the architecture -- the edge
directions, the fan-out bound, the whole graph -- exists to make that distinction.

This measures whether the alternatives can make it at all.

For each hard edge `A --broader|prereq--> B` in the shipped ontology, two cases:

    CV holds A (demonstrated), JD requires B   ->  MATCHED
    CV holds B (demonstrated), JD requires A   ->  NOT MATCHED

Ground truth is the edge direction. Nothing is hand-labeled, and the directions are
independently verified for every edge by tests/knowledge/test_invariants.py.

WHAT THIS DOES AND DOES NOT SHOW -- read before quoting the numbers.

The ground truth comes from the ontology's own edge set, so the ontology scoring near
100% here is close to tautological and is NOT the finding. State that plainly rather
than letting a reader discover it.

The finding is about the baselines, and the first version of this script got it wrong in
an instructive way. The claim drafted here was that keyword, BM25 and cosine are all
symmetric and must therefore score zero pairs apart. Running it falsified that: keyword
separated 14 pairs.

Inspecting those 14 explains why, and the corrected account is the better result.
Whole-word containment is *not* symmetric -- "Neural Network" occurs inside
"Convolutional Neural Network" and not the reverse -- so a substring test does capture
the relation whenever the specialisation's NAME happens to spell out the general term.
Every one of the 14 is of that shape: PyTorch Lightning / PyTorch, TensorFlow Lite /
TensorFlow, Deep Reinforcement Learning / Reinforcement Learning.

For every other hard edge -- PyTorch to Python, pandas to data analysis, SHAP to
interpretability, Docker to deployment -- the two labels share no tokens at all, and no
amount of string processing can recover a relation the surface form does not encode.
LEXICAL_CEILING below is that bound, computed from the graph rather than asserted: it is
the most any purely surface-form method can separate, before it has been written. The
count scales with the ontology, so read it off the run rather than from this docstring.

Embeddings were drafted here as the clean case -- cosine is an inner product of
normalised vectors, so cos(a,b) == cos(b,a) and no threshold could separate anything.
Running it falsified that too: essentially every pair scored differently in the two
directions. The identity is real (cos(PyTorch, Python) == cos(Python, PyTorch) to the
last bit), but it does not apply to the pipeline, because the two sides are not the same
strings. The CV side carries an evidence sentence the JD side does not, so the forward
and reverse comparisons are between different texts and are free to differ.

They differ by nothing that means anything. For PyTorch/Python the two scores were 0.8265
and 0.8278 -- a gap of 0.0013, and pointing the WRONG way, rating "holds Python, wants
PyTorch" above "holds PyTorch, wants Python". The measured consequence was that cosine
called the large majority of BOTH directions MATCHED: it answers "related" to almost
everything put in front of it, separating few pairs while wrongly matching many, landing
just above the 50% that answering identically every time already scores.

So the honest summary is not "the baselines are symmetric" -- twice drafted, twice
falsified. It is that their asymmetry is an artefact of surface form and template, of a
size and a sign unrelated to the relation being tested, whereas the graph carries the
direction because the direction is what it stores.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass

from core import (
    CVAnalysis,
    EdgeKind,
    JDRequirement,
    JDRequirements,
    MatchStatus,
    Settings,
    SkillCategory,
    SkillDepth,
    SkillEvidence,
    get_settings,
)
from knowledge import SkillGraph, load_ontology
from knowledge.normalization import normalize
from parsing.approaches import APPROACHES, NETWORKED
from parsing.approaches.base import ScoredApproach

HARD = (EdgeKind.PREREQ, EdgeKind.BROADER)


def lexical_ceiling(graph: SkillGraph) -> int:
    """Hard edges whose parent label occurs whole-word inside the child label.

    The hard bound on any surface-form method, derived from the graph rather than
    asserted. A string comparison can only recover the relation where the naming
    convention already spells it out; past this count it is guessing.
    """
    total = 0
    for edge in graph.edges:
        if edge.kind not in HARD:
            continue
        child = normalize(graph.node(edge.from_id).label)
        parent = normalize(graph.node(edge.to_id).label)
        if re.search(rf"(?<!\w){re.escape(parent)}(?!\w)", child):
            total += 1
    return total


@dataclass(frozen=True)
class Probe:
    """One directed case: hold `held`, be asked for `wanted`."""

    held: str
    wanted: str
    expect_matched: bool
    kind: str

    @property
    def direction(self) -> str:
        return "descendant->ancestor" if self.expect_matched else "ancestor->descendant"


def probes(graph: SkillGraph, keep: set[str] | None = None) -> list[Probe]:
    """Two directed cases per hard edge; `keep` restricts to touched node ids."""
    cases: list[Probe] = []
    for edge in graph.edges:
        if edge.kind not in HARD:
            continue
        specific, general = edge.from_id, edge.to_id
        if keep is not None and specific not in keep and general not in keep:
            continue
        cases.append(Probe(specific, general, True, edge.kind.value))
        cases.append(Probe(general, specific, False, edge.kind.value))
    return cases


def corpus_nodes(graph: SkillGraph) -> set[str]:
    """Ontology nodes named outright by any document in data/.

    The probe is otherwise driven purely by the graph, which invites the fair
    objection that it measures edges no real document ever exercises. Restricting
    to nodes the corpus actually names answers that objection with the corpus
    rather than with an argument.
    """
    from corpus_coverage import documents, named_nodes, read, surface_patterns

    settings = get_settings()
    patterns = surface_patterns(graph)
    touched: set[str] = set()
    for _folder, _stem, path in documents():
        touched |= named_nodes(read(path, settings), patterns)
    return touched


def _label(graph: SkillGraph, node_id: str) -> str:
    return graph.node(node_id).label


def build_cv(graph: SkillGraph, node_id: str) -> CVAnalysis:
    """A minimal CV holding exactly one skill, demonstrated.

    The label is used rather than the node id so the lexical baselines see the natural
    surface form ("Deep Learning", not "deep_learning") and are not handicapped by an
    identifier convention that is internal to the graph. The evidence sentence is
    written so the skill is unambiguously demonstrated rather than merely listed --
    every approach should be free to award its strongest verdict.
    """
    label = _label(graph, node_id)
    return CVAnalysis(
        professional_summary=f"Engineer who works with {label}.",
        skills=[
            SkillEvidence(
                name=label,
                category=SkillCategory.CONCEPT,
                evidence_snippet=f"Built and shipped production work using {label}.",
                depth=SkillDepth.HANDS_ON,
                claimed_only=False,
            )
        ],
        years_of_experience=5.0,
    )


def build_jd(graph: SkillGraph, node_id: str) -> JDRequirements:
    label = _label(graph, node_id)
    return JDRequirements(
        role_title="Engineer",
        requirements=[
            JDRequirement(
                text=f"Experience with {label}",
                topic=label,
                category=SkillCategory.CONCEPT,
                must_have=False,
                weight=1.0,
            )
        ],
    )


def run_probe(approach, graph: SkillGraph, probe: Probe) -> MatchStatus | None:
    result = approach.run(
        build_cv(graph, probe.held), build_jd(graph, probe.wanted), cv_text=""
    )
    if not result.statuses:
        return None
    return next(iter(result.statuses.values()))


def symmetry_violations(
    approach: ScoredApproach, graph: SkillGraph, cases: list[Probe]
) -> tuple[int, int]:
    """Count how often the raw score differs between the two directions.

    For a symmetric scorer this is zero by construction, and reporting the zero is the
    point: it demonstrates the approach cannot represent the distinction, rather than
    merely failing to make it on this data.
    """
    checked = differing = 0
    forward = [case for case in cases if case.expect_matched]
    for case in forward:
        one = approach.raw_scores(
            build_cv(graph, case.held), build_jd(graph, case.wanted)
        )
        other = approach.raw_scores(
            build_cv(graph, case.wanted), build_jd(graph, case.held)
        )
        if not one or not other:
            continue
        checked += 1
        differing += abs(next(iter(one.values())) - next(iter(other.values()))) > 1e-9
    return differing, checked


def evaluate(name: str, graph: SkillGraph, cases: list[Probe]) -> dict:
    approach = APPROACHES[name]
    if hasattr(approach, "graph"):
        approach.graph = graph  # type: ignore

    correct = 0
    forward_matched = reverse_matched = 0
    for case in cases:
        status = run_probe(approach, graph, case)
        if status is None:
            continue
        got_matched = status is MatchStatus.MATCHED
        correct += got_matched == case.expect_matched
        if case.expect_matched:
            forward_matched += got_matched
        else:
            reverse_matched += got_matched

    pairs = len(cases) // 2
    row = {
        "approach": name,
        "cases": len(cases),
        "correct": correct,
        "accuracy": correct / len(cases) if cases else 0.0,
        "forward_matched": forward_matched,
        "reverse_matched": reverse_matched,
        "pairs": pairs,
        "separated": forward_matched - reverse_matched,
    }
    if isinstance(approach, ScoredApproach):
        differing, checked = symmetry_violations(approach, graph, cases)
        row["asymmetric_scores"] = differing
        row["symmetry_checked"] = checked
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approach", default="all", choices=[*APPROACHES, "all"])
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--include-networked",
        action="store_true",
        help="also probe the embedding and llm_judge baselines. The judge costs one "
        "model call per case, so this is opt-in.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        metavar="N",
        help="probe only the first N edges (both directions); 0 means all",
    )
    parser.add_argument(
        "--corpus",
        action="store_true",
        help="restrict to edges with at least one endpoint named somewhere in "
        "data/ (all 15 CVs and 5 JDs), so the probe covers only relations the "
        "corpus actually exercises",
    )
    args = parser.parse_args()

    settings: Settings = get_settings()
    graph = load_ontology(tuple(settings.ontology_packs))
    keep = corpus_nodes(graph) if args.corpus else None
    cases = probes(graph, keep)
    if args.limit:
        cases = cases[: args.limit * 2]

    names = list(APPROACHES) if args.approach == "all" else [args.approach]
    if not args.include_networked:
        names = [name for name in names if name not in NETWORKED]

    out = sys.stderr if args.json else sys.stdout
    scope = (
        f" (restricted to the {len(keep)} nodes named in data/)" if keep else ""
    )
    print(
        f"\n=== asymmetry probe: {len(cases)} directed cases from "
        f"{len(cases) // 2} hard edges{scope} ===\n",
        file=out,
    )
    print(
        "  forward  CV holds the descendant, JD wants the ancestor  -> should MATCH",
        file=out,
    )
    print(
        "  reverse  CV holds the ancestor, JD wants the descendant  -> should NOT",
        file=out,
    )
    print(file=out)
    print(
        f"{'approach':<20}{'accuracy':>10}{'fwd match':>11}{'rev match':>11}"
        f"{'separated':>11}{'asym scores':>13}",
        file=out,
    )

    rows = []
    for name in names:
        row = evaluate(name, graph, cases)
        rows.append(row)
        asym = (
            f"{row['asymmetric_scores']}/{row['symmetry_checked']}"
            if "asymmetric_scores" in row
            else "n/a"
        )
        print(
            f"{name:<20}{row['accuracy']:>9.1%}"
            f"{row['forward_matched']:>7}/{row['pairs']:<3}"
            f"{row['reverse_matched']:>7}/{row['pairs']:<3}"
            f"{row['separated']:>11}{asym:>13}",
            file=out,
        )

    ceiling = lexical_ceiling(graph)
    # Derived, never hardcoded: a literal count here goes stale the moment the ontology
    # grows, and would contradict the table above it.
    cosine = next((r for r in rows if r["approach"] == "embedding"), None)
    cosine_count = (
        f"{cosine['asymmetric_scores']}/{cosine['symmetry_checked']}"
        if cosine and "asymmetric_scores" in cosine
        else "nearly every pair"
    )
    print(
        "\n  separated   = forward matches minus reverse matches: how many pairs the",
        file=out,
    )
    print("                approach actually told apart.", file=out)
    print(
        "  asym scores = pairs whose RAW score differed between the two directions.",
        file=out,
    )
    print(
        "                A HIGH count is not evidence of understanding. Cosine scores",
        file=out,
    )
    print(
        f"                differ on {cosine_count} purely because the CV side carries an",
        file=out,
    )
    print(
        "                evidence sentence the JD side does not -- by ~0.001, often",
        file=out,
    )
    print(
        "                favouring the wrong direction. Read it next to 'separated':",
        file=out,
    )
    print(
        "                many differing scores and few separated pairs means the",
        file=out,
    )
    print("                asymmetry is template noise, not the relation.", file=out)
    print(
        f"\n  LEXICAL CEILING: {ceiling}/{len(cases) // 2} "
        f"({ceiling / (len(cases) // 2):.1%}) of these edges have the parent label",
        file=out,
    )
    print(
        "  spelled out inside the child label (Neural Network inside Convolutional",
        file=out,
    )
    print(
        "  Neural Network). That is the most ANY surface-form method can separate,",
        file=out,
    )
    print(
        "  computed from the graph. The other "
        f"{len(cases) // 2 - ceiling} are semantic relations with no",
        file=out,
    )
    print(
        "  shared tokens -- PyTorch to Python, SHAP to interpretability -- and no",
        file=out,
    )
    print(
        "  amount of string processing recovers what the surface form omits.", file=out
    )
    print(
        "\n  NOTE: ground truth is the ontology's own edge set, so its score is",
        file=out,
    )
    print(
        "  near-tautological and is NOT the finding. The finding is that the", file=out
    )
    print(
        "  baselines are capped at the lexical ceiling while the graph is not.",
        file=out,
    )

    if args.json:
        print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
