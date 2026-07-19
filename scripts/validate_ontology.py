"""Validate a skill ontology and print its shape.

Every check this runs is a hard error inside `knowledge.loader`; this script just
gives them a CLI so they can run in CI and during authoring, where the stats matter
as much as the pass/fail. The same checks run in the test suite against the shipped
ontology, so a bad edge cannot reach main by skipping this script.

    uv run python scripts/validate_ontology.py
    uv run python scripts/validate_ontology.py --file tests/fixtures/ontology.tiny.yaml
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from knowledge import OntologyError, SkillGraph, load_ontology, load_ontology_files


def _report(graph: SkillGraph) -> None:
    by_category: dict[str, int] = defaultdict(int)
    for node_id in graph.node_ids:
        by_category[graph.node(node_id).category.value] += 1

    by_kind: dict[str, int] = defaultdict(int)
    for edge in graph.edges:
        by_kind[edge.kind.value] += 1

    print(f"OK: {len(graph)} nodes, {len(graph.edges)} edges")
    print("  nodes by category")
    for category, count in sorted(by_category.items()):
        print(f"    {category:<12} {count:>4}")
    print("  edges by kind")
    for kind, count in sorted(by_kind.items()):
        print(f"    {kind:<12} {count:>4}")

    # The closure width is the number to watch while authoring: it creeps up one
    # careless edge at a time, and the hard cap only fires once it is already wrong.
    widest = sorted(
        ((len(graph.implied_by(n)), n) for n in graph.node_ids), reverse=True
    )[:5]
    print("  widest implication closures")
    for count, node_id in widest:
        print(f"    {node_id:<24} implies {count:>3}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--packs",
        nargs="+",
        default=["core", "mldl"],
        help="named packs from src/knowledge/data/",
    )
    parser.add_argument(
        "--file",
        type=Path,
        nargs="+",
        help="validate explicit YAML paths instead of named packs",
    )
    args = parser.parse_args()

    try:
        graph = (
            load_ontology_files(tuple(args.file))
            if args.file
            else load_ontology(tuple(args.packs))
        )
    except OntologyError as exc:
        print(f"FAIL: {exc}")
        return 1

    _report(graph)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
