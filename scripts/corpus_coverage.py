"""How much of the shipped Ontology is literally named across the whole corpus.

The graded matrix covers three CVs. This asks a different, corpus-wide question
that needs no model at all: of the 446 concepts in the graph, how many are named
outright in each of the 15 CVs and 5 JDs in data/ -- including the nine
real-world CVs the ontology was never tuned against.

Method: the document text comes from parsing.CV.extractors.extract (the shipped
extractor), and a node counts as named when any of its surface variants -- label
and aliases, expanded through knowledge.normalization.variants, the same
inflection logic the resolver uses -- occurs whole-word in the normalized text.

Read it as a LOWER BOUND on coverage and nothing more. It credits a concept only
where the document spells it out, so a CV that demonstrates deployment without
ever writing "deployment" scores nothing for it; that gap is exactly what the
graph traversal exists to close. Variants shorter than MIN_CONTAINMENT_LENGTH
are skipped, so single-letter labels cannot manufacture hits.

Deterministic: zero LLM calls, zero network.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

from check_matrix import REPO_ROOT
from corpus import is_cv

from core import get_settings
from core.schemas.constants import MIN_CONTAINMENT_LENGTH
from knowledge import load_ontology, normalize, variants
from parsing.CV.extractors import ExtractionError, extract

CV_DIRS = ("generated_cvs", "real_world_cvs")
JD_DIR = "jd_samples"


def surface_patterns(graph) -> dict[str, re.Pattern[str]]:
    """One whole-word alternation per node over all of its usable variants."""
    patterns: dict[str, re.Pattern[str]] = {}
    for node_id in graph.node_ids:
        node = graph.node(node_id)
        forms = {
            variant
            for surface in (node.label, *node.aliases)
            for variant in variants(surface)
            if len(variant) >= MIN_CONTAINMENT_LENGTH
        }
        if forms:
            alternation = "|".join(
                re.escape(f) for f in sorted(forms, key=len, reverse=True)
            )
            patterns[node_id] = re.compile(rf"(?<!\w)(?:{alternation})(?!\w)")
    return patterns


def named_nodes(text: str, patterns: dict[str, re.Pattern[str]]) -> set[str]:
    haystack = normalize(text)
    return {node_id for node_id, rx in patterns.items() if rx.search(haystack)}


def documents() -> list[tuple[str, str, Path]]:
    docs = []
    for folder in CV_DIRS:
        docs += [
            (folder, p.stem, p)
            for p in sorted((REPO_ROOT / "data" / folder).glob("*.pdf"))
            if is_cv(p)
        ]
    docs += [
        (JD_DIR, p.stem, p)
        for p in sorted((REPO_ROOT / "data" / JD_DIR).glob("*.txt"))
    ]
    return docs


def read(path: Path, settings) -> str:
    if path.suffix.lower() == ".txt":
        return path.read_text(encoding="utf-8")
    try:
        return extract(path, settings).extracted_text
    except ExtractionError:
        return ""


def main() -> int:
    settings = get_settings()
    graph = load_ontology(tuple(settings.ontology_packs))
    patterns = surface_patterns(graph)
    print(f"ontology: {len(graph)} nodes, {len(patterns)} with a usable surface form\n")

    rows = []
    print(f"{'set':<16}{'document':<30}{'chars':>8}{'nodes named':>13}{'coverage':>10}")
    for folder, stem, path in documents():
        text = read(path, settings)
        hits = named_nodes(text, patterns)
        rows.append(
            {
                "set": folder,
                "document": stem,
                "chars": len(text),
                "named": len(hits),
                "nodes": sorted(hits),
            }
        )
        print(
            f"{folder:<16}{stem:<30}{len(text):>8}{len(hits):>13}"
            f"{len(hits) / len(graph):>9.1%}"
        )

    print()
    union_all: set[str] = set()
    for folder in (*CV_DIRS, JD_DIR):
        group = [r for r in rows if r["set"] == folder]
        union = set().union(*(set(r["nodes"]) for r in group))
        union_all |= union
        counts = sorted(r["named"] for r in group)
        print(
            f"{folder:<16} n={len(group):<3} named per doc min/median/max = "
            f"{counts[0]}/{counts[len(counts) // 2]}/{counts[-1]}   "
            f"union = {len(union)} nodes ({len(union) / len(graph):.1%})"
        )
    print(
        f"\ncorpus union: {len(union_all)}/{len(graph)} nodes "
        f"({len(union_all) / len(graph):.1%}) named at least once"
    )

    real = [r for r in rows if r["set"] == "real_world_cvs"]
    generated = [r for r in rows if r["set"] == "generated_cvs"]
    real_union = set().union(*(set(r["nodes"]) for r in real))
    gen_union = set().union(*(set(r["nodes"]) for r in generated))
    print(
        f"named only by the real-world CVs, never by the generated ones: "
        f"{len(real_union - gen_union)} nodes"
    )
    print(
        f"named by every one of the {len(real)} real-world CVs: "
        f"{len(set.intersection(*(set(r['nodes']) for r in real)))} nodes"
    )

    categories = Counter(
        graph.node(node_id).category.value for node_id in sorted(real_union)
    )
    print("\nreal-world CV union by node category")
    for category, count in categories.most_common():
        print(f"  {category:<12}{count:>5}")

    (REPO_ROOT / "data" / "corpus_coverage.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
