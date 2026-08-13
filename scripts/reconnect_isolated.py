"""Reconnect the 24 isolated CSO nodes by appending a `broader` edge to a base parent.

Parses the exported Neo4j CSV for the isolated ids, then appends one hard edge per
node from the isolated CSO node to a hand-picked parent in core/mldl/genai. Parents
are chosen so the child's implication closure stays under the loader's limit --
notably `agentic_rag` goes to `large_language_model`, not `retrieval_augmented_generation`,
which already sits at the closure ceiling.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

CSV = Path("neo4j_query_table_data_2026-8-7.csv")
CSO = Path("src/knowledge/data/ontology.cso.yaml")

# isolated CSO node id -> parent (verified to exist in core/mldl/genai; parent
# closure low enough that child closure = parent + 1 stays <= 15).
PARENTS: dict[str, str] = {
    "abstracting_and_indexing": "information_retrieval",
    "agentic_rag": "large_language_model",  # NOT rag: rag is at the closure ceiling
    "bayesian_estimation": "statistics",
    "bayesian_filtering": "statistics",
    "biomedical_text_mining": "nlp",
    "cross_language_information_retrieval": "information_retrieval",
    "deep_belief_networks": "neural_network",
    "dependency_parsing": "nlp",
    "information_extraction": "nlp",
    "information_retrieval_technology": "information_retrieval",
    "language_identification": "nlp",
    "lexical_database": "nlp",
    "lexical_semantics": "nlp",
    "machine_translations": "nlp",
    "maximum_entropy_models": "machine_learning",
    "mcmc_method": "statistics",
    "n_gram_language_models": "nlp",
    "parse_trees": "nlp",
    "parsing_algorithm": "nlp",
    "part_of_speech": "nlp",
    "prior_information": "statistics",
    "pseudo_relevance_feedback": "information_retrieval",
    "relevance_models": "information_retrieval",
    "semantic_similarity": "nlp",
}

PARENT_LABEL: dict[str, str] = {
    "information_retrieval": "Information Retrieval",
    "large_language_model": "Large Language Model",
    "statistics": "Statistics",
    "nlp": "Natural Language Processing",
    "neural_network": "Neural Network",
    "machine_learning": "Machine Learning",
}


def _q(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def main() -> int:
    ids = re.findall(
        r"id:\s*([a-z0-9_]+),\s*category:", CSV.read_text(encoding="utf-8")
    )
    assert len(ids) == 24, f"expected 24 isolated ids, parsed {len(ids)}: {ids}"
    assert set(ids) == set(PARENTS), f"CSV/mapping mismatch: {set(ids) ^ set(PARENTS)}"

    labels = {n["id"]: n["label"] for n in yaml.safe_load(CSO.read_text())["nodes"]}
    missing = [cid for cid in ids if cid not in labels]
    assert not missing, f"ids not present in ontology.cso.yaml: {missing}"

    lines: list[str] = []
    for cid in ids:
        parent = PARENTS[cid]
        note = (
            f"Reconnects isolated CSO node: {labels[cid]} is a specific topic "
            f"within {PARENT_LABEL[parent]}."
        )
        lines += [
            f"  - from: {cid}",
            f"    to: {parent}",
            "    kind: broader",
            f"    note: {_q(note)}",
        ]
    with CSO.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"appended {len(ids)} broader edges reconnecting isolated nodes to {CSO}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
