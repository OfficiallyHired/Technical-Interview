"""Integrity and traversal tests for the ontology loader and SkillGraph.

The loader tests are really a data linter: they assert that malformed ontologies fail
loudly at load rather than producing a graph that still loads, still scores, and is
wrong. Each one is paired with the specific silent failure it prevents.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from knowledge import (
    EdgeKind,
    OntologyError,
    SkillGraph,
    load_ontology_files,
    normalize,
    variants,
)


def _write_pack(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "ontology.bad.yaml"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Edge direction -- the convention everything else rests on
# ---------------------------------------------------------------------------


def test_implied_by_follows_hard_edges_forward(tiny_graph: SkillGraph) -> None:
    """Holding PyTorch implies Python. This is the direction convention, asserted."""
    implied = tiny_graph.implied_by("pytorch")

    assert "python" in implied
    assert implied["python"].hops == 1
    assert implied["python"].path == ("pytorch", "python")
    assert implied["python"].dominant_kind is EdgeKind.PREREQ


def test_implication_is_transitive_and_records_the_chain(tiny_graph: SkillGraph) -> None:
    implied = tiny_graph.implied_by("transformers")

    assert implied["machine_learning"].path == (
        "transformers",
        "nlp",
        "machine_learning",
    )
    assert implied["machine_learning"].hops == 2
    # The chain mixes broader with broader, so it is not a pure prerequisite claim.
    assert implied["machine_learning"].dominant_kind is EdgeKind.BROADER


def test_implied_by_excludes_the_node_itself(tiny_graph: SkillGraph) -> None:
    """An explicitly held skill is not 'inferred'; the scorer treats them differently."""
    assert "pytorch" not in tiny_graph.implied_by("pytorch")


def test_specializations_satisfy_a_requirement(tiny_graph: SkillGraph) -> None:
    """Pandas satisfies 'data analysis' -- holding a descendant is sufficient."""
    assert "pandas" in tiny_graph.specializations_of("data_analysis")
    assert "numpy" in tiny_graph.specializations_of("data_analysis")


def test_holding_an_ancestor_does_not_satisfy_the_specific_skill(
    tiny_graph: SkillGraph,
) -> None:
    """The asymmetry, stated directly: it cuts one way only.

    Machine learning generalizes deep learning, so someone who lists only "machine
    learning" must NOT come out matched on a deep learning requirement.
    """
    assert "deep_learning" in tiny_graph.specializations_of("machine_learning")
    assert "machine_learning" not in tiny_graph.specializations_of("deep_learning")
    assert "machine_learning" in tiny_graph.generalizations_of("deep_learning")


def test_max_hops_bounds_the_closure(tiny_graph: SkillGraph) -> None:
    near = tiny_graph.implied_by("transformers", max_hops=1)
    assert set(near) == {"pytorch", "nlp"}


# ---------------------------------------------------------------------------
# Association -- one hop, never closed over
# ---------------------------------------------------------------------------


def test_associates_are_symmetric_and_one_hop(tiny_graph: SkillGraph) -> None:
    """Docker <-> Kubernetes, but Docker must not reach machine_learning via MLflow."""
    assert "docker" in tiny_graph.associates_of("kubernetes")
    assert "kubernetes" in tiny_graph.associates_of("docker")

    assert "mlflow" in tiny_graph.associates_of("docker")
    # mlflow --enhances--> machine_learning exists, but association is not transitive.
    assert "machine_learning" not in tiny_graph.associates_of("docker")


def test_soft_edges_never_enter_the_implication_closure(tiny_graph: SkillGraph) -> None:
    """Regression: Kubernetes must never *imply* Docker, only associate with it."""
    assert "docker" not in tiny_graph.implied_by("kubernetes")


def test_unrelated_nodes_share_no_relationship(tiny_graph: SkillGraph) -> None:
    """Regression for the bug that motivated the rewrite: Docker <- MySQL is a GAP.

    Cosine ranked this pair above a genuine partial. Structurally there is simply no
    relationship of any kind, and no threshold is involved in saying so.
    """
    assert "docker" not in tiny_graph.implied_by("mysql")
    assert "mysql" not in tiny_graph.specializations_of("docker")
    assert "docker" not in tiny_graph.associates_of("mysql")


# ---------------------------------------------------------------------------
# Integrity checks -- each prevents one silent failure
# ---------------------------------------------------------------------------


def test_shipped_fixture_loads_clean(tiny_graph: SkillGraph) -> None:
    assert len(tiny_graph) == 20
    assert "pytorch" in tiny_graph
    assert tiny_graph.node("pytorch").label == "PyTorch"


def test_cycle_in_hard_edges_is_rejected(tmp_path: Path) -> None:
    """Transitive closure over a cycle never terminates meaningfully."""
    path = _write_pack(
        tmp_path,
        """
        version: 1
        pack: bad
        nodes:
          - {id: a, label: A, category: concept, definition: "First."}
          - {id: b, label: B, category: concept, definition: "Second."}
        edges:
          - {from: a, to: b, kind: broader, note: "a is a b."}
          - {from: b, to: a, kind: broader, note: "b is an a."}
        """,
    )
    with pytest.raises(OntologyError, match="DAG"):
        load_ontology_files((path,))


def test_alias_claimed_by_two_nodes_is_rejected(tmp_path: Path) -> None:
    """A collision makes lexical resolution depend on dict ordering."""
    path = _write_pack(
        tmp_path,
        """
        version: 1
        pack: bad
        nodes:
          - {id: python, label: Python, category: language, definition: "A language.",
             aliases: [py]}
          - {id: pypy, label: PyPy, category: tool, definition: "An interpreter.",
             aliases: [py]}
        edges: []
        """,
    )
    with pytest.raises(OntologyError, match="more than one node"):
        load_ontology_files((path,))


def test_dangling_edge_endpoint_is_rejected(tmp_path: Path) -> None:
    path = _write_pack(
        tmp_path,
        """
        version: 1
        pack: bad
        nodes:
          - {id: a, label: A, category: concept, definition: "First."}
        edges:
          - {from: a, to: ghost, kind: prereq, note: "a needs ghost."}
        """,
    )
    with pytest.raises(OntologyError, match="undefined nodes"):
        load_ontology_files((path,))


def test_hard_edge_without_a_note_is_rejected(tmp_path: Path) -> None:
    """The note is the review artifact for edges that propagate transitively."""
    path = _write_pack(
        tmp_path,
        """
        version: 1
        pack: bad
        nodes:
          - {id: a, label: A, category: concept, definition: "First."}
          - {id: b, label: B, category: concept, definition: "Second."}
        edges:
          - {from: a, to: b, kind: prereq}
        """,
    )
    with pytest.raises(OntologyError, match="note"):
        load_ontology_files((path,))


def test_soft_edge_needs_no_note(tmp_path: Path) -> None:
    path = _write_pack(
        tmp_path,
        """
        version: 1
        pack: ok
        nodes:
          - {id: a, label: A, category: concept, definition: "First."}
          - {id: b, label: B, category: concept, definition: "Second."}
        edges:
          - {from: a, to: b, kind: co_occurs}
        """,
    )
    assert len(load_ontology_files((path,))) == 2


def test_runaway_closure_is_rejected(tmp_path: Path) -> None:
    """One careless edge to a near-universal root inflates every score, quietly."""
    nodes = "\n".join(
        f"          - {{id: n{i}, label: N{i}, category: concept, "
        f'definition: "Node {i}."}}'
        for i in range(20)
    )
    # A single chain 20 deep: n0 implies all 19 others, well past the cap.
    edges = "\n".join(
        f"          - {{from: n{i}, to: n{i + 1}, kind: prereq, "
        f'note: "n{i} needs n{i + 1}."}}'
        for i in range(19)
    )
    path = _write_pack(tmp_path, f"version: 1\npack: bad\nnodes:\n{nodes}\nedges:\n{edges}\n")
    with pytest.raises(OntologyError, match="closure exceeds"):
        load_ontology_files((path,))


def test_bad_node_id_is_rejected(tmp_path: Path) -> None:
    path = _write_pack(
        tmp_path,
        """
        version: 1
        pack: bad
        nodes:
          - {id: "Deep Learning", label: DL, category: domain, definition: "A field."}
        edges: []
        """,
    )
    with pytest.raises(OntologyError, match="slug"):
        load_ontology_files((path,))


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    """extra='forbid': a typo'd key in the YAML is an authoring bug, not a comment."""
    path = _write_pack(
        tmp_path,
        """
        version: 1
        pack: bad
        nodes:
          - {id: a, label: A, category: concept, definition: "First.", alias: [x]}
        edges: []
        """,
    )
    with pytest.raises(OntologyError):
        load_ontology_files((path,))


# ---------------------------------------------------------------------------
# Normalization -- the loader and resolver must agree on these exactly
# ---------------------------------------------------------------------------


def test_separator_variants_are_generated() -> None:
    assert variants("scikit-learn") == ("scikit-learn", "scikit learn", "scikitlearn")


def test_cpp_never_strips_down_to_c() -> None:
    """The guard that stops every C++ requirement resolving to the C language node."""
    assert variants("C++") == ("c++",)
    assert "c" not in variants("C++")


def test_normalize_folds_case_and_whitespace() -> None:
    assert normalize("  PyTorch\tLightning ") == "pytorch lightning"


# ---------------------------------------------------------------------------
# Centrality -- ordering signal for interview topics
# ---------------------------------------------------------------------------


def test_foundational_nodes_outrank_niche_ones(tiny_graph: SkillGraph) -> None:
    """Python is depended on by much of the graph; MLflow by none of it."""
    assert tiny_graph.centrality("python") > tiny_graph.centrality("mlflow")
    assert tiny_graph.centrality("machine_learning") > tiny_graph.centrality("transformers")
