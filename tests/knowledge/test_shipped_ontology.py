"""Integrity and coverage tests for the ontology that actually ships.

The highest-value tests in the suite, and really a data linter. Every check here runs
against the real `ontology.core.yaml` + `ontology.mldl.yaml`, on every edit, and each
one catches a class of error that is otherwise invisible until it silently mis-scores
a candidate: a cycle, a duplicated alias, an edge to a near-universal root.

`load_ontology` already raises on the structural faults, so several of these assert
that loading succeeds at all. The rest pin behaviour a curator could plausibly break
while the file still loads clean.
"""

from __future__ import annotations

import pytest

from core import MatchStatus, Settings
from knowledge import (
    MAX_IMPLICATION_CLOSURE,
    EdgeKind,
    Resolver,
    SkillClaim,
    SkillGraph,
    build_held_skills,
    classify_requirement,
    load_ontology,
)


@pytest.fixture(scope="module")
def shipped() -> SkillGraph:
    return load_ontology(("core", "mldl"))


@pytest.fixture
def lexical_settings() -> Settings:
    """No embedding fallback: every assertion below must hold on aliases alone."""
    return Settings(
        enable_embedding_resolution=False,
        inference_max_hops=3,
        inference_matched_max_hops=1,
        must_have_requires_explicit=True,
    )


@pytest.fixture
def resolver(shipped: SkillGraph, lexical_settings: Settings) -> Resolver:
    return Resolver(shipped, None, lexical_settings)


# ---------------------------------------------------------------------------
# Structural integrity
# ---------------------------------------------------------------------------


def test_shipped_ontology_loads(shipped: SkillGraph) -> None:
    """Covers the DAG check, alias uniqueness, dangling edges and the closure cap.

    All four are hard errors inside the loader, so reaching this assertion at all
    means the shipped graph is structurally sound.
    """
    assert len(shipped) > 150
    assert len(shipped.edges) > 150


def test_closure_stays_well_under_the_cap(shipped: SkillGraph) -> None:
    """Headroom, not just compliance.

    The loader fails at the cap; this fails earlier, while there is still room to
    think. A pack sitting at 15/15 is one reasonable-looking edge from breaking, and
    the breaking edge will not be the wrong one.
    """
    widest = max(
        (len(shipped.implied_by(node_id)), node_id) for node_id in shipped.node_ids
    )
    assert widest[0] <= MAX_IMPLICATION_CLOSURE - 2, f"{widest[1]} implies {widest[0]}"


def test_hard_edges_all_carry_a_justification(shipped: SkillGraph) -> None:
    """The review artifact. Enforced at load, asserted here against the real file."""
    unjustified = [
        f"{edge.from_id} --{edge.kind.value}--> {edge.to_id}"
        for edge in shipped.edges
        if edge.kind.is_hard and not edge.note
    ]
    assert unjustified == []


def test_every_node_has_a_real_definition(shipped: SkillGraph) -> None:
    """Definitions are embedded for the resolver fallback, so restating the label
    would make the vector useless. Catches the laziest authoring failure."""
    lazy = [
        node_id
        for node_id in shipped.node_ids
        if (node := shipped.node(node_id)).definition.strip().rstrip(".").casefold()
        == node.label.casefold()
        or len(node.definition) < 25
    ]
    assert lazy == []


def test_no_non_language_node_is_isolated(shipped: SkillGraph) -> None:
    """An edgeless node inherits and confers nothing -- it can only match explicitly.

    Standalone *languages* are legitimate: nothing in an ML ontology requires Rust or
    Bash, so matching them exactly or not at all is the correct behaviour. A
    framework, concept or domain with no edges is different -- it always means a
    forgotten prereq or broader edge, and the symptom is a skill that silently stops
    entailing anything.
    """
    isolated = [
        node_id
        for node_id in shipped.node_ids
        if shipped.node(node_id).category.value != "language"
        and not shipped.implied_by(node_id)
        and not shipped.specializations_of(node_id)
        and not shipped.associates_of(node_id)
    ]
    assert isolated == [], f"isolated non-language nodes: {sorted(isolated)}"


# ---------------------------------------------------------------------------
# Resolution against the real corpus
# ---------------------------------------------------------------------------

# Every skill named in the SKILLS section of the three sample CVs. These are the
# highest-precision input the resolver ever sees, and anything less than full coverage
# here means the ontology has a hole on the demand side.
_CV_SKILLS = [
    "Python", "PyTorch", "Hugging Face Transformers", "scikit-learn", "NumPy",
    "pandas", "SQL", "Docker", "FastAPI", "Git", "TensorFlow", "Kubernetes",
    "OpenCV", "TensorRT", "CUDA", "scikit-image", "Excel", "Power BI",
    "machine learning", "deep learning",
]


@pytest.mark.parametrize("surface", _CV_SKILLS)
def test_every_sample_cv_skill_resolves(resolver: Resolver, surface: str) -> None:
    found = resolver.resolve(surface)
    assert found.resolved, f"{surface!r} is unresolved; the ontology needs an alias"


@pytest.mark.parametrize(
    ("surface", "expected"),
    [
        ("PyTorch", "pytorch"),
        ("torch", "pytorch"),
        ("sklearn", "scikit_learn"),
        ("scikit-learn", "scikit_learn"),
        ("k8s", "kubernetes"),
        ("BERT", "bert"),
        ("LLM", "large_language_model"),
        ("RAG", "retrieval_augmented_generation"),
        ("NER", "named_entity_recognition"),
        ("CNN", "convolutional_neural_network"),
        ("k-fold", "cross_validation"),
        ("LoRA", "llm_fine_tuning"),
        ("gradient boosted trees", "gradient_boosting"),
        ("tree ensembles", "gradient_boosting"),
        ("quantisation", "quantization"),
        ("containerisation", "docker"),
        ("Postgres", "postgresql"),
    ],
)
def test_common_surface_forms_land_on_the_right_node(
    resolver: Resolver, surface: str, expected: str
) -> None:
    assert resolver.resolve(surface).node_id == expected


@pytest.mark.parametrize(
    "surface",
    [
        "Laravel",       # out of domain entirely
        "Symfony",
        "mentoring junior engineers",  # a soft skill, not a technical one
        "stakeholder management",
    ],
)
def test_out_of_domain_terms_are_refused(resolver: Resolver, surface: str) -> None:
    """Refusal is correct behaviour. These route to the capped fallback, not a guess."""
    assert not resolver.resolve(surface).resolved


def test_cpp_still_does_not_collapse_onto_c(resolver: Resolver) -> None:
    """Both nodes exist in the shipped graph, so the variant guard matters here."""
    assert resolver.resolve("C++").node_id == "cpp"
    assert resolver.resolve("C").node_id == "c_language"


# ---------------------------------------------------------------------------
# Domain reasoning on the real graph
# ---------------------------------------------------------------------------


def _verdict(
    graph: SkillGraph,
    settings: Settings,
    requirement: str,
    *claims: str,
    must_have: bool = False,
):
    held = build_held_skills(graph, [SkillClaim(c) for c in claims], settings)
    return classify_requirement(
        graph, held, requirement, must_have=must_have, settings=settings
    )


def test_pytorch_implies_python_on_the_real_graph(
    shipped: SkillGraph, lexical_settings: Settings
) -> None:
    verdict = _verdict(shipped, lexical_settings, "python", "pytorch")
    assert verdict.status is MatchStatus.MATCHED
    assert verdict.path == ("pytorch", "python")


def test_bert_implies_nlp_and_transformers(
    shipped: SkillGraph, lexical_settings: Settings
) -> None:
    implied = shipped.implied_by("bert")
    assert "transformer_architecture" in implied
    assert "nlp" in implied
    assert "deep_learning" in implied
    assert "machine_learning" in implied


def test_pandas_satisfies_a_data_analysis_requirement(
    shipped: SkillGraph, lexical_settings: Settings
) -> None:
    assert (
        _verdict(shipped, lexical_settings, "data_analysis", "pandas").status
        is MatchStatus.MATCHED
    )


def test_holding_ml_does_not_satisfy_deep_learning(
    shipped: SkillGraph, lexical_settings: Settings
) -> None:
    """The asymmetry, on the shipped graph. Omar's CV lists both as bare claims."""
    verdict = _verdict(shipped, lexical_settings, "deep_learning", "machine_learning")
    assert verdict.status is MatchStatus.PARTIAL


def test_unrelated_tools_share_nothing(
    shipped: SkillGraph, lexical_settings: Settings
) -> None:
    assert (
        _verdict(shipped, lexical_settings, "docker", "mysql").status is MatchStatus.GAP
    )


def test_kubernetes_and_docker_remain_associates(
    shipped: SkillGraph, lexical_settings: Settings
) -> None:
    verdict = _verdict(shipped, lexical_settings, "kubernetes", "docker")
    assert verdict.status is MatchStatus.PARTIAL


def test_association_never_enters_the_implication_closure(
    shipped: SkillGraph,
) -> None:
    """Association is not transitive. Closing over it on a 186-node graph would
    connect most of it to most of the rest within two hops."""
    assert "docker" not in shipped.implied_by("kubernetes")
    assert "docker" not in shipped.implied_by("mlops")


def test_no_hard_edge_crosses_into_association_semantics(
    shipped: SkillGraph,
) -> None:
    """Spot-check the edge kinds most likely to be miscategorised by a curator.

    Kubernetes does not *require* Docker (containerd and CRI-O exist), and TensorFlow
    is not a kind of PyTorch. Both mistakes would look plausible in a diff and would
    silently promote adjacency to entailment.
    """
    hard_pairs = {
        (edge.from_id, edge.to_id)
        for edge in shipped.edges
        if edge.kind.is_hard
    }
    assert ("kubernetes", "docker") not in hard_pairs
    assert ("tensorflow", "pytorch") not in hard_pairs
    assert ("pytorch", "tensorflow") not in hard_pairs


def test_frameworks_declare_their_language(shipped: SkillGraph) -> None:
    """A Python library that does not entail Python is a missing prereq edge, and it
    is the single most common thing to forget when adding a framework node."""
    for node_id in ("pytorch", "tensorflow", "scikit_learn", "numpy", "opencv", "jax"):
        implied = shipped.implied_by(node_id)
        assert "python" in implied, f"{node_id} does not imply python"


def test_shipped_graph_has_no_broader_edge_into_a_language(
    shipped: SkillGraph,
) -> None:
    """`broader` into a language means "X is a kind of Python", which is never true;
    the relationship is always prereq. Catches a direction/kind mix-up."""
    languages = {
        node_id
        for node_id in shipped.node_ids
        if shipped.node(node_id).category.value == "language"
    }
    wrong = [
        f"{edge.from_id} --broader--> {edge.to_id}"
        for edge in shipped.edges
        if edge.kind is EdgeKind.BROADER and edge.to_id in languages
    ]
    assert wrong == []
