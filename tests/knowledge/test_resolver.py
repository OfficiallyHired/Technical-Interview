"""Resolver tests, weighted toward the ways a resolver goes confidently wrong.

A resolver that maps 95% of terms correctly and the remaining 5% to a plausible-looking
neighbour is worse than one that refuses on the 5%, because a wrong node produces a
wrong status with full provenance and no warning. So most of what follows asserts
*refusal*, not resolution.
"""

from __future__ import annotations

import numpy as np
import pytest

from core import ResolutionMethod, SkillCategory, Settings
from knowledge import Resolver, SkillGraph, embedding_text
from tests.conftest import FakeEmbeddings


@pytest.fixture
def lexical_resolver(tiny_graph: SkillGraph, settings: Settings) -> Resolver:
    """No embedding backend at all -- proves the lexical layer stands alone."""
    return Resolver(tiny_graph, embeddings=None, settings=settings)


# ---------------------------------------------------------------------------
# Exact lexical resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("surface", "expected"),
    [
        ("PyTorch", "pytorch"),
        ("pytorch", "pytorch"),
        ("torch", "pytorch"),
        ("py-torch", "pytorch"),
        ("  PyTorch  ", "pytorch"),
        ("scikit-learn", "scikit_learn"),
        ("scikit learn", "scikit_learn"),
        ("sklearn", "scikit_learn"),
        ("SKLearn", "scikit_learn"),
        ("Python", "python"),
        ("python3", "python"),
        ("K8s", "kubernetes"),
        ("Deep Learning", "deep_learning"),
        ("neural networks", "deep_learning"),
        ("NLP", "nlp"),
    ],
)
def test_lexical_resolution(
    lexical_resolver: Resolver, surface: str, expected: str
) -> None:
    found = lexical_resolver.resolve(surface)
    assert found.node_id == expected
    assert found.method is ResolutionMethod.LEXICAL


def test_cpp_does_not_collapse_onto_c(lexical_resolver: Resolver) -> None:
    """The variant guard, end to end.

    Stripping non-alphanumerics from "C++" yields "c". Without the minimum-length rule
    in normalization.py that would claim the C language node, mis-resolving every C++
    requirement permanently and invisibly.
    """
    assert lexical_resolver.resolve("C++").node_id == "cpp"
    assert lexical_resolver.resolve("cpp").node_id == "cpp"
    assert lexical_resolver.resolve("C").node_id == "c"


# ---------------------------------------------------------------------------
# Framing removal and containment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("surface", "expected"),
    [
        ("Experience with Docker", "docker"),
        ("experience in Kubernetes", "kubernetes"),
        ("Strong Python", "python"),
        ("proficiency in SQL", "sql"),
        ("hands-on experience with PyTorch", "pytorch"),
        ("5+ years of experience with Python", "python"),
        ("Deep Learning experience", "deep_learning"),
        ("knowledge of pandas", "pandas"),
    ],
)
def test_framing_is_stripped_before_lookup(
    lexical_resolver: Resolver, surface: str, expected: str
) -> None:
    found = lexical_resolver.resolve(surface)
    assert found.node_id == expected
    assert found.method in {
        ResolutionMethod.LEXICAL,
        ResolutionMethod.LEXICAL_SUBSTRING,
    }


def test_containment_prefers_the_longest_match(lexical_resolver: Resolver) -> None:
    found = lexical_resolver.resolve("PyTorch for computer vision pipelines")
    assert found.node_id == "pytorch"
    assert found.method is ResolutionMethod.LEXICAL_SUBSTRING


def test_containment_requires_whole_tokens(lexical_resolver: Resolver) -> None:
    """An alias buried inside a longer word is a false positive, not a hit.

    "torch" is an alias of PyTorch; "torchbearer" is not a mention of it.
    """
    assert not lexical_resolver.resolve("torchbearer ceremony").resolved
    assert not lexical_resolver.resolve("mlflowchart").resolved


def test_containment_treats_punctuation_as_a_token_boundary(
    lexical_resolver: Resolver,
) -> None:
    """Hyphens separate tokens, so an alias adjacent to one is a genuine mention."""
    assert lexical_resolver.resolve("cpython-internals-hacking").node_id == "python"


# ---------------------------------------------------------------------------
# Refusal -- the behaviour that matters most
# ---------------------------------------------------------------------------


def test_out_of_domain_term_is_unresolved_not_guessed(
    lexical_resolver: Resolver,
) -> None:
    """Laravel is absent from an ML/DL ontology. It must resolve to nothing.

    The old scorer's characteristic failure was assigning such a term to whatever
    happened to be nearest. Refusing routes it to the capped fallback path instead,
    where the worst outcome is an extra interview question.
    """
    found = lexical_resolver.resolve("Laravel")
    assert found.node_id is None
    assert found.method is ResolutionMethod.UNRESOLVED
    assert not found.resolved


def test_empty_surface_is_unresolved(lexical_resolver: Resolver) -> None:
    assert not lexical_resolver.resolve("   ").resolved


def test_embedding_path_refuses_when_nothing_is_close(
    tiny_graph: SkillGraph, settings: Settings
) -> None:
    """Unlisted texts are near-orthogonal, so no node clears the threshold."""
    resolver = Resolver(tiny_graph, FakeEmbeddings(), settings)
    found = resolver.resolve("Laravel")
    assert found.node_id is None
    assert found.method is ResolutionMethod.UNRESOLVED


def test_embedding_path_refuses_when_two_nodes_tie(
    tiny_graph: SkillGraph, settings: Settings
) -> None:
    """The margin gate, isolated.

    The query sits equidistant between Docker and Kubernetes -- both far above the
    accept threshold. A threshold-only resolver would take the arbitrary winner. This
    one must refuse, because the embedder has demonstrably not discriminated.
    """
    overrides = {
        embedding_text(tiny_graph, "docker"): [1.0, 0.0],
        embedding_text(tiny_graph, "kubernetes"): [0.0, 1.0],
        "container orchestration": [1.0, 1.0],  # exactly between the two
    }
    resolver = Resolver(tiny_graph, FakeEmbeddings(overrides), settings)

    found = resolver.resolve("container orchestration")
    assert found.node_id is None
    assert found.method is ResolutionMethod.UNRESOLVED
    # It got close -- roughly cos(45 deg) to both -- and still refused.
    assert found.score is not None and found.score > settings.resolver_accept_threshold


def test_embedding_path_accepts_a_clear_winner(
    tiny_graph: SkillGraph, settings: Settings
) -> None:
    overrides = {
        embedding_text(tiny_graph, "docker"): [1.0, 0.0],
        "OCI image tooling": [0.99, 0.14],  # unambiguously nearest Docker
    }
    resolver = Resolver(tiny_graph, FakeEmbeddings(overrides), settings)

    found = resolver.resolve("OCI image tooling")
    assert found.node_id == "docker"
    assert found.method is ResolutionMethod.EMBEDDING
    assert found.score is not None and found.score >= settings.resolver_accept_threshold


def test_category_mismatch_raises_the_bar(
    tiny_graph: SkillGraph, settings: Settings
) -> None:
    """A borderline hit that also disagrees on category is rejected.

    Same query and same vectors; only the caller's expectation changes. This is what
    replaces the old same_category_bonus -- agreement gates acceptance rather than
    adding free score.
    """
    overrides = {
        embedding_text(tiny_graph, "docker"): [1.0, 0.0],
        "borderline term": [0.965, 0.262],  # ~0.965 cosine to docker
    }
    resolver = Resolver(tiny_graph, FakeEmbeddings(overrides), settings)

    tuned = settings.model_copy(
        update={
            "resolver_accept_threshold": 0.95,
            "resolver_cross_category_penalty": 0.04,
        }
    )
    strict = Resolver(tiny_graph, FakeEmbeddings(overrides), tuned)

    # Docker is a TOOL. Matching hint -> accepted; conflicting hint -> refused.
    assert resolver.resolve("borderline term", SkillCategory.TOOL).node_id == "docker"
    assert not strict.resolve("borderline term", SkillCategory.LANGUAGE).resolved


def test_embedding_disabled_keeps_the_pipeline_deterministic(
    tiny_graph: SkillGraph, settings: Settings
) -> None:
    """The determinism claim, demonstrated: zero embedding calls, lexical still works."""
    backend = FakeEmbeddings()
    resolver = Resolver(
        tiny_graph,
        backend,
        settings.model_copy(update={"enable_embedding_resolution": False}),
    )

    assert resolver.resolve("PyTorch").node_id == "pytorch"
    assert not resolver.resolve("Laravel").resolved
    assert backend.calls == []


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------


def test_batch_preserves_order_and_length(lexical_resolver: Resolver) -> None:
    requests: list[tuple[str, SkillCategory | None, str]] = [
        ("PyTorch", None, ""),
        ("Laravel", None, ""),
        ("pandas", None, ""),
        ("", None, ""),
        ("Docker", None, ""),
    ]
    found = lexical_resolver.resolve_many(requests)

    assert len(found) == len(requests)
    assert [item.node_id for item in found] == [
        "pytorch",
        None,
        "pandas",
        None,
        "docker",
    ]


def test_batch_embeds_leftovers_in_one_call(
    tiny_graph: SkillGraph, settings: Settings
) -> None:
    """Lexically resolved terms must never reach the embedding backend."""
    backend = FakeEmbeddings()
    resolver = Resolver(tiny_graph, backend, settings)

    resolver.resolve_many(
        [
            ("PyTorch", None, ""),
            ("Laravel", None, ""),
            ("pandas", None, ""),
            ("Symfony", None, ""),
        ]
    )

    # One call to build node vectors, one for the two unresolved queries.
    assert len(backend.calls) == 2
    assert len(backend.calls[0]) == len(tiny_graph)
    assert backend.calls[1] == ["Laravel", "Symfony"]


# ---------------------------------------------------------------------------
# Node vector cache
# ---------------------------------------------------------------------------


def test_node_vectors_are_cached_across_resolvers(
    tiny_graph: SkillGraph, settings: Settings
) -> None:
    first = FakeEmbeddings()
    Resolver(tiny_graph, first, settings).resolve("Laravel")
    assert len(first.calls) == 2  # node vectors + the query

    second = FakeEmbeddings()
    Resolver(tiny_graph, second, settings).resolve("Symfony")
    # The .npz written by the first resolver is reused: only the query is embedded.
    assert len(second.calls) == 1
    assert second.calls[0] == ["Symfony"]


def test_cache_is_keyed_so_a_model_change_rebuilds(
    tiny_graph: SkillGraph, settings: Settings
) -> None:
    """A cache built under one embedding model must never be served to another."""
    from knowledge import cache_path

    first = cache_path(tiny_graph, settings)
    other = cache_path(
        tiny_graph, settings.model_copy(update={"embedding_model": "some-other-model"})
    )
    assert first != other


def test_row_order_matches_node_ids(
    tiny_graph: SkillGraph, settings: Settings
) -> None:
    """Row misalignment resolves every skill to the wrong node without erroring."""
    from knowledge import build_node_vectors

    overrides = {embedding_text(tiny_graph, "pytorch"): [1.0, 0.0]}
    vectors = build_node_vectors(tiny_graph, FakeEmbeddings(overrides), settings)

    assert vectors.shape[0] == len(tiny_graph)
    row = tiny_graph.node_ids.index("pytorch")
    assert np.isclose(vectors[row][0], 1.0)
