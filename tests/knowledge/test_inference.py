"""Inference and status-mapping tests against the 20-node fixture.

Held-set assertions use exact equality rather than membership. A subset assertion
still passes when one careless edge doubles the closure -- which is the failure this
whole design is most exposed to -- so it has to be the exact set or it is not a test.
"""

from __future__ import annotations

import pytest

from core import MatchEvidenceKind, MatchStatus, Settings, SkillDepth
from knowledge import (
    SkillClaim,
    SkillGraph,
    build_held_skills,
    classify_requirement,
)


@pytest.fixture
def inference_settings() -> Settings:
    """Inference knobs pinned, so a developer's .env cannot move the assertions."""
    return Settings(
        inference_max_hops=3,
        inference_matched_max_hops=1,
        inference_hop_decay=0.8,
        must_have_requires_explicit=True,
    )


def _held(graph: SkillGraph, settings: Settings, *claims: SkillClaim):
    return build_held_skills(graph, list(claims), settings)


def _classify(
    graph: SkillGraph,
    settings: Settings,
    requirement: str,
    *claims: SkillClaim,
    must_have: bool = False,
):
    return classify_requirement(
        graph,
        _held(graph, settings, *claims),
        requirement,
        must_have=must_have,
        settings=settings,
    )


# ---------------------------------------------------------------------------
# Held-set construction
# ---------------------------------------------------------------------------


def test_explicit_claim_entails_its_closure_exactly(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    held = _held(tiny_graph, inference_settings, SkillClaim("pytorch"))

    assert set(held.explicit) == {"pytorch"}
    assert set(held.inferred) == {
        "python",
        "deep_learning",
        "linear_algebra",
        "machine_learning",
        "statistics",
    }


def test_inferred_confidence_decays_with_distance(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    held = _held(
        tiny_graph,
        inference_settings,
        SkillClaim("pytorch", SkillDepth.EXPERT_SIGNAL),
    )

    assert held.explicit["pytorch"].confidence == pytest.approx(1.0)
    assert held.inferred["python"].confidence == pytest.approx(0.8)  # 1 hop
    assert held.inferred["machine_learning"].confidence == pytest.approx(0.64)  # 2 hops


def test_max_hops_bounds_the_held_set(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    shallow = inference_settings.model_copy(update={"inference_max_hops": 1})
    held = build_held_skills(tiny_graph, [SkillClaim("transformers")], shallow)

    assert set(held.inferred) == {"pytorch", "nlp"}


def test_explicit_claim_is_never_downgraded_to_an_inference(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    """Python is entailed by PyTorch, but it was also listed outright."""
    held = _held(
        tiny_graph, inference_settings, SkillClaim("pytorch"), SkillClaim("python")
    )

    assert "python" in held.explicit
    assert "python" not in held.inferred

    python_held = held.get("python")
    assert python_held is not None
    assert python_held.is_explicit is True


def test_stronger_evidence_wins_when_a_skill_is_claimed_twice(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    """The same node arrives from both the skills list and a project's technologies."""
    held = _held(
        tiny_graph,
        inference_settings,
        SkillClaim("docker", SkillDepth.MENTIONED, claimed_only=True),
        SkillClaim("docker", SkillDepth.EXPERT_SIGNAL),
    )

    assert held.explicit["docker"].confidence == pytest.approx(1.0)
    assert held.explicit["docker"].demonstrated is True


def test_unknown_nodes_are_ignored(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    held = _held(tiny_graph, inference_settings, SkillClaim("laravel"))
    assert not held.explicit and not held.inferred


# ---------------------------------------------------------------------------
# The three regressions that motivated the rewrite
# ---------------------------------------------------------------------------


def test_pytorch_satisfies_a_python_requirement(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    verdict = _classify(tiny_graph, inference_settings, "python", SkillClaim("pytorch"))

    assert verdict.status is MatchStatus.MATCHED
    assert verdict.kind is MatchEvidenceKind.PREREQ_IMPLIED
    assert verdict.path == ("pytorch", "python")
    assert verdict.hops == 1


def test_docker_experience_only_partially_covers_kubernetes(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    """Cosine ranked this a match. It is adjacency, and adjacency caps at PARTIAL."""
    verdict = _classify(
        tiny_graph, inference_settings, "kubernetes", SkillClaim("docker")
    )

    assert verdict.status is MatchStatus.PARTIAL
    assert verdict.kind is MatchEvidenceKind.ASSOCIATED
    assert verdict.evidence_node == "docker"


def test_mysql_does_not_cover_docker(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    """The pair that outscored a genuine partial under cosine. No relationship: GAP."""
    verdict = _classify(tiny_graph, inference_settings, "docker", SkillClaim("mysql"))

    assert verdict.status is MatchStatus.GAP
    assert verdict.kind is MatchEvidenceKind.NONE
    assert verdict.evidence_node is None


# ---------------------------------------------------------------------------
# The asymmetry
# ---------------------------------------------------------------------------


def test_specialization_satisfies_a_general_requirement(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    """Pandas satisfies "data analysis" -- holding a descendant is sufficient."""
    verdict = _classify(
        tiny_graph, inference_settings, "data_analysis", SkillClaim("pandas")
    )

    assert verdict.status is MatchStatus.MATCHED
    assert verdict.kind is MatchEvidenceKind.SPECIALIZATION


def test_generalization_does_not_satisfy_a_specific_requirement(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    """The mirror image, and the entire point of the module.

    Holding "machine learning" says nothing about whether the candidate has ever
    trained a network. Symmetric cosine cannot tell these two tests apart.
    """
    verdict = _classify(
        tiny_graph, inference_settings, "deep_learning", SkillClaim("machine_learning")
    )

    assert verdict.status is MatchStatus.PARTIAL
    assert verdict.kind is MatchEvidenceKind.GENERALIZATION
    assert verdict.evidence_node == "machine_learning"


def test_asymmetry_holds_in_both_directions_for_the_same_pair(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    forward = _classify(
        tiny_graph, inference_settings, "machine_learning", SkillClaim("deep_learning")
    )
    backward = _classify(
        tiny_graph, inference_settings, "deep_learning", SkillClaim("machine_learning")
    )

    assert forward.status is MatchStatus.MATCHED
    assert backward.status is MatchStatus.PARTIAL


# ---------------------------------------------------------------------------
# Evidence quality gates
# ---------------------------------------------------------------------------


def test_explicit_but_unevidenced_claim_caps_at_partial(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    verdict = _classify(
        tiny_graph,
        inference_settings,
        "pytorch",
        SkillClaim("pytorch", SkillDepth.MENTIONED, claimed_only=True),
    )

    assert verdict.status is MatchStatus.PARTIAL
    assert verdict.kind is MatchEvidenceKind.EXPLICIT


def test_unevidenced_claim_cannot_subsume_a_subtree(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    """Listing an unevidenced root must not hand over everything beneath it."""
    verdict = _classify(
        tiny_graph,
        inference_settings,
        "python",
        SkillClaim("pytorch", SkillDepth.MENTIONED, claimed_only=True),
    )

    assert verdict.status is MatchStatus.PARTIAL


def test_distant_entailment_caps_at_partial(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    """A two-hop chain is sound but weak: BERT => NLP => ML is not ML fundamentals."""
    verdict = _classify(
        tiny_graph, inference_settings, "machine_learning", SkillClaim("transformers")
    )

    assert verdict.status is MatchStatus.PARTIAL
    assert verdict.hops == 2


def test_must_have_rejects_prereq_only_evidence(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    """PyTorch entails Python; it does not prove the candidate writes good Python."""
    optional = _classify(
        tiny_graph, inference_settings, "python", SkillClaim("pytorch")
    )
    required = _classify(
        tiny_graph, inference_settings, "python", SkillClaim("pytorch"), must_have=True
    )

    assert optional.status is MatchStatus.MATCHED
    assert required.status is MatchStatus.PARTIAL
    assert required.kind is MatchEvidenceKind.PREREQ_IMPLIED


def test_must_have_still_accepts_a_specialization(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    """The rule is scoped to prerequisites on purpose.

    Holding Pandas really does satisfy a data-analysis must-have; the doubt about
    prerequisite entailment does not apply to subsumption.
    """
    verdict = _classify(
        tiny_graph,
        inference_settings,
        "data_analysis",
        SkillClaim("pandas"),
        must_have=True,
    )

    assert verdict.status is MatchStatus.MATCHED
    assert verdict.kind is MatchEvidenceKind.SPECIALIZATION


def test_must_have_rule_can_be_disabled(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    lenient = inference_settings.model_copy(
        update={"must_have_requires_explicit": False}
    )
    verdict = _classify(
        tiny_graph, lenient, "python", SkillClaim("pytorch"), must_have=True
    )

    assert verdict.status is MatchStatus.MATCHED


# ---------------------------------------------------------------------------
# Determinism and reporting
# ---------------------------------------------------------------------------


def test_classification_is_order_independent(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    """Provenance must not depend on the order skills happened to be listed in."""
    claims = [SkillClaim("pytorch"), SkillClaim("pandas"), SkillClaim("scikit_learn")]

    first = classify_requirement(
        tiny_graph,
        build_held_skills(tiny_graph, claims, inference_settings),
        "python",
        settings=inference_settings,
    )
    second = classify_requirement(
        tiny_graph,
        build_held_skills(tiny_graph, list(reversed(claims)), inference_settings),
        "python",
        settings=inference_settings,
    )

    assert first == second


def test_unresolved_requirement_node_is_a_gap(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    verdict = _classify(tiny_graph, inference_settings, "laravel", SkillClaim("pytorch"))
    assert verdict.status is MatchStatus.GAP


def test_verdict_explains_itself(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    """The string that replaces `similarity=0.42` in the narrative prompt."""
    verdict = _classify(tiny_graph, inference_settings, "python", SkillClaim("pytorch"))
    assert verdict.explanation == "pytorch -> python (prereq_implied, 1 hop(s))"

    gap = _classify(tiny_graph, inference_settings, "docker", SkillClaim("mysql"))
    assert gap.explanation == "no related skill in the candidate's profile"


def test_adding_a_skill_never_weakens_a_verdict(
    tiny_graph: SkillGraph, inference_settings: Settings
) -> None:
    """Monotonicity: more evidence must never produce a worse status.

    Catches dedup and preference bugs in the closure, where a newly added weak claim
    could otherwise displace a stronger inferred path for the same node.
    """
    rank = {MatchStatus.GAP: 0, MatchStatus.PARTIAL: 1, MatchStatus.MATCHED: 2}
    requirements = ["python", "data_analysis", "machine_learning", "deep_learning"]
    additions = [
        SkillClaim("pandas"),
        SkillClaim("pytorch"),
        SkillClaim("scikit_learn", SkillDepth.MENTIONED, claimed_only=True),
        SkillClaim("mysql"),
    ]

    claims: list[SkillClaim] = []
    previous = {name: 0 for name in requirements}
    for addition in additions:
        claims.append(addition)
        held = build_held_skills(tiny_graph, claims, inference_settings)
        for name in requirements:
            current = rank[
                classify_requirement(
                    tiny_graph, held, name, settings=inference_settings
                ).status
            ]
            assert current >= previous[name], f"{name} regressed after {addition}"
            previous[name] = current
