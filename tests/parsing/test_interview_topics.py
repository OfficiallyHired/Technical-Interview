"""Interview topic derivation: what gets probed, in what order, and why.

Ordering here decides how scarce interview minutes are spent, so it is arithmetic over
established facts rather than a model's opinion. These tests pin the ordering rules and
the provenance that travels with each topic to Phase 2.
"""

from __future__ import annotations

import pytest

from core import (
    CVAnalysis,
    JDRequirement,
    JDRequirements,
    MatchEvidenceKind,
    MatchProvenance,
    MatchStatus,
    RequirementMatch,
    Settings,
    SkillCategory,
    SkillDepth,
    SkillEvidence,
    TopicSource,
)
from knowledge import SkillGraph
from parsing import derive_interview_focus_topics


@pytest.fixture
def topic_settings() -> Settings:
    return Settings(max_focus_topics=10)


def _match(
    topic: str,
    status: MatchStatus,
    *,
    must_have: bool = False,
    weight: float = 1.0,
    node_id: str | None = None,
    category: SkillCategory = SkillCategory.FRAMEWORK,
) -> RequirementMatch:
    return RequirementMatch(
        requirement=JDRequirement(
            text=f"Experience with {topic}",
            topic=topic,
            category=category,
            must_have=must_have,
            weight=weight,
        ),
        confidence=0.5,
        provenance=MatchProvenance(
            kind=MatchEvidenceKind.ASSOCIATED if status is MatchStatus.PARTIAL else MatchEvidenceKind.NONE,
            requirement_node=node_id,
            evidence_node="docker" if status is MatchStatus.PARTIAL else None,
            path=["docker", node_id] if status is MatchStatus.PARTIAL and node_id else [],
            hops=1 if status is MatchStatus.PARTIAL else 0,
        ),
        status=status,
    )


def _cv(*skills: SkillEvidence) -> CVAnalysis:
    return CVAnalysis(professional_summary="Engineer.", skills=list(skills))


def _jd(*, domain_focus: list[str] | None = None) -> JDRequirements:
    return JDRequirements(
        role_title="ML Engineer",
        requirements=[],
        domain_focus=domain_focus or [],
    )


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def test_matched_requirements_are_not_probed(topic_settings: Settings) -> None:
    """A satisfied requirement is not a question. Interview time is the scarce input."""
    matches = [_match("PyTorch", MatchStatus.MATCHED, must_have=True)]
    assert derive_interview_focus_topics(_cv(), _jd(), matches, topic_settings) == []


def test_partial_outranks_gap(topic_settings: Settings) -> None:
    """The core ordering rule.

    A gap is close to known -- no evidence, and a question mostly confirms that. A
    partial is genuinely ambiguous, so a question there buys the most information.
    """
    matches = [
        _match("Kubernetes", MatchStatus.GAP, must_have=True),
        _match("Airflow", MatchStatus.PARTIAL, must_have=True),
    ]
    topics = derive_interview_focus_topics(_cv(), _jd(), matches, topic_settings)

    assert [t.topic for t in topics] == ["Airflow", "Kubernetes"]
    assert topics[0].source is TopicSource.PARTIAL_REQ
    assert topics[1].source is TopicSource.GAP_REQ


def test_must_have_outranks_nice_to_have_of_the_same_kind(
    topic_settings: Settings,
) -> None:
    matches = [
        _match("Airflow", MatchStatus.PARTIAL, must_have=False),
        _match("Kubernetes", MatchStatus.PARTIAL, must_have=True),
    ]
    topics = derive_interview_focus_topics(_cv(), _jd(), matches, topic_settings)

    assert [t.topic for t in topics] == ["Kubernetes", "Airflow"]
    assert topics[0].priority > topics[1].priority


def test_jd_weight_discounts_but_does_not_collapse(topic_settings: Settings) -> None:
    """Even a lightly weighted must-have is still a must-have."""
    matches = [
        _match("Heavy", MatchStatus.PARTIAL, must_have=True, weight=1.0),
        _match("Light", MatchStatus.PARTIAL, must_have=True, weight=0.1),
    ]
    topics = derive_interview_focus_topics(_cv(), _jd(), matches, topic_settings)

    assert [t.topic for t in topics] == ["Heavy", "Light"]
    assert topics[1].priority > 0.4  # discounted, not buried


def test_unevidenced_claims_are_queued_for_verification(
    topic_settings: Settings,
) -> None:
    """A specific checkable assertion the candidate made. Cheap to verify, so ask."""
    cv = _cv(
        SkillEvidence(
            name="Kubernetes",
            category=SkillCategory.FRAMEWORK,
            evidence_snippet="",
            depth=SkillDepth.MENTIONED,
            claimed_only=True,
        )
    )
    jd = JDRequirements(
        role_title="ML Engineer",
        requirements=[
            JDRequirement(
                text="Kubernetes in production",
                topic="Kubernetes",
                category=SkillCategory.FRAMEWORK,
                must_have=True,
                weight=1.0,
            )
        ],
    )
    topics = derive_interview_focus_topics(cv, jd, [], topic_settings)

    assert [t.source for t in topics] == [TopicSource.CLAIMED_ONLY]
    assert topics[0].rationale == "listed on the CV with no supporting evidence"


def test_seniority_topics_appear_only_when_under_levelled(
    topic_settings: Settings,
) -> None:
    """Regression: this path was unreachable before, because the pipeline never passed
    the flag. Both branches are pinned so it cannot silently die again."""
    without = derive_interview_focus_topics(_cv(), _jd(), [], topic_settings)
    assert without == []

    with_flag = derive_interview_focus_topics(
        _cv(), _jd(), [], topic_settings, is_under_levelled=True
    )
    assert {t.source for t in with_flag} == {TopicSource.SENIORITY}
    assert len(with_flag) == 2


def test_domain_focus_fills_remaining_slots(topic_settings: Settings) -> None:
    topics = derive_interview_focus_topics(
        _cv(), _jd(domain_focus=["recommender systems"]), [], topic_settings
    )
    assert [t.source for t in topics] == [TopicSource.DOMAIN_FOCUS]


# ---------------------------------------------------------------------------
# Provenance carried to Phase 2
# ---------------------------------------------------------------------------


def test_topic_carries_its_ontology_node(topic_settings: Settings) -> None:
    """Phase 2 can retrieve by node instead of fuzzy-matching a string."""
    matches = [_match("Kubernetes", MatchStatus.PARTIAL, node_id="kubernetes")]
    topics = derive_interview_focus_topics(_cv(), _jd(), matches, topic_settings)

    assert topics[0].node_id == "kubernetes"


def test_partial_topic_explains_itself(topic_settings: Settings) -> None:
    matches = [_match("Kubernetes", MatchStatus.PARTIAL, node_id="kubernetes")]
    topics = derive_interview_focus_topics(_cv(), _jd(), matches, topic_settings)

    assert topics[0].rationale.startswith("partial match:")
    assert "docker -> kubernetes" in topics[0].rationale


def test_centrality_breaks_ties_toward_foundational_gaps(
    tiny_graph: SkillGraph, topic_settings: Settings
) -> None:
    """Two otherwise identical gaps: the one more of the graph depends on goes first."""
    matches = [
        _match("MLflow", MatchStatus.GAP, must_have=True, node_id="mlflow"),
        _match("Python", MatchStatus.GAP, must_have=True, node_id="python"),
    ]
    topics = derive_interview_focus_topics(
        _cv(), _jd(), matches, topic_settings, graph=tiny_graph
    )

    assert [t.topic for t in topics] == ["Python", "MLflow"]


def test_centrality_cannot_reorder_classes(
    tiny_graph: SkillGraph, topic_settings: Settings
) -> None:
    """A central gap must still not outrank a partial. Centrality tie-breaks; it does
    not promote across source classes."""
    matches = [
        _match("Python", MatchStatus.GAP, must_have=True, node_id="python"),
        _match("MLflow", MatchStatus.PARTIAL, must_have=True, node_id="mlflow"),
    ]
    topics = derive_interview_focus_topics(
        _cv(), _jd(), matches, topic_settings, graph=tiny_graph
    )

    assert [t.topic for t in topics] == ["MLflow", "Python"]


# ---------------------------------------------------------------------------
# Ranking mechanics
# ---------------------------------------------------------------------------


def test_ordering_is_independent_of_input_order(topic_settings: Settings) -> None:
    matches = [
        _match("Alpha", MatchStatus.PARTIAL, must_have=True),
        _match("Beta", MatchStatus.GAP, must_have=True),
        _match("Gamma", MatchStatus.PARTIAL, must_have=False),
    ]
    forward = derive_interview_focus_topics(_cv(), _jd(), matches, topic_settings)
    reverse = derive_interview_focus_topics(
        _cv(), _jd(), list(reversed(matches)), topic_settings
    )
    assert [t.topic for t in forward] == [t.topic for t in reverse]


def test_priority_is_monotonically_non_increasing(topic_settings: Settings) -> None:
    matches = [
        _match("Alpha", MatchStatus.PARTIAL, must_have=True),
        _match("Beta", MatchStatus.GAP, must_have=True),
        _match("Gamma", MatchStatus.GAP, must_have=False, weight=0.2),
    ]
    topics = derive_interview_focus_topics(_cv(), _jd(), matches, topic_settings)
    priorities = [t.priority for t in topics]
    assert priorities == sorted(priorities, reverse=True)


def test_list_is_truncated_to_the_configured_maximum() -> None:
    settings = Settings(max_focus_topics=3)
    matches = [
        _match(f"Topic{index}", MatchStatus.PARTIAL, must_have=True)
        for index in range(10)
    ]
    assert len(derive_interview_focus_topics(_cv(), _jd(), matches, settings)) == 3


def test_restatements_are_dropped_keeping_the_higher_ranked(
    topic_settings: Settings,
) -> None:
    matches = [
        _match("Kubernetes", MatchStatus.PARTIAL, must_have=True),
        _match("Kubernetes deployment", MatchStatus.GAP, must_have=True),
    ]
    topics = derive_interview_focus_topics(_cv(), _jd(), matches, topic_settings)

    assert [t.topic for t in topics] == ["Kubernetes"]


def test_priority_stays_within_bounds(topic_settings: Settings) -> None:
    matches = [_match("Python", MatchStatus.PARTIAL, must_have=True, weight=1.0)]
    topics = derive_interview_focus_topics(_cv(), _jd(), matches, topic_settings)
    assert 0.0 <= topics[0].priority <= 1.0
