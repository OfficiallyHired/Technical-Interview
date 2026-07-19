"""The Phase 2 handoff contract.

Nothing consumes `CandidateProfile` yet -- `src/retrieval/`, `src/orchestration/`,
`src/evaluation/` and `src/report/` are all empty stubs. That is exactly why this file
exists: without a test that builds the whole object, a field can change type at one end
and nothing notices. It already happened once during the v2 migration, where
`interview_focus_topics` kept its old `list[str]` annotation while everything feeding it
had moved on, and only the type checker caught it.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core import (
    AlignmentAnalysis,
    CVAnalysis,
    CandidateProfile,
    InterviewTopic,
    JDRequirement,
    JDRequirements,
    MatchEvidenceKind,
    MatchProvenance,
    MatchStatus,
    RequirementMatch,
    ResolutionMethod,
    SkillCategory,
    TopicSource,
)


@pytest.fixture
def profile() -> CandidateProfile:
    requirement = JDRequirement(
        text="Strong PyTorch experience",
        topic="PyTorch",
        category=SkillCategory.FRAMEWORK,
        must_have=True,
        weight=1.0,
    )
    return CandidateProfile(
        cv_analysis=CVAnalysis(professional_summary="ML engineer.", skills=[]),
        jd_requirements=JDRequirements(
            role_title="ML Engineer", requirements=[requirement]
        ),
        alignment=AlignmentAnalysis(
            matches=[
                RequirementMatch(
                    requirement=requirement,
                    confidence=0.9,
                    provenance=MatchProvenance(
                        kind=MatchEvidenceKind.PREREQ_IMPLIED,
                        requirement_node="python",
                        evidence_node="pytorch",
                        path=["pytorch", "python"],
                        hops=1,
                        resolution_method=ResolutionMethod.LEXICAL,
                    ),
                    status=MatchStatus.MATCHED,
                )
            ],
            overall_score=72.5,
            must_have_coverage=1.0,
            nice_to_have_coverage=0.5,
            seniority_note="the candidate is one level below the role",
            ontology_coverage=0.9,
        ),
        interview_focus_topics=[
            InterviewTopic(
                topic="Kubernetes",
                node_id="kubernetes",
                source=TopicSource.PARTIAL_REQ,
                priority=0.85,
                rationale="partial match: docker -> kubernetes (associated, 1 hop(s))",
            )
        ],
    )


def test_contract_version_is_two(profile: CandidateProfile) -> None:
    assert profile.schema_version == "2.0"


def test_topics_are_structured_not_strings(profile: CandidateProfile) -> None:
    topic = profile.interview_focus_topics[0]
    assert isinstance(topic, InterviewTopic)
    assert topic.node_id == "kubernetes"
    assert topic.source is TopicSource.PARTIAL_REQ


def test_bare_strings_are_rejected_as_topics(profile: CandidateProfile) -> None:
    """The v1 shape must not silently round-trip through the v2 contract."""
    payload = profile.model_dump()
    payload["interview_focus_topics"] = ["Kubernetes"]
    with pytest.raises(ValidationError):
        CandidateProfile.model_validate(payload)


def test_alignment_surfaces_seniority_and_coverage(profile: CandidateProfile) -> None:
    """Both were computed and discarded under v1."""
    assert profile.alignment.seniority_note is not None
    assert profile.alignment.ontology_coverage == 0.9


def test_provenance_survives_serialisation(profile: CandidateProfile) -> None:
    """Phase 2 receives JSON, so the reasoning has to survive the round trip."""
    restored = CandidateProfile.model_validate_json(profile.model_dump_json())
    provenance = restored.alignment.matches[0].provenance

    assert provenance.path == ["pytorch", "python"]
    assert provenance.kind is MatchEvidenceKind.PREREQ_IMPLIED
    assert provenance.explanation == "pytorch -> python (prereq_implied, 1 hop(s))"


def test_explanation_is_serialised_not_just_computed(
    profile: CandidateProfile,
) -> None:
    """A consumer reading the JSON should not have to reimplement the formatting."""
    payload = profile.model_dump()
    assert "explanation" in payload["alignment"]["matches"][0]["provenance"]


def test_confidence_is_bounded(profile: CandidateProfile) -> None:
    payload = profile.model_dump()
    payload["alignment"]["matches"][0]["confidence"] = 1.4
    with pytest.raises(ValidationError):
        CandidateProfile.model_validate(payload)


def test_priority_is_bounded(profile: CandidateProfile) -> None:
    payload = profile.model_dump()
    payload["interview_focus_topics"][0]["priority"] = 2.0
    with pytest.raises(ValidationError):
        CandidateProfile.model_validate(payload)


def test_provenance_defaults_are_safe() -> None:
    """A row constructed without provenance must still be readable, not crash."""
    blank = MatchProvenance()
    assert blank.kind is MatchEvidenceKind.NONE
    assert blank.explanation == "no related skill in the candidate's profile"
