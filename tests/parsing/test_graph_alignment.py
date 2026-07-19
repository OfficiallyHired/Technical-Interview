"""End-to-end alignment over the 20-node fixture. No LLM, no embedding server.

Covers the plumbing the pure inference tests cannot reach: row ordering against the
requirement list, duration routing, project-technology claims, unresolved accounting,
and the scoring arithmetic on a real table.
"""

from __future__ import annotations

import pytest

from core import (
    CVAnalysis,
    JDRequirement,
    JDRequirements,
    MatchEvidenceKind,
    MatchStatus,
    Project,
    ResolutionMethod,
    Settings,
    SkillCategory,
    SkillDepth,
    SkillEvidence,
)
from knowledge import SkillGraph
from parsing import compute_graph_alignment


@pytest.fixture
def graph_settings() -> Settings:
    return Settings(
        alignment_engine="graph",
        enable_embedding_resolution=False,  # fully deterministic: no backend at all
        inference_max_hops=3,
        inference_matched_max_hops=1,
        must_have_requires_explicit=True,
        unresolved_status_ceiling=MatchStatus.PARTIAL,
        must_have_multiplier=2.0,
        duration_partial_ratio=0.7,
    )


def _skill(
    name: str,
    category: SkillCategory = SkillCategory.FRAMEWORK,
    *,
    evidence: str = "Built and shipped it in production.",
    depth: SkillDepth = SkillDepth.HANDS_ON,
    claimed_only: bool = False,
) -> SkillEvidence:
    return SkillEvidence(
        name=name,
        category=category,
        evidence_snippet=evidence,
        depth=depth,
        claimed_only=claimed_only,
    )


def _cv(**overrides) -> CVAnalysis:
    base = {
        "professional_summary": "ML engineer.",
        "skills": [],
        "projects": [],
        "years_of_experience": 5.0,
    }
    return CVAnalysis(**{**base, **overrides})


def _requirement(
    text: str,
    topic: str,
    category: SkillCategory = SkillCategory.FRAMEWORK,
    *,
    must_have: bool = False,
    weight: float = 1.0,
) -> JDRequirement:
    return JDRequirement(
        text=text, topic=topic, category=category, must_have=must_have, weight=weight
    )


def _jd(*requirements: JDRequirement) -> JDRequirements:
    return JDRequirements(
        role_title="ML Engineer", requirements=list(requirements)
    )


def _align(graph: SkillGraph, settings: Settings, cv: CVAnalysis, jd: JDRequirements):
    return compute_graph_alignment(cv, jd, None, settings, graph)


# ---------------------------------------------------------------------------
# Row ordering and structure
# ---------------------------------------------------------------------------


def test_rows_line_up_with_requirements(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    """Skill and duration rows are scored on separate paths and re-interleaved.

    A misordering here would attach every verdict to the wrong requirement while
    everything still typechecks and the score still looks plausible.
    """
    jd = _jd(
        _requirement("Python", "Python", SkillCategory.LANGUAGE),
        _requirement("5+ years of experience", "experience", SkillCategory.CONCEPT),
        _requirement("Docker", "Docker", SkillCategory.TOOL),
        _requirement("3 years with deep learning", "tenure", SkillCategory.DOMAIN),
        _requirement("pandas", "pandas"),
    )
    result = _align(tiny_graph, graph_settings, _cv(skills=[_skill("Python")]), jd)

    assert [m.requirement.topic for m in result.table.matches] == [
        "Python",
        "experience",
        "Docker",
        "tenure",
        "pandas",
    ]


def test_empty_jd_produces_an_empty_table(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    result = _align(tiny_graph, graph_settings, _cv(), _jd())
    assert result.table.matches == []
    assert result.table.overall_score == 0.0


# ---------------------------------------------------------------------------
# Duration routing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("years", "expected"),
    [
        (6.0, MatchStatus.MATCHED),  # exceeds
        (5.0, MatchStatus.MATCHED),  # exactly meets
        (3.5, MatchStatus.PARTIAL),  # 0.70 ratio, at the boundary
        (2.0, MatchStatus.GAP),  # 0.40 ratio
        (None, MatchStatus.GAP),  # CV states no tenure
    ],
)
def test_duration_rows_bypass_the_graph(
    tiny_graph: SkillGraph,
    graph_settings: Settings,
    years: float | None,
    expected: MatchStatus,
) -> None:
    jd = _jd(_requirement("5+ years of ML experience", "experience", SkillCategory.DOMAIN))
    result = _align(tiny_graph, graph_settings, _cv(years_of_experience=years), jd)

    assert result.table.matches[0].status is expected
    assert result.verdicts["5+ years of ML experience"].kind is MatchEvidenceKind.DURATION


def test_duration_row_is_not_counted_as_unresolved(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    """Tenure is never a graph term, so it must not depress ontology coverage."""
    jd = _jd(_requirement("5+ years of experience", "experience", SkillCategory.DOMAIN))
    result = _align(tiny_graph, graph_settings, _cv(), jd)

    assert result.unresolved_requirements == ()
    assert result.ontology_coverage == 1.0


# ---------------------------------------------------------------------------
# Graph-decided rows
# ---------------------------------------------------------------------------


def test_prerequisite_is_inferred_from_a_listed_framework(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    jd = _jd(_requirement("Python", "Python", SkillCategory.LANGUAGE))
    result = _align(tiny_graph, graph_settings, _cv(skills=[_skill("PyTorch")]), jd)

    assert result.table.matches[0].status is MatchStatus.MATCHED
    verdict = result.verdicts["Python"]
    assert verdict.kind is MatchEvidenceKind.PREREQ_IMPLIED
    assert verdict.path == ("pytorch", "python")


def test_specialization_satisfies_a_broad_requirement(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    jd = _jd(_requirement("Data analysis", "Data Analysis", SkillCategory.DOMAIN))
    result = _align(tiny_graph, graph_settings, _cv(skills=[_skill("pandas")]), jd)

    assert result.table.matches[0].status is MatchStatus.MATCHED
    assert result.verdicts["Data analysis"].kind is MatchEvidenceKind.SPECIALIZATION


def test_adjacent_technology_does_not_match(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    """The Kubernetes<-Docker regression, through the full pipeline."""
    jd = _jd(_requirement("Kubernetes", "Kubernetes", SkillCategory.TOOL))
    result = _align(tiny_graph, graph_settings, _cv(skills=[_skill("Docker")]), jd)

    assert result.table.matches[0].status is MatchStatus.PARTIAL
    assert result.verdicts["Kubernetes"].kind is MatchEvidenceKind.ASSOCIATED


def test_unrelated_technology_is_a_gap(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    """The Docker<-MySQL regression, through the full pipeline."""
    jd = _jd(_requirement("Docker", "Docker", SkillCategory.TOOL))
    result = _align(tiny_graph, graph_settings, _cv(skills=[_skill("MySQL")]), jd)

    assert result.table.matches[0].status is MatchStatus.GAP
    assert result.table.matches[0].matched_evidence is None


def test_matched_row_names_the_skill_behind_it(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    jd = _jd(_requirement("PyTorch", "PyTorch"))
    result = _align(tiny_graph, graph_settings, _cv(skills=[_skill("PyTorch")]), jd)

    evidence = result.table.matches[0].matched_evidence
    assert evidence is not None and evidence.name == "PyTorch"


# ---------------------------------------------------------------------------
# Project technologies as claims
# ---------------------------------------------------------------------------


def test_project_technologies_count_as_demonstrated_skills(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    """A technology on a shipped project is evidence, not a bare claim.

    The old engine only fed these to a cosine pool, so a CV that named Docker solely
    in a project could never match a Docker requirement.
    """
    cv = _cv(
        skills=[],
        projects=[
            Project(
                name="Model serving platform",
                description="Containerised inference service.",
                technologies=["Docker", "PyTorch"],
            )
        ],
    )
    jd = _jd(_requirement("Docker", "Docker", SkillCategory.TOOL))
    result = _align(tiny_graph, graph_settings, cv, jd)

    assert result.table.matches[0].status is MatchStatus.MATCHED
    # No listed SkillEvidence to point at -- better to say nothing than to invent one.
    assert result.table.matches[0].matched_evidence is None


# ---------------------------------------------------------------------------
# Unresolved terms and the fallback
# ---------------------------------------------------------------------------


def test_unknown_requirement_present_in_the_cv_caps_at_partial(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    """Laravel is outside an ML ontology. Present in the CV, so PARTIAL -- never MATCHED."""
    cv = _cv(
        professional_summary="Backend engineer who has shipped Laravel services.",
        skills=[_skill("Laravel")],
    )
    jd = _jd(_requirement("Laravel", "Laravel"))
    result = _align(tiny_graph, graph_settings, cv, jd)

    assert result.table.matches[0].status is MatchStatus.PARTIAL
    assert result.verdicts["Laravel"].kind is MatchEvidenceKind.TEXT_FALLBACK
    assert result.unresolved_requirements == ("Laravel",)
    assert "Laravel" in result.unresolved_cv_skills


def test_unknown_requirement_absent_from_the_cv_is_a_gap(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    jd = _jd(_requirement("Symfony", "Symfony"))
    result = _align(tiny_graph, graph_settings, _cv(skills=[_skill("PyTorch")]), jd)

    assert result.table.matches[0].status is MatchStatus.GAP


def test_strict_ceiling_scores_unknown_terms_as_gaps(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    strict = graph_settings.model_copy(
        update={"unresolved_status_ceiling": MatchStatus.GAP}
    )
    cv = _cv(professional_summary="Shipped Laravel services.", skills=[_skill("Laravel")])
    jd = _jd(_requirement("Laravel", "Laravel"))

    assert _align(tiny_graph, strict, cv, jd).table.matches[0].status is MatchStatus.GAP


def test_ontology_coverage_reports_the_degraded_share(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    """The honesty metric: when the graph is not doing the work, this says so."""
    jd = _jd(
        _requirement("PyTorch", "PyTorch"),
        _requirement("Laravel", "Laravel"),
        _requirement("Symfony", "Symfony"),
        _requirement("Docker", "Docker", SkillCategory.TOOL),
    )
    result = _align(tiny_graph, graph_settings, _cv(skills=[_skill("PyTorch")]), jd)

    assert result.ontology_coverage == 0.5
    assert set(result.unresolved_requirements) == {"Laravel", "Symfony"}


def test_whole_word_matching_in_the_fallback(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    """The language Go must not match inside Google -- substrings invent evidence."""
    cv = _cv(professional_summary="Worked at Google on search ranking.")
    jd = _jd(_requirement("Go", "Go", SkillCategory.LANGUAGE))
    result = _align(tiny_graph, graph_settings, cv, jd)

    assert result.table.matches[0].status is MatchStatus.GAP


# ---------------------------------------------------------------------------
# Scoring arithmetic on a real table
# ---------------------------------------------------------------------------


def test_must_haves_are_weighted_more_heavily(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    """One satisfied must-have outweighs one missed nice-to-have (2.0 multiplier)."""
    jd = _jd(
        _requirement("PyTorch", "PyTorch", must_have=True),
        _requirement("MLflow", "MLflow", SkillCategory.TOOL),
    )
    result = _align(tiny_graph, graph_settings, _cv(skills=[_skill("PyTorch")]), jd)

    # must-have matched (weight 2.0, credit 1.0), nice-to-have gap (weight 1.0)
    assert result.table.overall_score == pytest.approx(100.0 * 2.0 / 3.0)
    assert result.table.must_have_coverage == 1.0
    assert result.table.nice_to_have_coverage == 0.0


def test_coverage_is_one_when_no_rows_of_that_kind_exist(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    jd = _jd(_requirement("PyTorch", "PyTorch", must_have=True))
    result = _align(tiny_graph, graph_settings, _cv(skills=[_skill("PyTorch")]), jd)

    assert result.table.nice_to_have_coverage == 1.0


def test_engine_is_deterministic_across_runs(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    """Same input, same table -- the claim the whole rewrite rests on."""
    cv = _cv(
        skills=[_skill("PyTorch"), _skill("pandas"), _skill("Docker", SkillCategory.TOOL)],
        projects=[Project(name="P", description="d", technologies=["scikit-learn"])],
    )
    jd = _jd(
        _requirement("Python", "Python", SkillCategory.LANGUAGE, must_have=True),
        _requirement("Kubernetes", "Kubernetes", SkillCategory.TOOL),
        _requirement("Machine learning", "Machine Learning", SkillCategory.DOMAIN),
        _requirement("5+ years", "experience", SkillCategory.CONCEPT),
    )

    first = _align(tiny_graph, graph_settings, cv, jd)
    second = _align(tiny_graph, graph_settings, cv, jd)

    assert [(m.requirement.topic, m.status) for m in first.table.matches] == [
        (m.requirement.topic, m.status) for m in second.table.matches
    ]
    assert first.table.overall_score == second.table.overall_score


# ---------------------------------------------------------------------------
# Schema v2: provenance travels to the boundary
# ---------------------------------------------------------------------------


def test_every_row_carries_auditable_provenance(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    """The property that replaces the LLM verification pass.

    Every status must be reconstructible by hand from the ontology. A row whose
    provenance says nothing is a row nobody can check.
    """
    cv = _cv(skills=[_skill("PyTorch"), _skill("Docker", SkillCategory.TOOL)])
    jd = _jd(
        _requirement("Python", "Python", SkillCategory.LANGUAGE),
        _requirement("Kubernetes", "Kubernetes", SkillCategory.TOOL),
        _requirement("MySQL", "MySQL", SkillCategory.TOOL),
        _requirement("5+ years", "experience", SkillCategory.CONCEPT),
        _requirement("Laravel", "Laravel"),
    )
    result = _align(tiny_graph, graph_settings, cv, jd)

    for match in result.table.matches:
        assert match.provenance.kind is not None
        assert match.provenance.explanation


def test_inferred_row_records_the_traversal(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    jd = _jd(_requirement("Python", "Python", SkillCategory.LANGUAGE))
    result = _align(tiny_graph, graph_settings, _cv(skills=[_skill("PyTorch")]), jd)

    provenance = result.table.matches[0].provenance
    assert provenance.kind is MatchEvidenceKind.PREREQ_IMPLIED
    assert provenance.requirement_node == "python"
    assert provenance.evidence_node == "pytorch"
    assert provenance.path == ["pytorch", "python"]
    assert provenance.hops == 1
    assert provenance.resolution_method is ResolutionMethod.LEXICAL
    assert provenance.explanation == "pytorch -> python (prereq_implied, 1 hop(s))"


def test_fallback_row_is_labelled_as_such(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    """A degraded row must announce itself, or it reads like a graph decision."""
    cv = _cv(professional_summary="Shipped Laravel services.", skills=[_skill("Laravel")])
    result = _align(tiny_graph, graph_settings, cv, _jd(_requirement("Laravel", "Laravel")))

    provenance = result.table.matches[0].provenance
    assert provenance.kind is MatchEvidenceKind.TEXT_FALLBACK
    assert provenance.resolution_method is ResolutionMethod.UNRESOLVED
    assert provenance.requirement_node is None
    assert "does not recognise" in provenance.note


def test_duration_row_is_labelled_as_tenure(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    """`confidence` is a years ratio here, not a similarity. The kind says so."""
    jd = _jd(_requirement("5+ years of experience", "experience", SkillCategory.CONCEPT))
    result = _align(tiny_graph, graph_settings, _cv(years_of_experience=4.0), jd)

    match = result.table.matches[0]
    assert match.provenance.kind is MatchEvidenceKind.DURATION
    assert match.confidence == pytest.approx(0.8)
    assert match.status is MatchStatus.PARTIAL


def test_unresolved_terms_reach_the_score_table(
    tiny_graph: SkillGraph, graph_settings: Settings
) -> None:
    cv = _cv(skills=[_skill("PyTorch"), _skill("Laravel")])
    jd = _jd(_requirement("Symfony", "Symfony"), _requirement("PyTorch", "PyTorch"))
    result = _align(tiny_graph, graph_settings, cv, jd)

    assert result.table.unresolved_requirements == ("Symfony",)
    assert "Laravel" in result.table.unresolved_cv_skills
