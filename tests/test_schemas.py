"""Unit tests for the Phase 1 schema contract (core.schemas).

Covers three things per the session brief:
  1. Every model constructs from valid data.
  2. JSON round-trips: model_dump_json -> model_validate_json is identity.
  3. Validators reject bad values (bounds, empty strings, bad enums).
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from core.schemas import (
    AlignmentAnalysis,
    CandidateProfile,
    CVAnalysis,
    ExtractedDocument,
    ExtractionMethod,
    FileType,
    JDRequirement,
    JDRequirements,
    MatchStatus,
    Project,
    RequirementMatch,
    SeniorityLevel,
    SkillCategory,
    SkillDepth,
    SkillEvidence,
)
from tests.fixtures.candidate_profiles import (
    ml_engineer_cv_analysis,
    ml_engineer_extracted_document,
    ml_engineer_profile,
    nlp_role_requirements,
)

# ---------------------------------------------------------------------------
# Construction of valid instances
# ---------------------------------------------------------------------------


def test_extracted_document_computes_char_count() -> None:
    doc = ml_engineer_extracted_document()
    assert doc.char_count == len(doc.extracted_text)
    assert doc.file_type is FileType.PDF
    assert doc.extraction_method is ExtractionMethod.PYMUPDF


def test_skill_evidence_valid() -> None:
    skill = SkillEvidence(
        name="PyTorch",
        category=SkillCategory.FRAMEWORK,
        evidence_snippet="Trained models in PyTorch",
        depth=SkillDepth.HANDS_ON,
    )
    assert skill.claimed_only is False  # default


def test_claimed_only_skill_allows_empty_snippet() -> None:
    skill = SkillEvidence(
        name="TensorFlow",
        category=SkillCategory.FRAMEWORK,
        depth=SkillDepth.MENTIONED,
        claimed_only=True,
    )
    assert skill.evidence_snippet == ""


def test_fixture_profile_is_wellformed() -> None:
    profile = ml_engineer_profile()
    assert isinstance(profile, CandidateProfile)
    assert profile.alignment.must_have_coverage == 1.0
    # Every match's requirement is one of the JD's requirements.
    jd_texts = {r.text for r in profile.jd_requirements.requirements}
    assert all(m.requirement.text in jd_texts for m in profile.alignment.matches)
    # Fresh instances each call (no shared mutable state).
    assert ml_engineer_profile() is not profile


# ---------------------------------------------------------------------------
# JSON round-trips
# ---------------------------------------------------------------------------

_ROUNDTRIP_CASES: list[BaseModel] = [
    ml_engineer_extracted_document(),
    ml_engineer_cv_analysis(),
    nlp_role_requirements(),
    ml_engineer_profile(),
]


@pytest.mark.parametrize("instance", _ROUNDTRIP_CASES, ids=lambda m: type(m).__name__)
def test_json_roundtrip(instance: BaseModel) -> None:
    dumped = instance.model_dump_json()
    restored = type(instance).model_validate_json(dumped)
    assert restored == instance


def test_enum_values_serialize_as_strings() -> None:
    payload = ml_engineer_profile().model_dump(mode="json")
    assert payload["cv_analysis"]["seniority_signal"] == "mid"
    assert payload["cv_analysis"]["skills"][0]["category"] == "language"
    assert payload["alignment"]["matches"][3]["status"] == "gap"


def test_char_count_survives_roundtrip() -> None:
    doc = ml_engineer_extracted_document()
    restored = ExtractedDocument.model_validate_json(doc.model_dump_json())
    assert restored.char_count == doc.char_count


# ---------------------------------------------------------------------------
# Validators reject bad values
# ---------------------------------------------------------------------------


def test_score_above_100_rejected() -> None:
    with pytest.raises(ValidationError):
        AlignmentAnalysis(overall_score=101, must_have_coverage=1.0)


def test_score_below_0_rejected() -> None:
    with pytest.raises(ValidationError):
        AlignmentAnalysis(overall_score=-1, must_have_coverage=1.0)


def test_similarity_out_of_range_rejected() -> None:
    req = JDRequirement(text="X", category=SkillCategory.TOOL, must_have=True)
    with pytest.raises(ValidationError):
        RequirementMatch(requirement=req, similarity=1.5, status=MatchStatus.MATCHED)


def test_coverage_out_of_range_rejected() -> None:
    with pytest.raises(ValidationError):
        AlignmentAnalysis(overall_score=50, must_have_coverage=1.2)


def test_weight_out_of_range_rejected() -> None:
    with pytest.raises(ValidationError):
        JDRequirement(text="X", category=SkillCategory.TOOL, must_have=True, weight=2.0)


def test_negative_years_rejected() -> None:
    with pytest.raises(ValidationError):
        CVAnalysis(professional_summary="x", years_of_experience=-1)


def test_negative_page_count_rejected() -> None:
    with pytest.raises(ValidationError):
        ExtractedDocument(
            source_filename="cv.pdf",
            file_type=FileType.PDF,
            extraction_method=ExtractionMethod.PYMUPDF,
            extracted_text="...",
            page_count=-1,
        )


@pytest.mark.parametrize("bad_name", ["", "   "])
def test_empty_skill_name_rejected(bad_name: str) -> None:
    with pytest.raises(ValidationError):
        SkillEvidence(
            name=bad_name,
            category=SkillCategory.FRAMEWORK,
            depth=SkillDepth.MENTIONED,
        )


def test_empty_role_title_rejected() -> None:
    with pytest.raises(ValidationError):
        JDRequirements(role_title="   ")


def test_invalid_enum_rejected() -> None:
    with pytest.raises(ValidationError):
        SkillEvidence(
            name="PyTorch",
            category="not_a_category",  # type: ignore[arg-type]
            depth=SkillDepth.MENTIONED,
        )


def test_invalid_extraction_method_rejected() -> None:
    with pytest.raises(ValidationError):
        ExtractedDocument(
            source_filename="cv.pdf",
            file_type=FileType.PDF,
            extraction_method="ocr",  # type: ignore[arg-type]
            extracted_text="...",
        )


def test_seniority_enum_roundtrip_from_value() -> None:
    # Building from raw string values (as an LLM would emit) must work.
    jd = JDRequirements.model_validate(
        {"role_title": "ML Engineer", "seniority_level": "senior"}
    )
    assert jd.seniority_level is SeniorityLevel.SENIOR


def test_project_defaults() -> None:
    proj = Project(name="Recommender")
    assert proj.technologies == []
    assert proj.role is None
