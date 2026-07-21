from __future__ import annotations

from typing import Self

from pydantic import Field, model_validator

from core.schemas.base import Schema
from core.schemas.enums import SeniorityLevel, SkillCategory, SkillDepth


class SkillEvidence(Schema):
    name: str = Field(
        min_length=1,
        description=(
            "Canonical skill name, normalized (e.g. 'PyTorch' not 'pytorch/py-torch'). "
            "Use the widely recognised spelling."
        ),
    )
    category: SkillCategory = Field(
        description="One of: framework, concept, tool, language, domain.",
    )
    evidence_snippet: str = Field(
        default="",
        description=(
            "Short verbatim quote from the CV that backs this skill. Leave empty ONLY "
            "when the skill appears in a bare skills list with no supporting sentence "
            "(then set claimed_only=true)."
        ),
    )
    depth: SkillDepth = Field(
        description=(
            "How strongly the CV evidences the skill: 'mentioned' (named only), "
            "'hands_on' (used in a project/role), or 'expert_signal' (built, "
            "optimized, led, taught, or published work on it)."
        ),
    )
    claimed_only: bool = Field(
        default=False,
        description=(
            "True when the skill is only listed (e.g. in a Skills section) with no "
            "project or experience demonstrating it. These are prime interview probes."
        ),
    )

    @model_validator(mode="after")
    def _enforce_evidence_consistency(self) -> Self:
        if self.claimed_only or self.depth == SkillDepth.MENTIONED:
            object.__setattr__(self, "evidence_snippet", "")
        if not self.evidence_snippet and not self.claimed_only:
            object.__setattr__(self, "claimed_only", True)
        return self


class Project(Schema):
    name: str = Field(
        min_length=1,
        description="Project title or a short descriptive name if untitled.",
    )
    description: str = Field(
        default="",
        description="One to three sentences on what the project did and its context.",
    )
    technologies: list[str] = Field(
        default_factory=list,
        description="Concrete tools/frameworks/languages used, as a flat list of names.",
    )
    role: str | None = Field(
        default=None,
        description="The candidate's own role/contribution, if stated (e.g. 'lead', 'solo').",
    )
    outcomes: str | None = Field(
        default=None,
        description="Measurable results or impact, if stated (metrics, deployment, awards).",
    )


class CVAnalysis(Schema):
    professional_summary: str = Field(
        description="Two to four sentence neutral summary of the candidate's profile.",
    )
    skills: list[SkillEvidence] = Field(
        default_factory=list,
        description="Every ML/DL-relevant skill found, each with its evidence and depth.",
    )
    projects: list[Project] = Field(
        default_factory=list,
        description="Notable projects extracted from the CV.",
    )
    years_of_experience: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Best estimate of relevant professional experience in years (may be "
            "fractional). Null if it cannot be inferred."
        ),
    )
    seniority_signal: SeniorityLevel | None = Field(
        default=None,
        description="Overall seniority the CV signals: intern/junior/mid/senior/staff/lead/principal.",
    )
    education_highlights: list[str] = Field(
        default_factory=list,
        description="Degrees, institutions, or relevant coursework/certifications, one per item.",
    )
    probing_points: list[str] = Field(
        default_factory=list,
        description=(
            "Gaps, ambiguities, or claimed-only skills the interviewer should probe. "
            "Each item is a short, specific note."
        ),
    )


__all__ = ["CVAnalysis", "Project", "SkillEvidence"]
