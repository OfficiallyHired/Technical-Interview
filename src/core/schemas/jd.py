from __future__ import annotations

from pydantic import Field

from core.schemas.base import Schema
from core.schemas.enums import SeniorityLevel, SkillCategory


class JDRequirement(Schema):
    text: str = Field(
        min_length=1,
        description=(
            "The requirement as a single normalized statement (e.g. 'Experience "
            "training deep neural networks in PyTorch')."
        ),
    )
    topic: str = Field(
        default="",
        description=(
            "The canonical subject this requirement is about -- the technology, "
            "concept, or domain by its established name -- used verbatim as a retrieval "
            "query for interview questions. Give the abstraction TITLE, not a phrase: "
            "strip all framing ('experience with', 'solid', 'strong', 'skills', "
            "'expertise', 'proficiency') and any trailing scope ('on domain-specific "
            "data', 'at scale', 'in production'). Also drop an activity word such as "
            "'engineering' or 'development' when it merely frames a named technology -- "
            "the topic of 'Solid Python engineering skills' is 'Python' -- but KEEP it "
            "when it is itself the name of the field: 'data engineering', 'prompt "
            "engineering', 'machine learning', 'system design' stay whole. Use as few "
            "words as name the subject; never a sentence."
        ),
    )
    category: SkillCategory = Field(
        description="Bucket this requirement targets: framework, concept, tool, language, or domain.",
    )
    must_have: bool = Field(
        description="True for hard/required qualifications, False for nice-to-haves.",
    )
    weight: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description=(
            "Relative importance of this requirement within the role, 0..1. Reserve "
            "higher weights for the most central requirements."
        ),
    )


class JDRequirements(Schema):
    role_title: str = Field(
        min_length=1,
        description="The job title as stated or clearly implied by the JD.",
    )
    seniority_level: SeniorityLevel | None = Field(
        default=None,
        description="Target seniority for the role: intern/junior/mid/senior/staff/lead/principal.",
    )
    requirements: list[JDRequirement] = Field(
        default_factory=list,
        description="All extracted requirements, each flagged as must-have or nice-to-have.",
    )
    domain_focus: list[str] = Field(
        default_factory=list,
        description="Primary domain areas the role centres on (e.g. 'NLP', 'MLOps'), one per item.",
    )
    summary: str = Field(
        default="",
        description="Two to three sentence neutral summary of what the role is looking for.",
    )


__all__ = ["JDRequirement", "JDRequirements"]
