from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pydantic import BaseModel, ConfigDict, Field, computed_field , model_validator
from typing import Self

@dataclass(frozen=True)
class ScoreTable:
    matches: list[RequirementMatch]
    overall_score: float
    must_have_coverage: float
    nice_to_have_coverage: float
    verification_reasons: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class EvidenceItem:
    text: str
    skill: SkillEvidence | None
    

class FileType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"


class ExtractionMethod(str, Enum):
    PYMUPDF = "pymupdf"
    DOCX = "docx"
    MULTIMODAL_FALLBACK = "multimodal_fallback"


class SkillCategory(str, Enum):
    FRAMEWORK = "framework"  # e.g. PyTorch, TensorFlow, scikit-learn
    CONCEPT = "concept"  # e.g. backpropagation, attention, regularization
    TOOL = "tool"  # e.g. Docker, MLflow, Weights & Biases
    LANGUAGE = "language"  # e.g. Python, C++, SQL
    DOMAIN = "domain"  # e.g. NLP, computer vision, recommender systems


class SkillDepth(str, Enum):
    MENTIONED = "mentioned"
    HANDS_ON = "hands_on"
    EXPERT_SIGNAL = "expert_signal"


class SeniorityLevel(str, Enum):
    INTERN = "intern"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    STAFF = "staff"
    LEAD = "lead"
    PRINCIPAL = "principal"


class MatchStatus(str, Enum):
    MATCHED = "matched"
    PARTIAL = "partial"
    GAP = "gap"


class MatchEvidenceKind(str, Enum):
    """Why a requirement got the status it got.

    The graph knows precisely how a requirement was satisfied, and throwing that away
    is what forced the old pipeline to ask an LLM to re-check its own arithmetic. These
    are ordered strongest to weakest:

    EXPLICIT        the candidate listed this exact skill
    SPECIALIZATION  they listed something more specific (Pandas satisfies data analysis)
    PREREQ_IMPLIED  the skill is a prerequisite of something they listed (PyTorch =>
                    Python). True, but it says nothing about depth
    BROADER_IMPLIED reached over a mixed chain -- a weaker claim than either pure case
    GENERALIZATION  they hold a parent concept but not the specific skill. Never
                    sufficient: "machine learning" does not satisfy "reinforcement
                    learning"
    ASSOCIATED      an adjacent skill only (Docker against a Kubernetes requirement)
    DURATION        a tenure requirement, scored by years ratio and never by the graph
    TEXT_FALLBACK   the ontology did not recognise the term; a capped lexical path
                    decided it
    NONE            no relationship of any kind
    """

    EXPLICIT = "explicit"
    SPECIALIZATION = "specialization"
    PREREQ_IMPLIED = "prereq_implied"
    BROADER_IMPLIED = "broader_implied"
    GENERALIZATION = "generalization"
    ASSOCIATED = "associated"
    DURATION = "duration"
    TEXT_FALLBACK = "text_fallback"
    NONE = "none"


class ResolutionMethod(str, Enum):
    """How a free-text skill name was mapped onto an ontology node.

    Part of the API contract rather than an internal detail: it is the honest answer
    to "why does this row say what it says". LEXICAL is exact and deterministic;
    EMBEDDING means cosine was consulted and could be wrong; UNRESOLVED means the
    ontology has never heard of the term and a degraded path handled it.
    """

    LEXICAL = "lexical"
    LEXICAL_SUBSTRING = "lexical_substring"
    EMBEDDING = "embedding"
    UNRESOLVED = "unresolved"


# ---------------------------------------------------------------------------
# Base config -- one place to tune validation behaviour for every model.
# ---------------------------------------------------------------------------


class _Schema(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="ignore",
        validate_assignment=True,
        use_enum_values=False,
    )


# ---------------------------------------------------------------------------
# Stage 1: raw extraction
# ---------------------------------------------------------------------------


class ExtractedDocument(_Schema):
    source_filename: str = Field(
        min_length=1,
        description="Original name of the uploaded file, including extension.",
    )
    file_type: FileType = Field(
        description="Type of the source document: 'pdf' or 'docx'.",
    )
    extraction_method: ExtractionMethod = Field(
        description=(
            "Which extractor produced 'extracted_text': 'pymupdf' for PDFs, 'docx' "
            "for Word files, or 'multimodal_fallback' when the file was sent to the "
            "LLM directly because the text layer was empty/scanned."
        ),
    )
    extracted_text: str = Field(
        description="Full plain-text content recovered from the document.",
    )
    page_count: int | None = Field(
        default=None,
        ge=0,
        description="Number of pages, when the format exposes it (PDFs). Null for DOCX.",
    )
    is_suspiciously_short: bool = Field(
        default=False,
        description=(
            "Heuristic flag: True when the recovered text is implausibly short for a "
            "real CV (likely a scanned/image PDF), signalling the multimodal fallback."
        ),
    )

    @computed_field
    @property
    def char_count(self) -> int:
        return len(self.extracted_text)


# ---------------------------------------------------------------------------
# Stage 2: CV analysis (LLM call 1)
# ---------------------------------------------------------------------------


class SkillEvidence(_Schema):

    @model_validator(mode="after")
    def _enforce_evidence_consistency(self) -> Self:
        if self.claimed_only or self.depth == SkillDepth.MENTIONED:
            object.__setattr__(self, "evidence_snippet", "")
        if not self.evidence_snippet and not self.claimed_only:
            object.__setattr__(self, "claimed_only", True)
        return self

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


class Project(_Schema):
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


class CVAnalysis(_Schema):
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


# ---------------------------------------------------------------------------
# Stage 3: JD analysis (LLM call 2)
# ---------------------------------------------------------------------------


class JDRequirement(_Schema):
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


class JDRequirements(_Schema):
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


# ---------------------------------------------------------------------------
# Stage 4 & 5: deterministic alignment + qualitative narrative (LLM call 3)
# ---------------------------------------------------------------------------

class NarrativeResponse(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    strengths: list[str] = Field(
        default_factory=list,
        description=(
            "Where the candidate strongly meets the role, in plain language, drawn "
            "from matched rows only. Name the requirement and the matching skill. "
            "One item per strength."
        ),
    )
    gaps: list[str] = Field(
        default_factory=list,
        description=(
            "Where the candidate falls short, drawn from gap rows first and then "
            "partial rows. Lead with must-have gaps. One item per gap."
        ),
    )
    recommendations: list[str] = Field(
        default_factory=list,
        description=(
            "What the interview should probe and why the table warrants it. Concrete "
            "topics, not advice to the candidate. One item per recommendation."
        ),
    )


class RequirementMatch(_Schema):
    requirement: JDRequirement = Field(
        description="The JD requirement being evaluated.",
    )
    matched_evidence: SkillEvidence | None = Field(
        default=None,
        description="Best-matching CV skill, or null when nothing meaningful matched (a gap).",
    )
    similarity: float = Field(
        ge=0.0,
        le=1.0,
        description="Cosine similarity (0..1) between the requirement and the matched evidence.",
    )
    status: MatchStatus = Field(
        description="Classification derived from similarity thresholds: matched, partial, or gap.",
    )


class AlignmentAnalysis(_Schema):
    matches: list[RequirementMatch] = Field(
        default_factory=list,
        description="Per-requirement match rows underpinning the score.",
    )
    overall_score: float = Field(
        ge=0.0,
        le=100.0,
        description=(
            "Weighted alignment score 0..100, computed deterministically (must-haves "
            "weighted above nice-to-haves). Do not invent this value."
        ),
    )
    must_have_coverage: float = Field(
        ge=0.0,
        le=1.0,
        description="Fraction (0..1) of must-have requirements classified as matched.",
    )
    nice_to_have_coverage: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Fraction (0..1) of nice-to-have requirements classified as matched.",
    )
    strengths: list[str] = Field(
        default_factory=list,
        description="Where the candidate strongly meets the role, in plain language.",
    )
    gaps: list[str] = Field(
        default_factory=list,
        description="Where the candidate falls short of the role's requirements.",
    )
    recommendations: list[str] = Field(
        default_factory=list,
        description="Concrete suggestions for where the interview should focus.",
    )


# ---------------------------------------------------------------------------
# Phase 1 output contract
# ---------------------------------------------------------------------------


class CandidateProfile(_Schema):
    schema_version: str = Field(
        default="1.0",
        description="Contract version, so downstream phases can detect breaking changes.",
    )
    cv_analysis: CVAnalysis = Field(
        description="Full structured analysis of the CV.",
    )
    jd_requirements: JDRequirements = Field(
        description="Full structured analysis of the job description.",
    )
    alignment: AlignmentAnalysis = Field(
        description="Deterministic CV<->JD alignment plus its qualitative narrative.",
    )
    interview_focus_topics: list[str] = Field(
        default_factory=list,
        description=(
            "Topics Phase 2 should retrieve questions for, prioritized: claimed-but-"
            "undemonstrated skills and partial matches first, then core role themes."
        ),
    )


# ---------------------------------------------------------------------------
# Score Table Verification Stage 
# ---------------------------------------------------------------------------


class Verdict(str, Enum):
    MATCHED = "matched"
    PARTIAL = "partial"


class MatchVerification(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    verdict: Verdict = Field(
        default=Verdict.MATCHED,
        description=(
            "matched if the evidence fully satisfies the requirement; partial if it "
            "is related, adjacent, or a materially smaller case of what was asked. "
            "When the two readings are arguable, answer matched."
        ),
    )
    reason: str = Field(
        default="",
        description=(
            "One sentence naming the specific deficiency and the evidence it applies "
            "to. If the verdict is matched, say briefly why the evidence satisfies "
            "the ask."
        ),
    )
