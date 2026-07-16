"""Phase 1 data blueprint for the Mock Interview System.

This module is the *contract* for Phase 1 (Input & Parsing). Every artefact that
flows through the deterministic pipeline

    file -> ExtractedDocument
    CV text  -> CVAnalysis        (LLM call 1)
    JD text  -> JDRequirements    (LLM call 2)
    (CVAnalysis, JDRequirements) -> AlignmentAnalysis   (deterministic scoring + LLM call 3)
    everything -> CandidateProfile (Phase 2 input)

is described here as a Pydantic v2 model. Several of these models double as
``response_schema`` targets for structured LLM calls, so **field descriptions are
written as instructions to the model**, not merely as human documentation.

Design constraints honoured here:

* Pure data. No LangChain, no I/O, no side effects -- keeps the confinement rule
  (LangChain lives only in the gateway) trivially satisfied and keeps the models
  cheap to import from tests and downstream phases.
* Deliberately *flat*. Local LLMs (a future Ollama provider) are weaker at emitting
  deeply nested JSON, so nesting depth is kept shallow and closed sets are modelled
  as ``Enum`` s to constrain the model's output space.
* Everything is JSON round-trippable via ``model_dump_json`` / ``model_validate_json``.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, computed_field

# ---------------------------------------------------------------------------
# Enums -- closed sets. Their *values* are what the LLM is asked to emit, so keep
# them lowercase, unambiguous, and stable (downstream code branches on them).
# ---------------------------------------------------------------------------


class FileType(str, Enum):
    """Uploaded source document type."""

    PDF = "pdf"
    DOCX = "docx"


class ExtractionMethod(str, Enum):
    """How the raw text was pulled out of the source file."""

    PYMUPDF = "pymupdf"
    DOCX = "docx"
    MULTIMODAL_FALLBACK = "multimodal_fallback"


class SkillCategory(str, Enum):
    """Bucket a skill / requirement belongs to.

    Shared by :class:`SkillEvidence` and :class:`JDRequirement` on purpose: the
    alignment step matches CV skills against JD requirements, and a common
    vocabulary keeps that matching meaningful.
    """

    FRAMEWORK = "framework"  # e.g. PyTorch, TensorFlow, scikit-learn
    CONCEPT = "concept"  # e.g. backpropagation, attention, regularization
    TOOL = "tool"  # e.g. Docker, MLflow, Weights & Biases
    LANGUAGE = "language"  # e.g. Python, C++, SQL
    DOMAIN = "domain"  # e.g. NLP, computer vision, recommender systems


class SkillDepth(str, Enum):
    """How strongly the CV evidences a skill.

    * ``mentioned``     -- named only, no supporting detail.
    * ``hands_on``      -- used in a project / job with concrete context.
    * ``expert_signal`` -- depth cues: built from scratch, optimized, taught,
      published, or led work on it.
    """

    MENTIONED = "mentioned"
    HANDS_ON = "hands_on"
    EXPERT_SIGNAL = "expert_signal"


class SeniorityLevel(str, Enum):
    """Coarse seniority band, used for both the candidate and the role."""

    INTERN = "intern"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    STAFF = "staff"
    LEAD = "lead"
    PRINCIPAL = "principal"


class MatchStatus(str, Enum):
    """Result of aligning one JD requirement against the CV evidence."""

    MATCHED = "matched"  # requirement is clearly satisfied
    PARTIAL = "partial"  # some evidence, but weak / adjacent
    GAP = "gap"  # no meaningful evidence found


# ---------------------------------------------------------------------------
# Base config -- one place to tune validation behaviour for every model.
# ---------------------------------------------------------------------------


class _Schema(BaseModel):
    """Shared base carrying the project-wide model configuration.

    * ``str_strip_whitespace`` -- LLMs love to pad strings; strip on the way in so
      ``min_length`` constraints and equality checks behave.
    * ``extra="ignore"`` -- tolerate stray keys a weaker model might hallucinate
      instead of hard-failing the whole structured call. Types, bounds and enums
      are still validated.
    * ``validate_assignment`` -- keep instances valid even when mutated by the
      assembly step.
    * ``use_enum_values=False`` -- retain Enum members in memory; JSON dumps still
      emit the string values.
    """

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
    """Raw text extracted from an uploaded CV before any LLM sees it.

    Produced deterministically by the extractor (PyMuPDF / python-docx), or by the
    multimodal fallback when the text layer looks empty (scanned PDF).
    """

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

    @computed_field  # type: ignore[prop-decorator]
    @property
    def char_count(self) -> int:
        """Length of the extracted text; convenient for the short-text heuristic."""
        return len(self.extracted_text)


# ---------------------------------------------------------------------------
# Stage 2: CV analysis (LLM call 1)
# ---------------------------------------------------------------------------


class SkillEvidence(_Schema):
    """A single skill claimed or demonstrated by the candidate, with its grounding.

    Evidence-carrying by design: every skill must point back at the CV so the
    alignment and interview stages can distinguish real competence from a keyword
    dump.
    """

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
    """A project or significant piece of work described in the CV."""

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
    """Structured understanding of the candidate's CV (LLM call 1 output)."""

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
    """A single, normalized requirement pulled from the job description."""

    text: str = Field(
        min_length=1,
        description=(
            "The requirement as a single normalized statement (e.g. 'Experience "
            "training deep neural networks in PyTorch')."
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
    """Structured understanding of the job description (LLM call 2 output).

    Independently cacheable per JD -- it does not depend on any particular CV.
    """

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


class RequirementMatch(_Schema):
    """One JD requirement paired with the best-matching CV evidence.

    ``similarity`` and ``status`` are computed deterministically from embeddings +
    thresholds -- never invented by an LLM.
    """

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
    """CV<->JD alignment: a reproducible score table plus a human-readable narrative.

    The numbers (``overall_score``, coverage) come from the deterministic scoring
    step; the prose fields come from LLM call 3, which is *given* the score table and
    asked only to explain it -- it must not alter the numbers.
    """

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
    narrative: str = Field(
        default="",
        description="Cohesive prose synthesis of the strengths, gaps and recommendations above.",
    )


# ---------------------------------------------------------------------------
# Phase 1 output contract
# ---------------------------------------------------------------------------


class CandidateProfile(_Schema):
    """The Phase 1 deliverable consumed by Phase 2 (retrieval).

    Bundles the three structured analyses plus the derived retrieval targets. This
    is the single object teammates on Phases 2/3 build against.
    """

    schema_version: str = Field(
        default="1.0",
        description="Contract version, so downstream phases can detect breaking changes.",
    )
    cv_summary: str = Field(
        description="Short candidate summary surfaced to the interviewer/UI.",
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
