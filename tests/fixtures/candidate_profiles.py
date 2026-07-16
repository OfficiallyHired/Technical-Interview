"""Realistic ``CandidateProfile`` fixtures for downstream phases.

Phases 2 (retrieval) and 3 (interview orchestration) can import these as ready-made
mock inputs while Phase 1's pipeline is still being built:

    from tests.fixtures.candidate_profiles import ml_engineer_profile

    profile = ml_engineer_profile()

Each factory returns a *fresh* instance so callers can mutate freely without
cross-test contamination.
"""

from __future__ import annotations

from core.schemas import (
    AlignmentAnalysis,
    CandidateProfile,
    CVAnalysis,
    ExtractionMethod,
    ExtractedDocument,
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

__all__ = [
    "ml_engineer_extracted_document",
    "ml_engineer_cv_analysis",
    "nlp_role_requirements",
    "ml_engineer_profile",
]


def ml_engineer_extracted_document() -> ExtractedDocument:
    """A healthy PDF extraction for a mid-level ML engineer CV."""
    return ExtractedDocument(
        source_filename="amina_saleh_cv.pdf",
        file_type=FileType.PDF,
        extraction_method=ExtractionMethod.PYMUPDF,
        extracted_text=(
            "Amina Saleh -- Machine Learning Engineer\n"
            "3 years building and deploying deep learning models for NLP.\n"
            "Trained transformer models in PyTorch; deployed with FastAPI and Docker.\n"
            "Fine-tuned BERT for intent classification (F1 0.91 in production).\n"
            "Skills: Python, PyTorch, Hugging Face Transformers, scikit-learn, "
            "Docker, SQL, MLflow, TensorFlow."
        ),
        page_count=2,
        is_suspiciously_short=False,
    )


def ml_engineer_cv_analysis() -> CVAnalysis:
    """Structured CV analysis for the mid-level ML engineer."""
    return CVAnalysis(
        professional_summary=(
            "Mid-level ML engineer with ~3 years shipping NLP deep learning models "
            "to production, strongest in PyTorch and the Hugging Face ecosystem."
        ),
        skills=[
            SkillEvidence(
                name="Python",
                category=SkillCategory.LANGUAGE,
                evidence_snippet="Trained transformer models in PyTorch; deployed with FastAPI",
                depth=SkillDepth.EXPERT_SIGNAL,
                claimed_only=False,
            ),
            SkillEvidence(
                name="PyTorch",
                category=SkillCategory.FRAMEWORK,
                evidence_snippet="Trained transformer models in PyTorch",
                depth=SkillDepth.HANDS_ON,
                claimed_only=False,
            ),
            SkillEvidence(
                name="Hugging Face Transformers",
                category=SkillCategory.FRAMEWORK,
                evidence_snippet="Fine-tuned BERT for intent classification (F1 0.91 in production)",
                depth=SkillDepth.EXPERT_SIGNAL,
                claimed_only=False,
            ),
            SkillEvidence(
                name="Docker",
                category=SkillCategory.TOOL,
                evidence_snippet="deployed with FastAPI and Docker",
                depth=SkillDepth.HANDS_ON,
                claimed_only=False,
            ),
            # Listed in the skills line only -- a prime interview probe.
            SkillEvidence(
                name="TensorFlow",
                category=SkillCategory.FRAMEWORK,
                evidence_snippet="",
                depth=SkillDepth.MENTIONED,
                claimed_only=True,
            ),
        ],
        projects=[
            Project(
                name="Production intent classifier",
                description="Fine-tuned BERT for customer-support intent routing.",
                technologies=["PyTorch", "Hugging Face Transformers", "FastAPI", "Docker"],
                role="Sole ML engineer",
                outcomes="Reached F1 0.91 and shipped to production serving live traffic.",
            ),
        ],
        years_of_experience=3.0,
        seniority_signal=SeniorityLevel.MID,
        education_highlights=["BSc Computer Science"],
        probing_points=[
            "TensorFlow is listed but never demonstrated -- probe real depth.",
            "No evidence of large-scale distributed training.",
        ],
    )


def nlp_role_requirements() -> JDRequirements:
    """An ML-focused JD: senior NLP engineer role."""
    return JDRequirements(
        role_title="Senior Machine Learning Engineer, NLP",
        seniority_level=SeniorityLevel.SENIOR,
        requirements=[
            JDRequirement(
                text="Strong Python engineering skills",
                category=SkillCategory.LANGUAGE,
                must_have=True,
                weight=0.9,
            ),
            JDRequirement(
                text="Deep learning with PyTorch",
                category=SkillCategory.FRAMEWORK,
                must_have=True,
                weight=1.0,
            ),
            JDRequirement(
                text="Experience fine-tuning transformer models for NLP",
                category=SkillCategory.DOMAIN,
                must_have=True,
                weight=1.0,
            ),
            JDRequirement(
                text="Distributed / multi-GPU training experience",
                category=SkillCategory.CONCEPT,
                must_have=False,
                weight=0.5,
            ),
            JDRequirement(
                text="Familiarity with model deployment (Docker, serving)",
                category=SkillCategory.TOOL,
                must_have=False,
                weight=0.6,
            ),
        ],
        domain_focus=["NLP", "Transformers", "Model deployment"],
        summary=(
            "Senior NLP engineer to own transformer model development and deployment; "
            "PyTorch-first, production-minded."
        ),
    )


def ml_engineer_profile() -> CandidateProfile:
    """End-to-end Phase 1 output: mid-level ML engineer vs a senior NLP role.

    A deliberately *imperfect* match -- strong on core NLP/PyTorch, gap on the
    distributed-training nice-to-have, and a claimed-only TensorFlow skill -- so
    downstream phases exercise partial/gap handling and focused questioning.
    """
    cv = ml_engineer_cv_analysis()
    jd = nlp_role_requirements()
    reqs = jd.requirements

    def _skill(name: str) -> SkillEvidence:
        return next(s for s in cv.skills if s.name == name)

    matches = [
        RequirementMatch(
            requirement=reqs[0],
            matched_evidence=_skill("Python"),
            similarity=0.93,
            status=MatchStatus.MATCHED,
        ),
        RequirementMatch(
            requirement=reqs[1],
            matched_evidence=_skill("PyTorch"),
            similarity=0.95,
            status=MatchStatus.MATCHED,
        ),
        RequirementMatch(
            requirement=reqs[2],
            matched_evidence=_skill("Hugging Face Transformers"),
            similarity=0.88,
            status=MatchStatus.MATCHED,
        ),
        RequirementMatch(
            requirement=reqs[3],
            matched_evidence=None,
            similarity=0.21,
            status=MatchStatus.GAP,
        ),
        RequirementMatch(
            requirement=reqs[4],
            matched_evidence=_skill("Docker"),
            similarity=0.71,
            status=MatchStatus.PARTIAL,
        ),
    ]

    alignment = AlignmentAnalysis(
        matches=matches,
        overall_score=82.5,
        must_have_coverage=1.0,
        nice_to_have_coverage=0.5,
        strengths=[
            "All must-have requirements (Python, PyTorch, transformer fine-tuning) met "
            "with demonstrated, production-grade evidence.",
        ],
        gaps=[
            "No evidence of distributed / multi-GPU training.",
            "Deployment experience present but shallow relative to a senior bar.",
        ],
        recommendations=[
            "Probe scaling: how would the candidate train beyond a single GPU?",
            "Verify TensorFlow, which is claimed but never demonstrated.",
        ],
        narrative=(
            "A strong core match for the NLP fundamentals of this senior role: the "
            "candidate demonstrably ships PyTorch/transformer models to production. The "
            "gap is seniority-scale concerns -- distributed training and deeper "
            "deployment ownership -- which the interview should target directly."
        ),
    )

    return CandidateProfile(
        cv_summary=(
            "Mid-level ML engineer, ~3 yrs, production NLP with PyTorch and Hugging Face."
        ),
        cv_analysis=cv,
        jd_requirements=jd,
        alignment=alignment,
        interview_focus_topics=[
            "TensorFlow (claimed but undemonstrated)",
            "Distributed / multi-GPU training (gap)",
            "Model deployment depth (partial)",
            "Transformer fine-tuning internals",
        ],
    )
