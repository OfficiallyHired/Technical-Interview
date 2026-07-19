from .config import Settings, get_settings

from .embeddings import (
    EmbeddingBackend,
    GoogleEmbeddings,
    OpenAILocalEmbeddings,
    build_embeddings,
)

from .llm import ChatModel, LLMGatewayError, build_chat_model, structured_completion

from .schemas import (
    CVAnalysis,
    CandidateProfile,
    ExtractedDocument,
    ExtractionMethod,
    FileType,
    JDRequirement,
    JDRequirements,
    InterviewTopic,
    MatchEvidenceKind,
    MatchProvenance,
    MatchStatus,
    RequirementMatch,
    ResolutionMethod,
    TopicSource,
    SkillEvidence,
    AlignmentAnalysis,
    SkillCategory,
    SkillDepth,
    Project,
    NarrativeResponse,
    ScoreTable,
    SeniorityLevel,
    EvidenceItem,
    MatchVerification,
    Verdict,
)

from .prompts import (
    CV_ANALYSIS_USER_PREFIX,
    NARRATIVE_SYSTEM_PROMPT,
    NARRATIVE_USER_PREFIX,
    TRANSCRIPTION_SYSTEM_PROMPT,
    TRANSCRIPTION_USER_INSTRUCTION,
    MATCH_VERIFICATION_SYSTEM_PROMPT,
    RELEVANCE_SYSTEM_PROMPT,
    render_cv_analysis_prompt,
    render_match_verification_prompt,
    render_relevance_prompt,
)

__all__ = [
    # Config
    "Settings",
    "get_settings",
    # Embeddings
    "EmbeddingBackend",
    "GoogleEmbeddings",
    "OpenAILocalEmbeddings",
    "build_embeddings",
    # LLM
    "ChatModel",
    "LLMGatewayError",
    "build_chat_model",
    "structured_completion",
    # Schemas
    "CVAnalysis",
    "CandidateProfile",
    "ExtractedDocument",
    "ExtractionMethod",
    "FileType",
    "JDRequirement",
    "JDRequirements",
    "InterviewTopic",
    "MatchEvidenceKind",
    "MatchProvenance",
    "MatchStatus",
    "RequirementMatch",
    "ResolutionMethod",
    "TopicSource",
    "SkillEvidence",
    "AlignmentAnalysis",
    "SkillCategory",
    "SkillDepth",
    "Project",
    "NarrativeResponse",
    "ScoreTable",
    "SeniorityLevel",
    "EvidenceItem",
    # prompts
    "CV_ANALYSIS_USER_PREFIX",
    "NARRATIVE_SYSTEM_PROMPT",
    "NARRATIVE_USER_PREFIX",
    "TRANSCRIPTION_SYSTEM_PROMPT",
    "TRANSCRIPTION_USER_INSTRUCTION",
    "render_cv_analysis_prompt",
    "MatchVerification",
    "Verdict",
    "render_match_verification_prompt",
    "MATCH_VERIFICATION_SYSTEM_PROMPT",
    "RELEVANCE_SYSTEM_PROMPT",
    "render_relevance_prompt",
]
