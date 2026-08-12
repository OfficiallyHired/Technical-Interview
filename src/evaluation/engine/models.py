"""Pydantic schemas for evaluation data. No logic, no LangChain/YAML imports."""

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class ModelName(str, Enum):
    """Supported LLM model names for evaluation engine components."""
    # Inception AI models
    MERCURY_2 = "mercury-2"
    INCEPTION_MERCURY_2 = "mercury-2"

    # Native Google models
    GEMINI_FLASH = "gemini-2.0-flash"
    GEMINI_1_5_FLASH = "gemini-1.5-flash"
    GEMINI_1_5_PRO = "gemini-1.5-pro"
    GEMINI_2_0_FLASH = "gemini-2.0-flash"
    GEMINI_PRO = "gemini-pro"
    GEMMA_4_31B = "gemma-4-31b-it"
    GEMINI_3_5_FLASH = "gemini-3.5-flash"
    GEMINI_3_1_FLASH_LITE = "gemini-3.1-flash-lite"
    GEMMA_4_26B = "gemma-4-26b-a4b-it"

    # OpenRouter Free Models (detected via OpenRouter API key)
    OPENROUTER_FREE = "openrouter/free"
    OPENROUTER_LING_3_FLASH_FREE = "inclusionai/ling-3.0-flash:free"
    OPENROUTER_LAGUNA_S_FREE = "poolside/laguna-s-2.1:free"
    OPENROUTER_LAGUNA_XS_FREE = "poolside/laguna-xs-2.1:free"
    OPENROUTER_NORTH_MINI_CODE_FREE = "cohere/north-mini-code:free"
    OPENROUTER_NEMOTRON_3_5_SAFETY_FREE = "nvidia/nemotron-3.5-content-safety:free"
    OPENROUTER_NEMOTRON_3_ULTRA_FREE = "nvidia/nemotron-3-ultra-550b-a55b:free"
    OPENROUTER_NEMOTRON_3_NANO_OMNI_FREE = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
    OPENROUTER_GEMMA_4_26B_FREE = "google/gemma-4-26b-a4b-it:free"
    OPENROUTER_GEMMA_4_31B_FREE = "google/gemma-4-31b-it:free"
    OPENROUTER_LYRIA_3_PRO_PREVIEW = "google/lyria-3-pro-preview"
    OPENROUTER_LYRIA_3_CLIP_PREVIEW = "google/lyria-3-clip-preview"
    OPENROUTER_NEMOTRON_3_SUPER_FREE = "nvidia/nemotron-3-super-120b-a12b:free"
    OPENROUTER_NEMOTRON_3_NANO_FREE = "nvidia/nemotron-3-nano-30b-a3b:free"
    OPENROUTER_NEMOTRON_NANO_12B_FREE = "nvidia/nemotron-nano-12b-v2-vl:free"
    OPENROUTER_NEMOTRON_NANO_9B_FREE = "nvidia/nemotron-nano-9b-v2:free"
    OPENROUTER_GPT_OSS_20B_FREE = "openai/gpt-oss-20b:free"

    # Other Popular OpenRouter Models
    OPENROUTER_GPT_4O = "openai/gpt-4o"
    OPENROUTER_CLAUDE_3_5_SONNET = "anthropic/claude-3.5-sonnet"
    OPENROUTER_DEEPSEEK_R1 = "deepseek/deepseek-r1"


class Claim(BaseModel):
    id: str
    text: str


class ClaimVerdict(BaseModel):
    claim_id: str
    claim_text: str
    supported: bool
    evidence: str | None


class AnswerClaimAssessment(BaseModel):
    answer_claim_id: str
    category: Literal["matched", "contradicted", "irrelevant", "unverified"]
    matched_reference_claim_id: str | None = None
    explanation: str | None = None


class ClaimIntersection(BaseModel):
    assessments: list[AnswerClaimAssessment]


class RubricScore(BaseModel):
    reasoning: str = Field(description="step-by-step justification written before the score")
    score: float = Field(description="score from 0 to 5 per the rubric anchors")

class CombinedRubricScore(BaseModel):
    clarity: RubricScore
    coherence: RubricScore
    depth: RubricScore

class ClaimBasedScore(BaseModel):
    score: float
    reasoning: str
    details: list[AnswerClaimAssessment] | list[ClaimVerdict] | list[Any] = Field(default_factory=list)


class CriterionFeedback(BaseModel):
    status: Literal["available", "unavailable"] = "available"
    summary: str = Field(min_length=1)
    improvement_actions: list[str] = Field(default_factory=list, max_length=3)


class EvaluationFeedback(BaseModel):
    clarity: CriterionFeedback
    coherence: CriterionFeedback
    depth: CriterionFeedback


class EvaluationReport(BaseModel):
    question: str
    ground_truth: str
    answer: str
    results: dict[str, RubricScore | ClaimBasedScore]
    feedback: EvaluationFeedback | None = None

    def overall(self, weights: dict[str, float] | None = None) -> float:
        """Weighted (or simple) average of all criterion scores."""
        if weights is None:
            scores = [r.score for r in self.results.values()]
            return sum(scores) / len(scores) if scores else 0.0

        total_weight = sum(weights.get(k, 0.0) for k in self.results)
        if total_weight == 0:
            return 0.0
        return sum(
            self.results[k].score * weights.get(k, 0.0)
            for k in self.results
        ) / total_weight
