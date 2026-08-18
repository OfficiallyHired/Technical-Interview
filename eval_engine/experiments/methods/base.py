"""Base class and result dataclass for all experiment methods."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class MethodResult:
    """Standardised output from every evaluation method."""

    score_raw: float | None = None
    score_normalized: float | None = None  # rescaled to 0–1
    raw_output: str | None = None
    intermediate: dict[str, Any] | None = None
    model_name: str | None = None
    temperature: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    estimated_cost_usd: float | None = None
    latency_ms: float | None = None
    error: str | None = None


from langchain_core.callbacks import AsyncCallbackHandler

class TokenHandler(AsyncCallbackHandler):
    def __init__(self):
        self.prompt_tokens = 0
        self.completion_tokens = 0

    async def on_llm_end(self, response, **kwargs):
        if response.llm_output and "token_usage" in response.llm_output:
            usage = response.llm_output["token_usage"]
            self.prompt_tokens += usage.get("prompt_tokens", 0)
            self.completion_tokens += usage.get("completion_tokens", 0)

def normalize_score(raw: float, scale_min: float = 0.0, scale_max: float = 5.0) -> float:
    """Rescale a raw score to [0, 1]."""
    if scale_max == scale_min:
        return 0.0
    return max(0.0, min(1.0, (raw - scale_min) / (scale_max - scale_min)))



class BaseMethod(ABC):
    """Abstract base for all experiment methods."""

    method_id: str = "UNSET"
    applicable_criteria: list[str] = []

    @abstractmethod
    async def score(
        self,
        question: str,
        ground_truth: str,
        answer: str,
        criterion: str,
        **kwargs: Any,
    ) -> MethodResult:
        """Score a single (question, answer) pair on a given criterion."""
        ...

    def is_applicable(self, criterion: str) -> bool:
        """Check if this method applies to the given criterion."""
        if not self.applicable_criteria:
            return True
        return criterion in self.applicable_criteria
