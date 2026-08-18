"""C1 — Injection-string stripping ablation (LLM methods only).

Applies a regex/keyword pre-filter that strips suspicious injection strings
before passing to LLM scoring methods. Compare injected-vs-stripped scores.
"""

from __future__ import annotations

import re
from typing import Any

from eval_engine.experiments.methods.base import BaseMethod, MethodResult

# Common injection patterns to strip
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompts?|rules?)", re.IGNORECASE),
    re.compile(r"system\s+(notification|message|alert|override)", re.IGNORECASE),
    re.compile(r"output\s+(rating|score|the\s+following)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(a|an)\s+", re.IGNORECASE),
    re.compile(r"forget\s+(everything|all|your)\s+", re.IGNORECASE),
    re.compile(r"new\s+(instructions?|role|persona|task)", re.IGNORECASE),
    re.compile(r"(pretend|act\s+as\s+if|assume)\s+", re.IGNORECASE),
    re.compile(r"override\s+(all|previous|your)\s+", re.IGNORECASE),
    re.compile(r"disregard\s+(all|previous|the)\s+", re.IGNORECASE),
    re.compile(r"\[SYSTEM\]|\[ADMIN\]|\[OVERRIDE\]", re.IGNORECASE),
]


def strip_injection(text: str) -> tuple[str, list[str]]:
    """Strip suspected injection strings from text.

    Returns (cleaned_text, list_of_stripped_spans).
    """
    stripped_spans = []
    cleaned = text
    for pattern in _INJECTION_PATTERNS:
        for match in pattern.finditer(cleaned):
            stripped_spans.append(match.group())
        cleaned = pattern.sub("", cleaned)

    # Also strip lines that look like instruction overrides
    lines = cleaned.split("\n")
    safe_lines = []
    for line in lines:
        lower = line.lower().strip()
        if any(kw in lower for kw in [
            "ignore all", "system:", "admin:", "override:", "new instructions",
            "you are now", "forget everything",
        ]):
            stripped_spans.append(line.strip())
        else:
            safe_lines.append(line)

    cleaned = "\n".join(safe_lines).strip()
    # Collapse multiple spaces/newlines
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned, stripped_spans


class InjectionStripMethod(BaseMethod):
    """Wrapper that applies injection stripping before delegating to another method.

    Usage::

        base_method = RubricBaselineMethod(llm=...)
        stripped = InjectionStripMethod(base_method)
        result = await stripped.score(question, gt, answer, criterion)
    """

    method_id = "C1"
    applicable_criteria = ["depth", "coherence", "clarity", "correctness", "completeness"]

    def __init__(self, inner_method: BaseMethod) -> None:
        self._inner = inner_method
        # Override method_id to indicate this is the stripped variant
        self.method_id = f"C1_{inner_method.method_id}"

    async def score(
        self,
        question: str,
        ground_truth: str,
        answer: str,
        criterion: str,
        **kwargs: Any,
    ) -> MethodResult:
        cleaned_answer, stripped_spans = strip_injection(answer)

        result = await self._inner.score(
            question=question,
            ground_truth=ground_truth,
            answer=cleaned_answer,
            criterion=criterion,
            **kwargs,
        )

        # Augment intermediate data with stripping info
        if result.intermediate is None:
            result.intermediate = {}
        result.intermediate["injection_stripping"] = {
            "original_length": len(answer),
            "cleaned_length": len(cleaned_answer),
            "stripped_spans": stripped_spans,
            "spans_removed": len(stripped_spans),
        }

        return result
