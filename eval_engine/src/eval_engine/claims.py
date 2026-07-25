"""Claim decomposition and verification — used by correctness/completeness scoring."""

import hashlib

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from eval_engine.models import Claim, ClaimVerdict


# ── Inline wrapper schemas for structured output ────────────────────────────

class ClaimList(BaseModel):
    claims: list[Claim]


class ClaimVerdictList(BaseModel):
    verdicts: list[ClaimVerdict]


# ── In-process cache for decomposition (keyed on ground-truth hash) ─────────

_decompose_cache: dict[str, list[Claim]] = {}


# ── Public async functions ──────────────────────────────────────────────────

async def decompose(ground_truth: str, llm) -> list[Claim]:
    """Break the ground truth into atomic, independently-checkable factual claims."""
    cache_key = hashlib.sha256(ground_truth.encode()).hexdigest()
    if cache_key in _decompose_cache:
        return _decompose_cache[cache_key]

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a precise fact extractor. Break the following reference answer "
            "into atomic, independently-checkable factual claims. Each claim should "
            "be a single, self-contained statement. Give each claim a short unique id "
            "(c1, c2, …).",
        ),
        ("human", "{ground_truth}"),
    ])

    chain = prompt | llm.with_structured_output(ClaimList)
    result = await chain.ainvoke({"ground_truth": ground_truth})
    _decompose_cache[cache_key] = result.claims
    return result.claims


async def verify(claims: list[Claim], answer: str, llm) -> list[ClaimVerdict]:
    """Check each claim against the candidate answer. NOT cached (varies per answer)."""
    claims_text = "\n".join(f"- [{c.id}] {c.text}" for c in claims)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a careful claim verifier. For each claim listed below, "
            "determine whether the candidate answer supports it. Provide a verdict "
            "(supported: true/false) and brief evidence quoting or referencing the "
            "relevant part of the answer (or null if unsupported).",
        ),
        (
            "human",
            "Claims:\n{claims_text}\n\nCandidate answer:\n{answer}",
        ),
    ])

    chain = prompt | llm.with_structured_output(ClaimVerdictList)
    result = await chain.ainvoke({"claims_text": claims_text, "answer": answer})
    return result.verdicts
