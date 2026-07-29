"""Claim decomposition and verification -- used by correctness/completeness scoring."""

import asyncio
import hashlib
import typing

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from eval_engine.logger import get_logger
from eval_engine.models import Claim, ClaimVerdict, ModelName

logger = get_logger(__name__)


def _resolve_llm(model):
    from eval_engine.evaluate import resolve_llm
    return resolve_llm(model)


# -- Inline wrapper schemas for structured output ----------------------------

class ClaimList(BaseModel):
    claims: list[Claim]


class ClaimVerdictList(BaseModel):
    verdicts: list[ClaimVerdict]


# -- In-process cache for decomposition (keyed on ground-truth hash) ---------

_decompose_cache: dict[str, list[Claim]] = {}


# -- Public async functions --------------------------------------------------

async def decompose(ground_truth: str, llm: ModelName | str | typing.Any = ModelName.GEMINI_FLASH) -> list[Claim]:
    """Break the ground truth into atomic, independently-checkable factual claims."""
    logger.step("decompose", f"Extracting claims from ground truth ({len(ground_truth)} chars)")
    llm = _resolve_llm(llm)
    cache_key = hashlib.sha256(ground_truth.encode()).hexdigest()
    if cache_key in _decompose_cache:
        logger.info("Retrieved claims from decomposition cache")
        return _decompose_cache[cache_key]

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a precise fact extractor. Break the following reference answer "
            "into atomic, independently-checkable factual claims. Each claim should "
            "be a single, self-contained statement. Give each claim a short unique id "
            "(c1, c2, ...).",
        ),
        ("human", "{ground_truth}"),
    ])

    chain = prompt | llm.with_structured_output(ClaimList)
    result = await chain.ainvoke({"ground_truth": ground_truth})

    _decompose_cache[cache_key] = result.claims
    return result.claims


async def verify(claims: list[Claim], answer: str, llm: ModelName | str | typing.Any = ModelName.GEMINI_FLASH) -> list[ClaimVerdict]:
    """Check each claim against the candidate answer. NOT cached (varies per answer)."""
    llm = _resolve_llm(llm)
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


async def decompose_dataset(
    dataset: list[dict[str, typing.Any]],
    llm: ModelName | str | typing.Any = ModelName.GEMINI_FLASH,
    offset: int = 0,
    limit: int | None = None,
    batch_size: int | None = None,
    delay: float = 0.0,
    concurrency: int = 5,
) -> list[dict[str, typing.Any]]:
    """
    Decompose ground-truth answers for a dataset of questions.
    
    :param dataset: List of dicts containing 'question' and 'ground_truth' (or 'reference_answer').
    :param llm: The LangChain LLM instance, ModelName enum, or string model name.
    :param offset: Starting index in the dataset (default: 0).
    :param limit: Maximum number of items (n) to process from offset.
    :param batch_size: Number of questions (o) to process per batch. If None, process all at once.
    :param delay: Pause duration in seconds between batches to avoid API rate limits.
    :param concurrency: Maximum concurrent LLM API requests.
    :return: Processed list of items with an added 'claims' field.
    """
    llm = _resolve_llm(llm)
    start_idx = max(0, offset)
    end_idx = start_idx + limit if limit is not None else len(dataset)
    items_to_process = dataset[start_idx:end_idx]

    if not items_to_process:
        return []

    semaphore = asyncio.Semaphore(concurrency)

    async def _process_item(item: dict[str, typing.Any]) -> dict[str, typing.Any]:
        async with semaphore:
            gt = item.get("ground_truth") or item.get("reference_answer") or ""
            if not gt:
                claims_list = []
            else:
                claims_objects = await decompose(gt, llm)
                claims_list = [c.model_dump() for c in claims_objects]

            result = dict(item)
            result["claims"] = claims_list
            return result

    results: list[dict[str, typing.Any]] = []

    if batch_size is not None and batch_size > 0:
        for i in range(0, len(items_to_process), batch_size):
            chunk = items_to_process[i : i + batch_size]
            tasks = [_process_item(item) for item in chunk]
            chunk_results = await asyncio.gather(*tasks)
            results.extend(chunk_results)

            if i + batch_size < len(items_to_process) and delay > 0:
                await asyncio.sleep(delay)
    else:
        tasks = [_process_item(item) for item in items_to_process]
        results = list(await asyncio.gather(*tasks))

    return results
