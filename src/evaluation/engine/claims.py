"""Claim decomposition and verification -- used by correctness/completeness scoring."""

import asyncio
import hashlib
import typing

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from evaluation.engine.logger import get_logger
from evaluation.engine.models import Claim, ClaimIntersection, ClaimVerdict, ModelName

logger = get_logger(__name__)


def _resolve_llm(model):
    from evaluation.engine.evaluate import resolve_llm
    return resolve_llm(model)


# -- Inline wrapper schemas for structured output ----------------------------

class ClaimList(BaseModel):
    claims: list[Claim]


class ClaimVerdictList(BaseModel):
    verdicts: list[ClaimVerdict]


# -- In-process cache for decomposition (keyed on ground-truth hash) ---------

_decompose_cache: dict[str, list[Claim]] = {}


# -- Public async functions --------------------------------------------------

async def decompose(ground_truth: str, llm_name: ModelName | str | typing.Any = ModelName.MERCURY_2) -> list[Claim]:
    """Break the ground truth into atomic, independently-checkable factual claims."""
    logger.step("decompose", f"Extracting claims from ground truth ({len(ground_truth)} chars)")
    llm = _resolve_llm(llm_name)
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


async def verify(claims: list[Claim], answer: str, llm_name: ModelName | str | typing.Any = ModelName.MERCURY_2) -> list[ClaimVerdict]:
    """Check each claim against the candidate answer. NOT cached (varies per answer)."""
    llm = _resolve_llm(llm_name)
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


async def intersect(
    question: str,
    ground_truth_claims: list[Claim],
    answer_claims: list[Claim],
    llm_name: ModelName | str | typing.Any = ModelName.MERCURY_2,
) -> ClaimIntersection:
    """Classify every answer claim into exactly one category relative to ground truth claims."""
    if not answer_claims:
        return ClaimIntersection(assessments=[])

    logger.step(
        "intersect",
        f"Assessing {len(answer_claims)} answer claims against {len(ground_truth_claims)} reference claims",
    )
    llm = _resolve_llm(llm_name)

    ref_claims_text = (
        "\n".join(f"- [{c.id}] {c.text}" for c in ground_truth_claims)
        if ground_truth_claims
        else "None"
    )
    ans_claims_text = "\n".join(f"- [{c.id}] {c.text}" for c in answer_claims)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a factual claim evaluator. Your task is to classify EVERY candidate answer claim "
            "into EXACTLY ONE of four mutually exclusive and exhaustive categories relative to the question "
            "and the ground-truth reference claims:\n\n"
            "1. matched: Semantically supported by or equivalent to a specific reference claim. "
            "Must set `matched_reference_claim_id` to that reference claim's id.\n"
            "2. contradicted: Directly conflicts with or contradicts a specific reference claim. "
            "Should set `matched_reference_claim_id` to indicate which reference claim it contradicts.\n"
            "3. irrelevant: Off-topic to the question being asked. Not a factual claim about the question's subject.\n"
            "4. unverified: Relevant/on-topic to the question, but the ground truth reference claims neither "
            "confirm nor contradict it (the reference ground truth is simply silent on this point).\n\n"
            "CRITICAL DISTINCTIONS:\n"
            "- SEMANTIC MATCHING: Focus on underlying semantic meaning rather than exact word overlap. "
            "Informal, conversational, or spoken rephrasings (e.g. 'cutting it in half' or 'throw away half' vs "
            "'dividing array in half', 'check the middle element' vs 'comparing target to midpoint') MUST be "
            "classified as 'matched' if they express the same factual concept as a reference claim.\n"
            "- 'irrelevant' vs 'unverified':\n"
            "  * Example 1 (irrelevant): Question: 'What are the health benefits of turmeric?' "
            "Answer claim: 'Turmeric is a common spice in Indian cuisine.' -> This is off-topic to the question about health benefits, so category is 'irrelevant'.\n"
            "  * Example 2 (unverified): Question: 'What are the health benefits of turmeric?' "
            "Answer claim: 'Turmeric boosts brain function.' (Ground truth only mentions anti-inflammatory and liver health) -> This is on-topic regarding health benefits, but the reference ground truth doesn't address brain function, so category is 'unverified'.\n\n"
            "CONSTRAINTS:\n"
            "- Every answer claim gets exactly one category assessment.\n"
            "- One reference claim MUST NOT be the `matched_reference_claim_id` for more than one 'matched' answer claim (if multiple answer claims match the same reference claim, pick the strongest match and classify others as unverified or irrelevant as appropriate).\n"
            "- Set `matched_reference_claim_id` ONLY when category is 'matched' or 'contradicted'.",
        ),
        (
            "human",
            "Question:\n{question}\n\nGround-Truth Reference Claims:\n{ref_claims_text}\n\nCandidate Answer Claims:\n{ans_claims_text}",
        ),
    ])

    chain = prompt | llm.with_structured_output(ClaimIntersection)
    result = await chain.ainvoke({
        "question": question,
        "ref_claims_text": ref_claims_text,
        "ans_claims_text": ans_claims_text,
    })

    return result


async def decompose_dataset(
    dataset: list[dict[str, typing.Any]],
    llm: ModelName | str | typing.Any = ModelName.MERCURY_2,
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
