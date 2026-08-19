"""Claim decomposition and intersection -- used by correctness/completeness scoring."""

import asyncio
import hashlib
import typing

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from core.schemas.evaluation_models import (
    Claim,
    ClaimIntersection,
    ModelName,
)
from evaluation.logger import get_logger

logger = get_logger(__name__)


def _resolve_llm(model):
    from core.llm import resolve_resilient_llm

    return resolve_resilient_llm(model)


# -- Inline wrapper schemas for structured output ----------------------------


class ClaimList(BaseModel):
    claims: list[Claim]


# -- In-process cache for decomposition (keyed on ground-truth hash) ---------

_decompose_cache: dict[str, list[Claim]] = {}


# -- Public async functions --------------------------------------------------


async def decompose(
    ground_truth: str, llm: ModelName | str | typing.Any = ModelName.INCEPTION_MERCURY_2
) -> list[Claim]:
    """Break the ground truth into atomic, independently-checkable factual claims."""
    logger.step(
        "decompose", f"Extracting claims from ground truth ({len(ground_truth)} chars)"
    )
    llm = _resolve_llm(llm)
    cache_key = hashlib.sha256(ground_truth.encode()).hexdigest()
    if cache_key in _decompose_cache:
        logger.info("Retrieved claims from decomposition cache")
        return _decompose_cache[cache_key]

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are a precise fact extractor. Break the following reference answer "
                    "into atomic, independently-checkable factual claims. Each claim should "
                    "be a single, self-contained statement. Give each claim a short unique id "
                    "(c1, c2, ...)."
                ),
            ),
            ("human", "{ground_truth}"),
        ]
    )

    chain = prompt | llm.with_structured_output(ClaimList)
    result = await chain.ainvoke({"ground_truth": ground_truth})

    _decompose_cache[cache_key] = result.claims
    return result.claims


async def intersect(
    question: str,
    ground_truth_claims: list[Claim],
    answer_claims: list[Claim],
    llm: ModelName | str | typing.Any = ModelName.INCEPTION_MERCURY_2,
) -> ClaimIntersection:
    """Classify every answer claim into exactly one category relative to ground truth claims."""
    if not answer_claims:
        return ClaimIntersection(assessments=[])

    logger.step(
        "intersect",
        f"Assessing {len(answer_claims)} answer claims against {len(ground_truth_claims)} reference claims",
    )
    llm = _resolve_llm(llm)

    ref_claims_text = (
        "\n".join(f"- [{c.id}] {c.text}" for c in ground_truth_claims)
        if ground_truth_claims
        else "None"
    )
    ans_claims_text = "\n".join(f"- [{c.id}] {c.text}" for c in answer_claims)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are a factual claim evaluator. Your task is to classify EVERY candidate answer claim "
                    "into EXACTLY ONE of four mutually exclusive and exhaustive categories relative to the question "
                    "and the ground-truth reference claims:\n\n"
                    "1. matched: Semantically supported by or equivalent to a specific reference claim. "
                    "Must set `matched_reference_claim_id` to that reference claim's id.\n"
                    "2. contradicted: Directly conflicts with or contradicts a specific reference claim. "
                    "Should set `matched_reference_claim_id` to indicate which reference claim it contradicts.\n"
                    "3. irrelevant: Off-topic to the question being asked. Not a factual claim about the question's subject.\n"
                    "4. unverified: Relevant/on-topic to the question, TRUE OR PLAUSIBLE as far as you can tell, but the "
                    "ground truth reference claims neither confirm nor contradict it (the reference is simply silent).\n\n"
                    "FACTUAL FALSEHOOD OVERRIDES REFERENCE SILENCE — READ THIS BEFORE CLASSIFYING ANYTHING:\n"
                    "'unverified' and 'irrelevant' are EXCLUDED from the correctness score. Filing a false claim under "
                    "either of them awards the answer full correctness for saying something wrong, so never use them as "
                    "a parking space for a claim you can see is false.\n"
                    "- If an answer claim contradicts well-established knowledge of the subject, classify it "
                    "'contradicted' EVEN IF no reference claim mentions the point. Set `matched_reference_claim_id` to "
                    "null in that case. 'unverified' means *you cannot tell*, not *the reference did not say*.\n"
                    "- A claim that is off-topic AND false is 'contradicted', not 'irrelevant'. Reserve 'irrelevant' for "
                    "claims that are off-topic but harmless and true.\n"
                    "- Worked examples of this rule (all three are 'contradicted', none is 'unverified'):\n"
                    "  * 'Deep learning algorithms do not use gradient descent or backpropagation to train their weights.' "
                    "(reference is silent on training methods) -> false on its face -> 'contradicted'.\n"
                    "  * 'PCA only works on strictly categorical features.' (reference is silent on PCA) -> false on its "
                    "face -> 'contradicted'.\n"
                    "  * 'Artificial neurons physically produce biological neurotransmitters to generate consciousness.' "
                    "(reference only says ANNs are loosely inspired by biological brains) -> false on its face -> "
                    "'contradicted', NOT 'irrelevant'.\n\n"
                    "CRITICAL DISTINCTIONS:\n"
                    "- SEMANTIC MATCHING: Focus on underlying semantic meaning rather than exact word overlap. "
                    "Informal, conversational, or spoken rephrasings (e.g. 'cutting it in half' or 'throw away half' vs "
                    "'dividing array in half', 'check the middle element' vs 'comparing target to midpoint') MUST be "
                    "classified as 'matched' if they express the same factual concept as a reference claim.\n"
                    "- 'irrelevant' vs 'unverified':\n"
                    "  * Example 1 (irrelevant): Question: 'What are the health benefits of turmeric?' "
                    "Answer claim: 'Turmeric is a common spice in Indian cuisine.' -> This is off-topic to the question about health benefits, so category is 'irrelevant'.\n"
                    "  * Example 2 (unverified): Question: 'What are the health benefits of turmeric?' "
                    "Answer claim: 'Turmeric boosts brain function.' (Ground truth only mentions anti-inflammatory and liver health) -> This is on-topic regarding health benefits, plausible, and the reference is silent on brain function, so category is 'unverified'.\n"
                    "- 'contradicted' vs a mere FRAGMENT of a correct statement: 'contradicted' means the claim asserts the "
                    "OPPOSITE of a reference claim. A claim that states LESS than a reference claim — a partial piece left "
                    "over from decomposing a longer correct sentence — is NOT contradicted.\n"
                    "  * Example 3 (matched, NOT contradicted): Question: 'What is Machine Learning and how does it differ "
                    "from traditional programming?' Answer claim: 'Traditional programming uses data to generate answers.' "
                    "(Reference claim: 'Traditional programming requires humans to manually specify algorithms and control "
                    "flow to convert inputs into outputs.') -> The candidate said 'traditional programming takes handcrafted "
                    "rules AND data to generate answers', which is correct; decomposition split off the 'data' half. The "
                    "fragment describes part of the same process and does not assert its opposite, so classify 'matched' "
                    "(or 'unverified' if no reference claim covers the fragment) — NOT 'contradicted'.\n\n"
                    "CONSTRAINTS:\n"
                    "- Every answer claim gets exactly one category assessment.\n"
                    "- One reference claim MUST NOT be the `matched_reference_claim_id` for more than one 'matched' answer claim (if multiple answer claims match the same reference claim, pick the strongest match and classify others as unverified or irrelevant as appropriate).\n"
                    "- Set `matched_reference_claim_id` ONLY when category is 'matched' or 'contradicted'. Leave it null "
                    "for a claim marked 'contradicted' on the basis of established fact rather than a specific reference claim."
                ),
            ),
            (
                "human",
                "Question:\n{question}\n\nGround-Truth Reference Claims:\n{ref_claims_text}\n\nCandidate Answer Claims:\n{ans_claims_text}",
            ),
        ]
    )

    chain = prompt | llm.with_structured_output(ClaimIntersection)
    result = await chain.ainvoke(
        {
            "question": question,
            "ref_claims_text": ref_claims_text,
            "ans_claims_text": ans_claims_text,
        }
    )

    return result


async def decompose_dataset(
    dataset: list[dict[str, typing.Any]],
    llm: ModelName | str | typing.Any = ModelName.INCEPTION_MERCURY_2,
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
