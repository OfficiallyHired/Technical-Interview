"""Tests for chains, claims, and scoring logic."""

import pytest

from eval_engine.chains import score_completeness, score_correctness
from eval_engine.models import Claim, ClaimVerdict

# ── Fixtures ────────────────────────────────────────────────────────────────

QUESTION = "What is the time complexity of binary search? Explain why"

GOOD_ANSWER = (
    "Binary search has O(log n) time complexity. It works by repeatedly "
    "halving the search interval: compare the target with the middle element, "
    "then discard the half that cannot contain the target. This requires the "
    "input array to be sorted."
)

BAD_ANSWER = (
    "Binary search is a search algorithm. It is used in computer science. "
    "Arrays can be sorted. Algorithms have complexity. Trees exist."
)

# Wording is genuinely ambiguous and hard to parse — used for the clarity test
UNCLEAR_ANSWER = (
    "So basically the thing with binary search is it does the thing where it "
    "kind of goes through and like, the complexity is, well it depends but "
    "sort of logarithmic-ish, because the array gets split but not always "
    "in the way you'd think, and the element is found or not found depending "
    "on whether the conditions of the search being done are met or not met."
)

GROUND_TRUTH = (
    "Binary search runs in O(log n) time. It repeatedly divides the sorted "
    "array in half, comparing the target to the midpoint, and discarding the "
    "irrelevant half each iteration."
)


def test_model_name_enum_and_resolver():
    from eval_engine.models import ModelName
    from eval_engine.evaluate import resolve_llm

    assert ModelName.GEMINI_FLASH == "gemini-2.0-flash"
    assert ModelName.GEMINI_1_5_PRO == "gemini-1.5-pro"
    assert ModelName.GEMINI_2_0_FLASH == "gemini-2.0-flash"

    # Test resolver returns Chat model with correct model name
    llm1 = resolve_llm(ModelName.GEMINI_1_5_PRO)
    assert getattr(llm1, "model", None) == "gemini-1.5-pro"

    llm2 = resolve_llm("gemini-2.0-flash")
    assert getattr(llm2, "model", None) == "gemini-2.0-flash"


@pytest.mark.asyncio
async def test_score_correctness_math():
    """Verify precision math with hand-constructed verdicts."""
    claims = [
        Claim(id="c1", text="Binary search is O(log n)"),
        Claim(id="c2", text="It halves the search space each step"),
        Claim(id="c3", text="The input must be sorted"),
        Claim(id="c4", text="It compares to the middle element"),
    ]
    verdicts = [
        ClaimVerdict(claim_id="c1", claim_text=claims[0].text, supported=True, evidence="states O(log n)"),
        ClaimVerdict(claim_id="c2", claim_text=claims[1].text, supported=True, evidence="halving"),
        ClaimVerdict(claim_id="c3", claim_text=claims[2].text, supported=False, evidence=None),
        ClaimVerdict(claim_id="c4", claim_text=claims[3].text, supported=True, evidence="midpoint"),
    ]

    result = await score_correctness(claims, verdicts)
    # 3 of 4 supported → 0.75 * 5 = 3.75
    assert result.score == pytest.approx(3.75, abs=0.01)
    assert "3 of 4" in result.reasoning


@pytest.mark.asyncio
async def test_score_completeness_math():
    """Verify recall math with hand-constructed verdicts."""
    claims = [
        Claim(id="c1", text="Binary search is O(log n)"),
        Claim(id="c2", text="It halves the search space each step"),
    ]
    verdicts = [
        ClaimVerdict(claim_id="c1", claim_text=claims[0].text, supported=True, evidence="yes"),
        ClaimVerdict(claim_id="c2", claim_text=claims[1].text, supported=True, evidence="yes"),
    ]

    result = await score_completeness(claims, verdicts)
    # 2 of 2 → 1.0 * 5 = 5.0
    assert result.score == pytest.approx(5.0, abs=0.01)
    assert "2 of 2" in result.reasoning


@pytest.mark.asyncio
async def test_score_completeness_empty_claims():
    """No claims → score should be 1.0 with a note."""
    result = await score_completeness([], [])
    assert result.score == 1.0
    assert "no claims" in result.reasoning.lower()


@pytest.mark.asyncio
async def test_score_correctness_from_intersection_zero_claims():
    from eval_engine.chains import score_correctness_from_intersection
    from eval_engine.models import ClaimIntersection

    result = await score_correctness_from_intersection([], ClaimIntersection(assessments=[]))
    assert result.score == 0.0
    assert "no factual claims" in result.reasoning.lower()


@pytest.mark.asyncio
async def test_score_correctness_from_intersection_worked_example():
    """Verify correctness score with the 6-claim worked example under both policies."""
    from eval_engine.chains import score_correctness_from_intersection
    from eval_engine.models import AnswerClaimAssessment, Claim, ClaimIntersection

    answer_claims = [Claim(id=f"a{i}", text=f"claim {i}") for i in range(1, 7)]
    intersection = ClaimIntersection(
        assessments=[
            AnswerClaimAssessment(answer_claim_id="a1", category="irrelevant"),
            AnswerClaimAssessment(answer_claim_id="a2", category="contradicted", matched_reference_claim_id="ref1"),
            AnswerClaimAssessment(answer_claim_id="a3", category="unverified"),
            AnswerClaimAssessment(answer_claim_id="a4", category="matched", matched_reference_claim_id="ref2"),
            AnswerClaimAssessment(answer_claim_id="a5", category="matched", matched_reference_claim_id="ref3"),
            AnswerClaimAssessment(answer_claim_id="a6", category="matched", matched_reference_claim_id="ref4"),
        ]
    )

    # Default policy: UNVERIFIED_COUNTS_AS_INCORRECT = False
    # total = 3 matched + 1 contradicted = 4. score = 3 / 4 * 5 = 3.75
    result_default = await score_correctness_from_intersection(
        answer_claims, intersection, unverified_counts_as_incorrect=False
    )
    assert result_default.score == pytest.approx(3.75, abs=0.01)
    assert "(excluded)" in result_default.reasoning

    # Flipped policy: UNVERIFIED_COUNTS_AS_INCORRECT = True
    # total = 3 matched + 1 contradicted + 1 unverified = 5. score = 3 / 5 * 5 = 3.0
    result_flipped = await score_correctness_from_intersection(
        answer_claims, intersection, unverified_counts_as_incorrect=True
    )
    assert result_flipped.score == pytest.approx(3.0, abs=0.01)
    assert "(counted as incorrect)" in result_flipped.reasoning


@pytest.mark.asyncio
async def test_score_correctness_and_completeness_from_intersection_four_categories():
    """Test all four categories fixture as specified in acceptance criteria."""
    from eval_engine.chains import (
        score_completeness_from_intersection,
        score_correctness_from_intersection,
    )
    from eval_engine.models import AnswerClaimAssessment, Claim, ClaimIntersection

    ref_claims = [
        Claim(id="ref1", text="Turmeric contains curcumin"),
        Claim(id="ref2", text="Curcumin has anti-inflammatory properties"),
        Claim(id="ref3", text="Turmeric supports liver health"),
    ]
    ans_claims = [
        Claim(id="a1", text="Curcumin has anti-inflammatory properties"),
        Claim(id="a2", text="Turmeric causes hair loss"),
        Claim(id="a3", text="Turmeric boosts brain function"),
        Claim(id="a4", text="Turmeric is a common spice in Indian cuisine"),
    ]

    intersection = ClaimIntersection(
        assessments=[
            AnswerClaimAssessment(
                answer_claim_id="a1",
                category="matched",
                matched_reference_claim_id="ref2",
            ),
            AnswerClaimAssessment(
                answer_claim_id="a2",
                category="contradicted",
                matched_reference_claim_id="ref3",
            ),
            AnswerClaimAssessment(
                answer_claim_id="a3",
                category="unverified",
            ),
            AnswerClaimAssessment(
                answer_claim_id="a4",
                category="irrelevant",
            ),
        ]
    )

    assert len(intersection.assessments) == 4

    # Default policy: UNVERIFIED_COUNTS_AS_INCORRECT = False
    # Denominator = 2 (1 matched + 1 contradicted). Numerator = 1. Score = 1/2 * 5 = 2.50
    corr_default = await score_correctness_from_intersection(
        ans_claims, intersection, unverified_counts_as_incorrect=False
    )
    assert corr_default.score == pytest.approx(2.50, abs=0.01)

    # Flipped policy: UNVERIFIED_COUNTS_AS_INCORRECT = True
    # Denominator = 3 (1 matched + 1 contradicted + 1 unverified). Numerator = 1. Score = 1/3 * 5 = 1.67
    corr_flipped = await score_correctness_from_intersection(
        ans_claims, intersection, unverified_counts_as_incorrect=True
    )
    assert corr_flipped.score == pytest.approx(1.67, abs=0.01)

    # Completeness: 1 reference claim covered (ref2) out of 3. Recall = 1/3 * 5 = 1.67
    comp = await score_completeness_from_intersection(ref_claims, intersection)
    assert comp.score == pytest.approx(1.67, abs=0.01)


@pytest.mark.asyncio
async def test_intersect_empty_answer_claims():
    """Empty answer_claims returns ClaimIntersection(assessments=[]) without LLM call."""
    from eval_engine.claims import intersect
    from eval_engine.models import Claim

    ref_claims = [Claim(id="ref1", text="Turmeric contains curcumin")]
    result = await intersect(
        question="What is turmeric?",
        ground_truth_claims=ref_claims,
        answer_claims=[],
    )
    assert result.assessments == []


# ── Integration tests (live LLM — skip without API keys) ───────────────────


@pytest.mark.integration
@pytest.mark.asyncio
async def test_clarity_chain_good_vs_bad():
    from langchain_google_genai import ChatGoogleGenerativeAI
    from eval_engine.chains import build_rubric_chain

    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0)
    chain = build_rubric_chain("clarity", llm)

    good = await chain.ainvoke({"question": QUESTION, "answer": GOOD_ANSWER})
    bad = await chain.ainvoke({"question": QUESTION, "answer": UNCLEAR_ANSWER})
    assert good.score > bad.score


@pytest.mark.integration
@pytest.mark.asyncio
async def test_coherence_chain_good_vs_bad():
    from langchain_google_genai import ChatGoogleGenerativeAI
    from eval_engine.chains import build_rubric_chain

    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0)
    chain = build_rubric_chain("coherence", llm)

    good = await chain.ainvoke({"question": QUESTION, "answer": GOOD_ANSWER})
    bad = await chain.ainvoke({"question": QUESTION, "answer": BAD_ANSWER})
    assert good.score > bad.score


@pytest.mark.integration
@pytest.mark.asyncio
async def test_depth_chain_good_vs_bad():
    from langchain_google_genai import ChatGoogleGenerativeAI
    from eval_engine.chains import build_rubric_chain

    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0)
    chain = build_rubric_chain("depth", llm)

    good = await chain.ainvoke({
        "question": QUESTION, "answer": GOOD_ANSWER, "ground_truth": GROUND_TRUTH
    })
    bad = await chain.ainvoke({
        "question": QUESTION, "answer": BAD_ANSWER, "ground_truth": GROUND_TRUTH
    })
    assert good.score > bad.score


@pytest.mark.integration
@pytest.mark.asyncio
async def test_decompose_returns_multiple_claims():
    from langchain_google_genai import ChatGoogleGenerativeAI
    from eval_engine.claims import decompose

    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0)
    result = await decompose(GROUND_TRUTH, llm)
    assert len(result) >= 2
    assert all(isinstance(c, Claim) for c in result)
