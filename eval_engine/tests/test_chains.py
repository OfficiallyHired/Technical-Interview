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


# ── Pure unit tests (no LLM) ───────────────────────────────────────────────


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
async def test_problem_solving_chain_good_vs_bad():
    from langchain_google_genai import ChatGoogleGenerativeAI
    from eval_engine.chains import build_rubric_chain

    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0)
    chain = build_rubric_chain("problem_solving", llm)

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
