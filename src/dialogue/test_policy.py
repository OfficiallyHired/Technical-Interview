"""Deterministic-policy unit tests. No LLM, no API key -- imports only policy + state."""

from core.schemas.dialogue import Action, FollowUpType
from dialogue.policy import (
    CLUELESS_FLOOR,
    FOLLOWUP_CAP,
    SATISFACTORY_THRESHOLD,
    decide_next_action,
)

GOOD = 5.0
BAD = SATISFACTORY_THRESHOLD - 1.0  # comfortably below threshold


def scores(**overrides: float) -> dict[str, float]:
    base = {
        c: GOOD
        for c in ("correctness", "completeness", "clarity", "coherence", "depth")
    }
    base.update(overrides)
    return base


def test_all_good_moves_on():
    assert decide_next_action(scores(), 0).action == Action.MOVE_TO_NEXT_QUESTION


def test_correctness_outranks_depth():
    # Both weak; the strict hierarchy must pick correctness (CORRECTION) first.
    turn = decide_next_action(scores(correctness=BAD, depth=BAD), 0)
    assert turn.action == Action.ASK_FOLLOW_UP
    assert turn.follow_up_type == FollowUpType.CORRECTION


def test_completeness_outranks_depth():
    turn = decide_next_action(scores(completeness=BAD, depth=BAD), 0)
    assert turn.follow_up_type == FollowUpType.ADDITIONAL_FACTS


def test_depth_outranks_clarity():
    turn = decide_next_action(scores(depth=BAD, clarity=BAD), 0)
    assert turn.follow_up_type == FollowUpType.MODIFICATION_OF_CONDITIONS


def test_clarity_alone_triggers_clarification():
    turn = decide_next_action(scores(clarity=BAD), 0)
    assert turn.follow_up_type == FollowUpType.CLARIFICATION


def test_coherence_never_triggers_a_followup():
    # coherence is scored but unmapped -> it must never cause a probe.
    assert (
        decide_next_action(scores(coherence=0.0), 0).action
        == Action.MOVE_TO_NEXT_QUESTION
    )


def test_cap_forces_move_on():
    turn = decide_next_action(scores(correctness=BAD), FOLLOWUP_CAP)
    assert turn.action == Action.MOVE_TO_NEXT_QUESTION
    assert turn.reason == "follow-up cap reached"


def test_clueless_candidate_moves_on():
    floor = CLUELESS_FLOOR - 0.5
    turn = decide_next_action(
        scores(
            correctness=floor,
            completeness=floor,
            clarity=floor,
            coherence=floor,
            depth=floor,
        ),
        0,
    )
    assert turn.action == Action.MOVE_TO_NEXT_QUESTION


def test_is_deterministic():
    a = decide_next_action(scores(correctness=BAD, depth=BAD), 0)
    b = decide_next_action(scores(correctness=BAD, depth=BAD), 0)
    assert a == b


if __name__ == "__main__":
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_"):
            _fn()
    print("all policy tests passed")
