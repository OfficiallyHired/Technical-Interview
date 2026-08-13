from __future__ import annotations

from statistics import fmean

from core.schemas.dialogue import Action, FollowUpType, TurnEvaluation

SATISFACTORY_THRESHOLD = 3.5
CLUELESS_FLOOR = 1.0
FOLLOWUP_CAP = 2

CRITERION_TO_FOLLOWUP: dict[str, FollowUpType] = {
    "correctness": FollowUpType.CORRECTION,
    "completeness": FollowUpType.ADDITIONAL_FACTS,
    "depth": FollowUpType.MODIFICATION_OF_CONDITIONS,
    "clarity": FollowUpType.CLARIFICATION,
}


def decide_next_action(
    scores: dict[str, float], follow_ups_asked: int
) -> TurnEvaluation:
    overall = fmean(scores.values()) if scores else 0.0
    mapped = {c: scores[c] for c in CRITERION_TO_FOLLOWUP if c in scores}

    def verdict(
        action: Action, follow_up_type: FollowUpType | None, reason: str
    ) -> TurnEvaluation:
        return TurnEvaluation(
            scores=scores,
            overall=overall,
            action=action,
            follow_up_type=follow_up_type,
            reason=reason,
        )

    if follow_ups_asked >= FOLLOWUP_CAP:
        return verdict(Action.MOVE_TO_NEXT_QUESTION, None, "follow-up cap reached")

    if not mapped or max(mapped.values()) < CLUELESS_FLOOR:
        return verdict(
            Action.MOVE_TO_NEXT_QUESTION,
            None,
            "candidate clueless -- no signal to extract",
        )

    for criterion, follow_up_type in CRITERION_TO_FOLLOWUP.items():
        if criterion in mapped and mapped[criterion] < SATISFACTORY_THRESHOLD:
            return verdict(
                Action.ASK_FOLLOW_UP,
                follow_up_type,
                f"{criterion} below threshold ({mapped[criterion]:.2f})",
            )

    return verdict(Action.MOVE_TO_NEXT_QUESTION, None, "answer satisfactory")
