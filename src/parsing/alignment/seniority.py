from __future__ import annotations

from core.schemas import SeniorityLevel

_RANK: dict[SeniorityLevel, int] = {
    SeniorityLevel.INTERN: 0,
    SeniorityLevel.JUNIOR: 1,
    SeniorityLevel.MID: 2,
    SeniorityLevel.SENIOR: 3,
    SeniorityLevel.STAFF: 4,
    SeniorityLevel.LEAD: 4,
    SeniorityLevel.PRINCIPAL: 5,
}


def _levels_below(candidate: SeniorityLevel | None, role: SeniorityLevel | None) -> int:
    if candidate is None or role is None:
        return 0
    return max(_RANK[role] - _RANK[candidate], 0)


def is_under_levelled(
    candidate: SeniorityLevel | None, role: SeniorityLevel | None
) -> bool:
    return _levels_below(candidate, role) > 0


def seniority_note(
    candidate: SeniorityLevel | None, role: SeniorityLevel | None
) -> str | None:
    if candidate is None or role is None:
        return None
    if not is_under_levelled(candidate, role):
        return None
    return (
        f"Seniority context: the CV reads as {candidate.value}; the role is pitched "
        f"at {role.value}. This is context, not a scored row."
    )


__all__ = [
    "is_under_levelled",
    "_levels_below",
    "seniority_note",
]
