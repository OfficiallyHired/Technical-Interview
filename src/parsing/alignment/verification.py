from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from core import (
    Settings,
    get_settings,
    ChatModel,
    LLMGatewayError,
    structured_completion,
    render_match_verification_prompt,
    render_relevance_prompt,
    MATCH_VERIFICATION_SYSTEM_PROMPT,
    RELEVANCE_SYSTEM_PROMPT,
    MatchStatus,
    RequirementMatch,
    Verdict,
    MatchVerification,
)


from logs.logger import get_logger
from parsing.alignment.alignment import ScoreTable
from parsing.alignment.scoring import coverage, overall_score

logger = get_logger("verification")

_VERIFIABLE: frozenset[MatchStatus] = frozenset(
    {MatchStatus.MATCHED, MatchStatus.PARTIAL}
)


class _RelevanceCheck(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    relevant: bool = Field(
        default=True,
        description=(
            "True if the evidence is about the same subject as the requirement, even "
            "partially -- the thing asked for, a neighbouring technology, a smaller "
            "case of it, or a component of it. False ONLY when the evidence is about a "
            "different subject entirely. Sharing a category is not relevance. When the "
            "two readings are arguable, answer true."
        ),
    )
    reason: str = Field(
        default="",
        description=(
            "One sentence naming the subject of the evidence and the subject of the "
            "requirement, and why they are or are not the same subject."
        ),
    )


def _needs_verification(match: RequirementMatch, settings: Settings) -> bool:
    return (
        match.status in _VERIFIABLE
        and match.matched_evidence is not None
        and match.confidence < settings.verification_band_ceiling
    )


def _verify_relevance(
    match: RequirementMatch,
    settings: Settings,
    chat_model: ChatModel | None = None,
) -> tuple[RequirementMatch, str | None]:
    evidence = match.matched_evidence
    if evidence is None:
        return match, None

    try:
        result = structured_completion(
            system=RELEVANCE_SYSTEM_PROMPT,
            user_content=render_relevance_prompt(
                requirement=match.requirement.text,
                skill_name=evidence.name,
                evidence_snippet=evidence.evidence_snippet,
            ),
            response_model=_RelevanceCheck,
            call_name="match_relevance",
            settings=settings,
            chat_model=chat_model,
        )
    except LLMGatewayError:
        logger.warning(
            "relevance call failed for %r; keeping the deterministic status",
            match.requirement.text,
            exc_info=True,
        )
        return match, None

    if result.relevant:
        return match, None

    reason = result.reason or "the evidence is about a different subject entirely"
    logger.info(
        "relevance dropped %r (similarity %.2f, evidence %r): %s",
        match.requirement.text,
        match.confidence,
        evidence.name,
        reason,
    )
    dropped = RequirementMatch(
        requirement=match.requirement,
        matched_evidence=None,
        confidence=match.confidence,
        provenance=match.provenance.model_copy(update={"note": reason}),
        status=MatchStatus.GAP,
    )
    return dropped, reason


def _verify_match(
    match: RequirementMatch,
    settings: Settings | None = None,
    chat_model: ChatModel | None = None,
) -> tuple[RequirementMatch, str | None]:
    settings = settings or get_settings()
    evidence = match.matched_evidence
    if evidence is None:
        return match, None

    if match.status is MatchStatus.PARTIAL:
        return _verify_relevance(match, settings, chat_model)

    try:
        result = structured_completion(
            system=MATCH_VERIFICATION_SYSTEM_PROMPT,
            user_content=render_match_verification_prompt(
                requirement=match.requirement.text,
                skill_name=evidence.name,
                evidence_snippet=evidence.evidence_snippet,
            ),
            response_model=MatchVerification,
            call_name="match_verification",
            settings=settings,
            chat_model=chat_model,
        )
    except LLMGatewayError:
        logger.warning(
            "verification call failed for %r; keeping the deterministic status",
            match.requirement.text,
            exc_info=True,
        )
        return match, None

    if result.verdict is Verdict.MATCHED:
        return match, None

    reason = result.reason or "the evidence does not fully satisfy the requirement"
    logger.info(
        "verification demoted %r (similarity %.2f, evidence %r): %s",
        match.requirement.text,
        match.confidence,
        evidence.name,
        reason,
    )
    demoted = RequirementMatch(
        requirement=match.requirement,
        matched_evidence=evidence,
        confidence=match.confidence,
        provenance=match.provenance.model_copy(update={"note": reason}),
        status=MatchStatus.PARTIAL,
    )
    return demoted, reason


def verify_table(
    table: ScoreTable,
    settings: Settings | None = None,
    chat_model: ChatModel | None = None,
) -> ScoreTable:
    settings = settings or get_settings()
    if not settings.enable_match_verification:
        logger.debug("match verification disabled; score table stands as computed")
        return table

    candidates = [_needs_verification(m, settings) for m in table.matches]
    if not any(candidates):
        return table

    logger.info(
        "verifying %d of %d matched/partial rows (band ceiling %.2f)",
        sum(candidates),
        sum(1 for m in table.matches if m.status in _VERIFIABLE),
        settings.verification_band_ceiling,
    )

    verified: list[RequirementMatch] = []
    reasons: dict[str, str] = {}
    for match, candidate in zip(table.matches, candidates, strict=True):
        if not candidate:
            verified.append(match)
            continue
        row, reason = _verify_match(match, settings, chat_model)
        verified.append(row)
        if reason is not None:
            reasons[row.requirement.text] = reason

    if reasons:
        logger.info("verification demoted %d row(s); rescoring", len(reasons))

    return ScoreTable(
        matches=verified,
        overall_score=overall_score(verified, settings),
        must_have_coverage=coverage(verified, must_have=True),
        nice_to_have_coverage=coverage(verified, must_have=False),
        verification_reasons=reasons,
    )


__all__ = [
    "Verdict",
    "_needs_verification",
    "_verify_match",
    "verify_table",
]
