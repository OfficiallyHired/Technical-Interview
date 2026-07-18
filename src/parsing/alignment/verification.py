from __future__ import annotations

from core import (
    Settings,
    get_settings,
    ChatModel,
    LLMGatewayError,
    structured_completion,
    render_match_verification_prompt,
    MATCH_VERIFICATION_SYSTEM_PROMPT,
    MatchStatus,
    RequirementMatch,
    Verdict,
    MatchVerification,
)


from logs.logger import get_logger
from parsing.alignment.alignment import ScoreTable, coverage, overall_score

logger = get_logger("verification")


def _needs_verification(match: RequirementMatch, settings: Settings) -> bool:
    return (
        match.status is MatchStatus.MATCHED
        and match.matched_evidence is not None
        and match.similarity < settings.verification_band_ceiling
    )


def _verify_match(
    match: RequirementMatch,
    settings: Settings | None = None,
    chat_model: ChatModel | None = None,
) -> tuple[RequirementMatch, str | None]:
    settings = settings or get_settings()
    evidence = match.matched_evidence
    if evidence is None:
        return match, None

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
        match.similarity,
        evidence.name,
        reason,
    )
    demoted = RequirementMatch(
        requirement=match.requirement,
        matched_evidence=evidence,
        similarity=match.similarity,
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
        "verifying %d of %d matched rows (band ceiling %.2f)",
        sum(candidates),
        sum(1 for m in table.matches if m.status is MatchStatus.MATCHED),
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
