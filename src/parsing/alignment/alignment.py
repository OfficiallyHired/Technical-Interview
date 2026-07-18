from __future__ import annotations

import numpy as np


from core import (
    CVAnalysis,
    EmbeddingBackend,
    Settings,
    JDRequirement,
    JDRequirements,
    MatchStatus,
    Project,
    RequirementMatch,
    SkillDepth,
    SkillEvidence,
    ScoreTable,
    EvidenceItem,
    get_settings,
)
from parsing.alignment.requirement_types import (
    RequirementKind,
    required_years,
    requirement_kind,
)

from logs.logger import get_logger

logger = get_logger("alignment")

_CREDIT: dict[MatchStatus, float] = {
    MatchStatus.MATCHED: 1.0,
    MatchStatus.PARTIAL: 0.5,
    MatchStatus.GAP: 0.0,
}

_RANK: dict[MatchStatus, int] = {
    MatchStatus.GAP: 0,
    MatchStatus.PARTIAL: 1,
    MatchStatus.MATCHED: 2,
}



def compute_score_table(
    cv_analysis: CVAnalysis,
    jd_requirements: JDRequirements,
    embeddings: EmbeddingBackend,
    settings: Settings | None = None,
) -> ScoreTable:
    settings = settings or get_settings()
    requirements = jd_requirements.requirements
    skills = cv_analysis.skills

    if not requirements:
        logger.warning("JD produced no requirements; alignment has nothing to score")
        return ScoreTable([], 0.0, 1.0, 1.0)

    kinds = [requirement_kind(r.text) for r in requirements]
    skill_requirements = [
        r
        for r, kind in zip(requirements, kinds, strict=True)
        if kind is RequirementKind.SKILL
    ]

    if skill_requirements and skills:
        scored = iter(
            _match_requirements(skill_requirements, cv_analysis, embeddings, settings)
        )
    else:
        if not skills:
            logger.warning("CV produced no skills; every skill requirement is a gap")
        scored = iter(
            RequirementMatch(requirement=r, similarity=0.0, status=MatchStatus.GAP)
            for r in skill_requirements
        )

    matches = [
        _score_duration(r, cv_analysis.years_of_experience, settings)
        if kind is RequirementKind.DURATION
        else next(scored)
        for r, kind in zip(requirements, kinds, strict=True)
    ]

    table = ScoreTable(
        matches=matches,
        overall_score=overall_score(matches, settings),
        must_have_coverage=coverage(matches, must_have=True),
        nice_to_have_coverage=coverage(matches, must_have=False),
    )
    logger.info(
        "alignment: requirements=%d skills=%d score=%.1f must_have_coverage=%.2f",
        len(requirements),
        len(skills),
        table.overall_score,
        table.must_have_coverage,
    )
    return table


def _match_requirements(
    requirements: list[JDRequirement],
    cv_analysis: CVAnalysis,
    embeddings: EmbeddingBackend,
    settings: Settings,
) -> list[RequirementMatch]:
    skills = cv_analysis.skills
    requirement_texts = [r.text for r in requirements]
    skill_texts = [_skill_embedding_text(s) for s in skills]
    corroborating = _corroborating_evidence(cv_analysis)
    corroborating_texts = [item.text for item in corroborating]

    vectors = embeddings.embed_texts(
        requirement_texts + skill_texts + corroborating_texts
    )
    requirement_vectors = vectors[: len(requirements)]
    skill_vectors = vectors[len(requirements) : len(requirements) + len(skills)]
    corroborating_vectors = vectors[len(requirements) + len(skills) :]

    same_category = np.array(
        [[r.category is s.category for s in skills] for r in requirements],
        dtype=np.float64,
    )
    skill_scores = similarity_matrix(
        requirement_vectors,
        skill_vectors,
        same_category,
        settings.same_category_bonus,
        settings.similarity_floor,
    )

    corroborating_scores = similarity_matrix(
        requirement_vectors,
        corroborating_vectors,
        np.zeros((len(requirements), len(corroborating))),
        0.0,
        settings.similarity_floor,
    )

    best_skill_indices = skill_scores.argmax(axis=1)
    matches: list[RequirementMatch] = []
    for row, (requirement, best_index) in enumerate(
        zip(requirements, best_skill_indices, strict=True)
    ):
        similarity = float(skill_scores[row, best_index])
        best_skill = skills[best_index]
        status = classify_against_skill(similarity, best_skill, settings)

        if corroborating:
            corroborating_similarity = float(corroborating_scores[row].max())
            corroborating_status = classify(corroborating_similarity, settings)
            if _RANK[corroborating_status] > _RANK[status]:
                matches.append(
                    RequirementMatch(
                        requirement=requirement,
                        matched_evidence=None,
                        similarity=corroborating_similarity,
                        status=corroborating_status,
                    )
                )
                continue

        matches.append(
            RequirementMatch(
                requirement=requirement,
                matched_evidence=best_skill if status is not MatchStatus.GAP else None,
                similarity=similarity,
                status=status,
            )
        )
    return matches


def _skill_embedding_text(skill: SkillEvidence) -> str:
    context = skill.evidence_snippet or skill.category.value
    return f"{skill.name}: {context}"


def _score_duration(
    requirement: JDRequirement, cv_years: float | None, settings: Settings
) -> RequirementMatch:
    needed = required_years(requirement.text)
    if needed is None or needed <= 0:  # not a duration row, or "0 years"
        return RequirementMatch(
            requirement=requirement, similarity=1.0, status=MatchStatus.MATCHED
        )

    if cv_years is None:
        logger.info(
            "duration requirement %r: CV states no years of experience",
            requirement.text,
        )
        return RequirementMatch(
            requirement=requirement, similarity=0.0, status=MatchStatus.GAP
        )

    ratio = cv_years / needed
    if cv_years >= needed:
        status = MatchStatus.MATCHED
    elif ratio >= settings.duration_partial_ratio:
        status = MatchStatus.PARTIAL
    else:
        status = MatchStatus.GAP

    logger.info(
        "duration requirement: needs %.1fy, CV has %.1fy -> %s",
        needed,
        cv_years,
        status.value,
    )
    return RequirementMatch(
        requirement=requirement,
        similarity=min(ratio, 1.0),
        status=status,
    )


def _corroborating_evidence(cv_analysis: CVAnalysis) -> list[EvidenceItem]:
    return [
        *(
            EvidenceItem(_project_evidence_text(p), None)
           for p in cv_analysis.projects
        ),
        *(
            EvidenceItem(f"Education: {highlight}", None)
            for highlight in cv_analysis.education_highlights
        ),
    ]


def _project_evidence_text(project: Project) -> str:
    context = " ".join(
        part for part in (project.description, project.role, project.outcomes) if part
    )
    return f"{project.name}: {context}" if context else project.name


def classify(similarity: float, settings: Settings) -> MatchStatus:
    if similarity >= settings.matched_threshold:
        return MatchStatus.MATCHED
    if similarity >= settings.partial_threshold:
        return MatchStatus.PARTIAL
    return MatchStatus.GAP


def is_demonstrated(skill: SkillEvidence) -> bool:
    return not skill.claimed_only and skill.depth is not SkillDepth.MENTIONED


def classify_against_skill(
    similarity: float, skill: SkillEvidence, settings: Settings
) -> MatchStatus:
    status = classify(similarity, settings)
    if status is MatchStatus.MATCHED and not is_demonstrated(skill):
        return MatchStatus.PARTIAL
    return status


def similarity_matrix(
    requirement_vectors: np.ndarray,
    skill_vectors: np.ndarray,
    same_category: np.ndarray,
    bonus: float,
    floor: float,
) -> np.ndarray:
    cosine = requirement_vectors @ skill_vectors.T
    rescaled = (cosine - floor) / (1.0 - floor)
    return np.clip(rescaled + same_category * bonus, 0.0, 1.0)


def overall_score(matches: list[RequirementMatch], settings: Settings) -> float:
    total_weight = 0.0
    earned = 0.0
    for match in matches:
        weight = _effective_weight(match.requirement, settings)
        total_weight += weight
        earned += weight * _CREDIT[match.status]

    if total_weight == 0.0:
        return 0.0
    return 100.0 * earned / total_weight


def coverage(matches: list[RequirementMatch], *, must_have: bool) -> float:
    relevant = [m for m in matches if m.requirement.must_have is must_have]
    if not relevant:
        return 1.0
    matched = sum(1 for m in relevant if m.status is MatchStatus.MATCHED)
    return matched / len(relevant)


def _effective_weight(requirement: JDRequirement, settings: Settings) -> float:
    if requirement.must_have:
        return requirement.weight * settings.must_have_multiplier
    return requirement.weight
