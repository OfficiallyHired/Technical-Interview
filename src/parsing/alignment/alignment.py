from __future__ import annotations

import re

import numpy as np


from core import (
    CVAnalysis,
    EmbeddingBackend,
    MatchEvidenceKind,
    MatchProvenance,
    ResolutionMethod,
    Settings,
    JDRequirement,
    JDRequirements,
    MatchStatus,
    Project,
    RequirementMatch,
    SkillCategory,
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
from parsing.alignment.scoring import coverage, overall_score

from logs.logger import get_logger

logger = get_logger("alignment")

def _legacy_provenance(similarity: float) -> MatchProvenance:
    """Provenance for the pre-graph engine.

    It decides by cosine over free text, so there is no node, no path and nothing to
    audit -- which is precisely the deficiency the graph engine exists to fix. Labelling
    every row TEXT_FALLBACK is the honest description, and it makes the two engines
    trivially distinguishable in a diff of their outputs.
    """
    return MatchProvenance(
        kind=MatchEvidenceKind.TEXT_FALLBACK,
        resolution_method=ResolutionMethod.UNRESOLVED,
        resolution_score=similarity,
        note="legacy embedding engine: status from a cosine threshold, no graph path",
    )


_RANK: dict[MatchStatus, int] = {
    MatchStatus.GAP: 0,
    MatchStatus.PARTIAL: 1,
    MatchStatus.MATCHED: 2,
}

# Categories whose `topic` is the proper name of one concrete technology, so its
# absence from the CV is decidable by reading rather than by cosine. `concept` and
# `domain` topics ("relational database", "backend development") are paraphrasable
# and must not be guarded this way.
_NAMED_CATEGORIES: frozenset[SkillCategory] = frozenset(
    {SkillCategory.FRAMEWORK, SkillCategory.TOOL, SkillCategory.LANGUAGE}
)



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
            RequirementMatch(
                requirement=r,
                confidence=0.0,
                provenance=_legacy_provenance(0.0),
                status=MatchStatus.GAP,
            )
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

    corpus = _cv_corpus(cv_analysis)
    best_skill_indices = skill_scores.argmax(axis=1)
    matches: list[RequirementMatch] = []
    for row, (requirement, best_index) in enumerate(
        zip(requirements, best_skill_indices, strict=True)
    ):
        similarity = float(skill_scores[row, best_index])
        best_skill = skills[best_index]

        if _names_absent_technology(requirement, corpus):
            logger.info(
                "requirement %r names %r, absent from the CV; gap "
                "(best skill was %r at %.3f)",
                requirement.text,
                requirement.topic,
                best_skill.name,
                similarity,
            )
            matches.append(
                RequirementMatch(
                    requirement=requirement,
                    matched_evidence=None,
                    confidence=similarity,
                    provenance=_legacy_provenance(similarity),
                    status=MatchStatus.GAP,
                )
            )
            continue

        status = classify_against_skill(similarity, best_skill, settings)

        if corroborating:
            corroborating_similarity = float(corroborating_scores[row].max())
            corroborating_status = classify(corroborating_similarity, settings)
            if _RANK[corroborating_status] > _RANK[status]:
                matches.append(
                    RequirementMatch(
                        requirement=requirement,
                        matched_evidence=None,
                        confidence=corroborating_similarity,
                        provenance=_legacy_provenance(corroborating_similarity),
                        status=corroborating_status,
                    )
                )
                continue

        matches.append(
            RequirementMatch(
                requirement=requirement,
                matched_evidence=best_skill if status is not MatchStatus.GAP else None,
                confidence=similarity,
                provenance=_legacy_provenance(similarity),
                status=status,
            )
        )
    return matches


def _skill_embedding_text(skill: SkillEvidence) -> str:
    context = skill.evidence_snippet or skill.category.value
    return f"{skill.name}: {context}"


def _cv_corpus(cv_analysis: CVAnalysis) -> str:
    parts: list[str] = [cv_analysis.professional_summary]
    for skill in cv_analysis.skills:
        parts += [skill.name, skill.evidence_snippet]
    for project in cv_analysis.projects:
        parts += [project.name, project.description, *project.technologies]
        parts += [part for part in (project.role, project.outcomes) if part]
    parts += cv_analysis.education_highlights
    parts += cv_analysis.probing_points
    return " ".join(parts)


def _names_absent_technology(requirement: JDRequirement, corpus: str) -> bool:
    """True when the requirement names one concrete technology the CV never mentions.

    Cosine cannot separate "adjacent technology" from "unrelated technology that
    happens to share a category" -- measured against the labelled set, Docker<-MySQL
    (a gap) outscores Kubernetes<-Docker (a genuine partial), so the two classes
    overlap and no threshold splits them. Presence of the name is decidable, so
    decide it here instead of asking the embedder.
    """
    if requirement.category not in _NAMED_CATEGORIES:
        return False
    topic = requirement.topic.strip()
    if not topic:
        return False
    return re.search(rf"\b{re.escape(topic)}\b", corpus, re.IGNORECASE) is None


def _score_duration(
    requirement: JDRequirement, cv_years: float | None, settings: Settings
) -> RequirementMatch:
    needed = required_years(requirement.text)
    if needed is None or needed <= 0:  # not a duration row, or "0 years"
        return RequirementMatch(
            requirement=requirement,
            confidence=1.0,
            provenance=_legacy_provenance(1.0),
            status=MatchStatus.MATCHED,
        )

    if cv_years is None:
        logger.info(
            "duration requirement %r: CV states no years of experience",
            requirement.text,
        )
        return RequirementMatch(
            requirement=requirement,
            confidence=0.0,
            provenance=_legacy_provenance(0.0),
            status=MatchStatus.GAP,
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
    ratio_confidence = min(ratio, 1.0)
    return RequirementMatch(
        requirement=requirement,
        confidence=ratio_confidence,
        provenance=_legacy_provenance(ratio_confidence),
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


# overall_score / coverage / _effective_weight now live in parsing.alignment.scoring and
# are re-exported above, so the graph engine can share them without importing this
# module (which is deleted once the migration completes).
