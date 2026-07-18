import re

from core import (
    CVAnalysis,
    JDRequirement,
    JDRequirements,
    MatchStatus,
    RequirementMatch,
    Settings,
    SkillCategory,
    SkillEvidence,
)

_INTERVIEWABLE_CLAIMED_CATEGORIES = frozenset(
    {SkillCategory.FRAMEWORK, SkillCategory.CONCEPT, SkillCategory.DOMAIN}
)

def derive_interview_focus_topics(
    cv_analysis: CVAnalysis,
    jd_requirements: JDRequirements,
    matches: list[RequirementMatch],
    settings: Settings,
    is_under_levelled: bool = False,
) -> list[str]:
    
    partial_topics = [
        _requirement_topic(match.requirement)
        for match in matches
        if match.status is MatchStatus.PARTIAL
    ]

    seniority_topics = (
        ["system design and architecture", "technical leadership and mentoring"]
        if is_under_levelled
        else []
    )

    claimed_topics = [
        skill.name
        for skill in cv_analysis.skills
        if skill.claimed_only
        and skill.category in _INTERVIEWABLE_CLAIMED_CATEGORIES 
        and _claim_is_role_relevant(skill, jd_requirements.requirements)
    ]

    domain_topics = jd_requirements.domain_focus

    candidates = partial_topics + seniority_topics + claimed_topics + domain_topics

    topics: list[str] = []
    for candidate in candidates:
        cleaned = candidate.strip()
        if not cleaned or _restates_a_kept_topic(cleaned, topics):
            continue
        topics.append(cleaned)
        if len(topics) == settings.max_focus_topics:
            break
            
    return topics


def _restates_a_kept_topic(candidate: str, kept: list[str]) -> bool:
    return any(
        kept_topic.lower() == candidate.lower()
        or re.search(rf"\b{re.escape(kept_topic)}\b", candidate, re.IGNORECASE)
        for kept_topic in kept
    )


def _requirement_topic(requirement: JDRequirement) -> str:
    return requirement.topic.strip() or requirement.text.strip()


def _claim_is_role_relevant(
    skill: SkillEvidence, requirements: list[JDRequirement]
) -> bool:
    name = skill.name.lower()
    for requirement in requirements:
        haystack = f"{requirement.text} {requirement.topic}"
        if re.search(rf"\b{re.escape(name)}\b", haystack, re.IGNORECASE):
            return True
    must_have_categories = {r.category for r in requirements if r.must_have}
    return skill.category in must_have_categories