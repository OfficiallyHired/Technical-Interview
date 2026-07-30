from __future__ import annotations

import asyncio
from pathlib import Path

from core import (
    AlignmentAnalysis,
    CandidateProfile,
    ChatModel,
    CVAnalysis,
    EmbeddingBackend,
    ExtractedDocument,
    JDRequirements,
    Settings,
    build_chat_model,
    build_embeddings,
    get_settings,
)
from knowledge import Resolver, SkillGraph, load_ontology
from logs.logger import get_logger
from parsing import (
    analyze_cv,
    analyze_jd,
    build_alignment,
    compute_graph_alignment,
    decide_screening,
    derive_interview_focus_topics,
    extract_with_fallback,
    seniority_note,
)

logger = get_logger("pipeline")


async def _gather_independent_inputs(
    cv_path: Path,
    jd_text: str,
    settings: Settings,
    chat_model: ChatModel,
    ontology_packs: tuple[str, ...],
) -> tuple[ExtractedDocument, CVAnalysis, JDRequirements, SkillGraph]:
    async def cv_chain() -> tuple[ExtractedDocument, CVAnalysis]:
        document = await asyncio.to_thread(
            extract_with_fallback, cv_path, settings, chat_model
        )
        cv_analysis = await asyncio.to_thread(
            analyze_cv, document.extracted_text, settings, chat_model
        )
        return document, cv_analysis

    (document, cv_analysis), jd_requirements, graph = await asyncio.gather(
        cv_chain(),
        asyncio.to_thread(analyze_jd, jd_text, settings, chat_model),
        asyncio.to_thread(load_ontology, ontology_packs),
    )
    return document, cv_analysis, jd_requirements, graph


def build_candidate_profile(
    cv_path: Path,
    jd_text: str,
    settings: Settings | None = None,
    chat_model: ChatModel | None = None,
    embeddings: EmbeddingBackend | None = None,
) -> CandidateProfile:
    settings = settings or get_settings()
    chat_model = chat_model if chat_model is not None else build_chat_model(settings)
    embeddings = embeddings if embeddings is not None else build_embeddings(settings)

    document, cv_analysis, jd_requirements, graph = asyncio.run(
        _gather_independent_inputs(
            cv_path, jd_text, settings, chat_model, tuple(settings.ontology_packs)
        )
    )
    resolver = Resolver(graph, embeddings, settings)
    result = compute_graph_alignment(
        cv_analysis,
        jd_requirements,
        embeddings,
        settings,
        graph,
        cv_text=document.extracted_text,
    )
    note: str | None = seniority_note(
        cv_analysis.seniority_signal, jd_requirements.seniority_level
    )
    alignment: AlignmentAnalysis = build_alignment(
        result.table,
        seniority_note=note,
        ontology_coverage=result.ontology_coverage,
        settings=settings,
    )
    screening = decide_screening(alignment, settings)
    profile = CandidateProfile(
        cv_analysis=cv_analysis,
        jd_requirements=jd_requirements,
        alignment=alignment,
        screening=screening,
        interview_focus_topics=derive_interview_focus_topics(
            cv_analysis,
            jd_requirements,
            result.table.matches,
            settings,
            graph=graph,
            resolver=resolver,
        ),
    )
    logger.info(
        "profile built: role=%r score=%s screening=%s focus_topics=%d ontology_coverage=%.2f",
        jd_requirements.role_title,
        "out of scope"
        if alignment.overall_score is None
        else f"{alignment.overall_score:.1f}",
        screening.outcome.value,
        len(profile.interview_focus_topics),
        result.ontology_coverage,
    )
    return profile


__all__ = ["build_candidate_profile"]
