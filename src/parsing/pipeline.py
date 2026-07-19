from __future__ import annotations
from pathlib import Path

from core import (
    CVAnalysis,
    CandidateProfile,
    ChatModel,
    EmbeddingBackend,
    ExtractedDocument,
    JDRequirements,
    Settings,
    AlignmentAnalysis,
    ScoreTable,
    build_chat_model,
    build_embeddings,
    get_settings,
)

from knowledge import SkillGraph, load_ontology

from parsing import (
    analyze_cv,
    analyze_jd,
    build_alignment,
    compute_graph_alignment,
    compute_score_table,
    explain,
    is_under_levelled,
    seniority_note,
    verify_table,
    extract_with_fallback,
    derive_interview_focus_topics,
)

from logs.logger import get_logger
logger = get_logger("pipeline")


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

    document: ExtractedDocument = extract_with_fallback(cv_path, settings, chat_model)

    cv_analysis: CVAnalysis = analyze_cv(document.extracted_text, settings, chat_model)
    jd_requirements: JDRequirements = analyze_jd(jd_text, settings, chat_model)

    # Both engines are live during the migration so their tables can be diffed on real
    # inputs before the default flips. The graph engine needs no verification pass --
    # that pass exists to catch the cosine scorer's semantic overreach, and the graph
    # cannot overreach: a status it cannot justify by a path is a GAP.
    table: ScoreTable
    graph: SkillGraph | None = None
    ontology_coverage = 0.0

    if settings.alignment_engine == "graph":
        graph = load_ontology(tuple(settings.ontology_packs))
        result = compute_graph_alignment(
            cv_analysis, jd_requirements, embeddings, settings, graph
        )
        table = result.table
        ontology_coverage = result.ontology_coverage
    else:
        table = compute_score_table(
            cv_analysis, jd_requirements, embeddings, settings
        )
        # The verification pass exists to catch the cosine scorer's semantic overreach.
        # The graph engine has no use for it: a status it cannot justify with a path is
        # a GAP, so there is nothing for an LLM to walk back.
        table = verify_table(table, settings, chat_model)

    note: str | None = seniority_note(
        cv_analysis.seniority_signal, jd_requirements.seniority_level
    )
    alignment: AlignmentAnalysis = build_alignment(
        table,
        explain(table, settings, chat_model, note),
        seniority_note=note,
        ontology_coverage=ontology_coverage,
    )

    profile = CandidateProfile(
        cv_analysis=cv_analysis,
        jd_requirements=jd_requirements,
        alignment=alignment,
        interview_focus_topics=derive_interview_focus_topics(
            cv_analysis,
            jd_requirements,
            table.matches,
            settings,
            graph=graph,
            # Previously never passed, which left the seniority topics permanently
            # unreachable even when the candidate was plainly under-levelled.
            is_under_levelled=is_under_levelled(
                cv_analysis.seniority_signal, jd_requirements.seniority_level
            ),
        ),
    )
    logger.info(
        "profile built: role=%r score=%.1f focus_topics=%d ontology_coverage=%.2f",
        jd_requirements.role_title,
        alignment.overall_score,
        len(profile.interview_focus_topics),
        ontology_coverage,
    )
    return profile