from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from core import (
    CVAnalysis,
    CandidateProfile,
    ChatModel,
    EmbeddingBackend,
    ExtractedDocument,
    GoogleEmbeddings,
    JDRequirements,
    LLMGatewayError,
    Settings,
    AlignmentAnalysis,
    ScoreTable,
    build_chat_model,
    get_settings,
)

from parsing import (
    ExtractionError,
    analyze_cv,
    analyze_jd,
    build_alignment,
    compute_score_table,
    explain,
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
    embeddings = embeddings if embeddings is not None else GoogleEmbeddings(settings)

    document: ExtractedDocument = extract_with_fallback(cv_path, settings, chat_model)

    cv_analysis: CVAnalysis = analyze_cv(document.extracted_text, settings, chat_model)
    jd_requirements: JDRequirements = analyze_jd(jd_text, settings, chat_model)

    table: ScoreTable = compute_score_table(cv_analysis, jd_requirements, embeddings, settings)
    table = verify_table(table, settings, chat_model)
    note: str | None = seniority_note(cv_analysis.seniority_signal, jd_requirements.seniority_level)
    alignment: AlignmentAnalysis = build_alignment(table, explain(table, settings, chat_model, note))

    profile = CandidateProfile(
        cv_analysis=cv_analysis,
        jd_requirements=jd_requirements,
        alignment=alignment,
        interview_focus_topics=derive_interview_focus_topics(
            cv_analysis, jd_requirements, table.matches, settings
        ),
    )
    logger.info(
        "profile built: role=%r score=%.1f focus_topics=%d",
        jd_requirements.role_title,
        alignment.overall_score,
        len(profile.interview_focus_topics),
    )
    return profile

#################################################################################################################################

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m parsing.pipeline",
        description="Build a CandidateProfile from a CV file and a job description.",
    )
    parser.add_argument("cv_path", type=Path, help="Path to a .pdf or .docx CV")
    parser.add_argument("jd_path", type=Path, help="Path to a .txt job description")
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Log each pipeline step to stderr",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    try:
        jd_text = args.jd_path.read_text(encoding="utf-8")
        profile = build_candidate_profile(args.cv_path, jd_text)
    except (FileNotFoundError, ExtractionError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except LLMGatewayError as exc:
        print(
            f"error: the model could not be reached or answered: {exc}", file=sys.stderr
        )
        return 1

    print(profile.model_dump_json(indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
