"""API 1 -- Parsing & Retrieval, run in the background, result delivered by webhook.

POST a CV file + JD text + webhook URL. The endpoint returns {"status": "processing"}
immediately and, in a FastAPI BackgroundTask, parses the CV into a CandidateProfile,
retrieves questions for it, and POSTs the combined payload to the webhook URL.
"""

from __future__ import annotations

import json
import tempfile
import urllib.request
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile

from core import (
    Settings,
    build_chat_model,
    build_embeddings,
)
from core.config import RetrievalSettings
from core.schemas.constants import ALLOWED_UPLOAD_SUFFIXES
from logs.logger import get_logger
from parsing.pipeline import build_candidate_profile
from retrieval.pipeline import select_interview_questions
from retrieval.runtime import RetrievalRuntime

logger = get_logger("api.pipeline")

router = APIRouter(prefix="/api/v1/ai_pipeline", tags=["pipeline"])


def _settings_from_overrides(overrides: dict[str, str | None]) -> Settings:
    provided = {key: value for key, value in overrides.items() if value is not None}
    return Settings(**provided)  # type: ignore[arg-type]


def _post_webhook(url: str, payload: dict[str, Any]) -> None:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        logger.info("webhook POST %s -> %s", url, response.status)


def _run_pipeline(
    cv_path: Path,
    jd_text: str,
    settings: Settings,
    webhook_url: str,
) -> None:
    """Parse -> retrieve -> webhook. Blocking; runs in a background threadpool."""
    try:
        chat_model = build_chat_model(settings)
        embeddings = build_embeddings(settings)
        profile = build_candidate_profile(
            cv_path, jd_text, settings, chat_model, embeddings
        )

        # ponytail: opens Weaviate + loads the encoder per request; hoist to a shared
        # runtime if this endpoint ever runs hot.
        n_topics = len(profile.interview_focus_topics)
        with RetrievalRuntime(RetrievalSettings()) as runtime:
            limit = min(max(n_topics * 2, 1), runtime.settings.max_limit)
            result = runtime.retrieve(profile, limit=limit)

        # Cap the timed demo interview: randomly sample the retrieved pool (default 3)
        # so only the questions the session will actually use are sent downstream.
        session_questions = select_interview_questions(result.questions , settings.interview_question_count)

        _post_webhook(
            webhook_url,
            {
                "status": "completed",
                "user_profile": profile.model_dump(mode="json"),
                "retrieved_questions": {
                    "questions": [
                        q.model_dump(mode="json") for q in session_questions
                    ],
                    "covered_focus_topics": result.covered_focus_topics,
                    "uncovered_focus_topics": result.uncovered_focus_topics,
                },
            },
        )
    except Exception as exc:  # noqa: BLE001 -- must always tell the webhook we failed
        logger.error("pipeline failed: %s: %s", type(exc).__name__, exc)
        try:
            _post_webhook(
                webhook_url,
                {"status": "failed", "error": f"{type(exc).__name__}: {exc}"},
            )
        except Exception as report_exc:  # noqa: BLE001
            logger.error("could not deliver failure webhook: %s", report_exc)
    finally:
        cv_path.unlink(missing_ok=True)


@router.post("/process")
async def process_pipeline(
    background_tasks: BackgroundTasks,
    cv_file: Annotated[UploadFile, File()],
    jd_text: Annotated[str, Form()],
    webhook_url: Annotated[str, Form()],
    llm_provider: Annotated[str | None, Form()] = "inception",
    llm_model: Annotated[str | None, Form()] = "mercury-2",
    llm_base_url: Annotated[str | None, Form()] = "",
    embedding_provider: Annotated[str | None, Form()] = "google_genai",
    embedding_model: Annotated[str | None, Form()] = "gemini-embedding-001",
    embedding_base_url: Annotated[str | None, Form()] = "",
) -> dict[str, str]:
    suffix = Path(cv_file.filename or "").suffix.lower()
    if suffix not in ALLOWED_UPLOAD_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type {suffix or 'unknown'!r}; expected .pdf or .docx.",
        )
    settings = _settings_from_overrides(
        {
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "llm_base_url": llm_base_url,
            "embedding_provider": embedding_provider,
            "embedding_model": embedding_model,
            "embedding_base_url": embedding_base_url,
        }
    )
    contents = await cv_file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        handle.write(contents)
        cv_path = Path(handle.name)

    background_tasks.add_task(_run_pipeline, cv_path, jd_text, settings, webhook_url)
    return {"status": "processing"}
