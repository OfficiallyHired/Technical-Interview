from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from core import (
    CandidateProfile,
    LLMGatewayError,
    Settings,
    build_chat_model,
    build_embeddings,
)
from parsing import ExtractionError
from parsing.CV.extractors import UnsupportedFileTypeError
from core.schemas.constants import ALLOWED_UPLOAD_SUFFIXES
from parsing.pipeline import build_candidate_profile

router = APIRouter(prefix="/api/v1/profile", tags=["profile"])


def _settings_from_overrides(overrides: dict[str, str | None]) -> Settings:
    provided = {key: value for key, value in overrides.items() if value is not None}
    return Settings(**provided)  # type: ignore[arg-type]


@router.post("/build", response_model=CandidateProfile)
async def build_profile(
    cv_file: Annotated[UploadFile, File()],
    jd_text: Annotated[str, Form()],
    llm_provider: Annotated[str | None, Form()] = "google_genai",
    llm_model: Annotated[
        str | None, Form()
    ] = "gemini-3.1-flash-lite",  # "gemma4-v2-Q4_K_M.gguf",
    llm_base_url: Annotated[str | None, Form()] = "",  # "http://127.0.0.1:8080/v1",
    embedding_provider: Annotated[str | None, Form()] = "google_genai",
    embedding_model: Annotated[
        str | None, Form()
    ] = "gemini-embedding-001",  # "Qwen3-Embedding-0.6B-Q8_0.gguf",
    embedding_base_url: Annotated[
        str | None, Form()
    ] = "",  # "http://127.0.0.1:8081/v1",
) -> CandidateProfile:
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
    try:
        chat_model = build_chat_model(settings)
        embeddings = build_embeddings(settings)
        return await run_in_threadpool(
            build_candidate_profile,
            cv_path,
            jd_text,
            settings,
            chat_model,
            embeddings,
        )
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except ExtractionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMGatewayError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        cv_path.unlink(missing_ok=True)
