from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from core import RetrievalRequest, RetrievalResponse, RetrievalStatus
from retrieval.search.config import SearchSettings
from retrieval.search.service import RetrievalService

router = APIRouter(prefix="/api/v1/interviews", tags=["interviews"])


def _service(request: Request) -> RetrievalService:
    service = getattr(request.app.state, "retrieval_service", None)
    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Interview-question retrieval is unavailable; check the status endpoint.",
        )
    return service


@router.post("/retrieve", response_model=RetrievalResponse)
async def retrieve_questions(
    payload: RetrievalRequest, request: Request
) -> RetrievalResponse:
    service = _service(request)
    try:
        return await run_in_threadpool(
            service.retrieve,
            payload.profile,
            limit=payload.limit,
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="Retrieval execution failed") from exc


@router.get("/status", response_model=RetrievalStatus)
async def retrieval_status(request: Request) -> RetrievalStatus:
    service = getattr(request.app.state, "retrieval_service", None)
    if service is not None:
        return service.status()
    settings = SearchSettings()
    return RetrievalStatus(
        ready=False,
        embedding_model=settings.embedding_model,
        reranker_model=settings.reranker_model,
        detail=str(
            getattr(
                request.app.state,
                "retrieval_error",
                "retrieval service has not been initialized",
            )
        ),
    )


__all__ = ["router"]
