from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool

from api.routes.interview import router as interview_router
from api.routes.profile import router as profile_router
from logs.logger import get_logger
from retrieval.search.service import RetrievalService

logger = get_logger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    service: RetrievalService | None = None
    try:
        service = await run_in_threadpool(RetrievalService)
        app.state.retrieval_service = service
        app.state.retrieval_error = ""
    except Exception as exc:
        logger.warning("retrieval startup unavailable: %s", exc)
        app.state.retrieval_service = None
        app.state.retrieval_error = "retrieval index or local models are unavailable"
    try:
        yield
    finally:
        if service is not None:
            await run_in_threadpool(service.close)


app = FastAPI(title="AI Mock Interview", lifespan=lifespan)
app.include_router(profile_router)
app.include_router(interview_router)
