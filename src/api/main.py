from __future__ import annotations

from fastapi import FastAPI
from core.config import Settings

from api.routes.interview import router as interview_router
from api.routes.pipeline import router as pipeline_router

settings = Settings()
app = FastAPI(title="AI Technical Interview", root_path=settings.root_path)
app.include_router(pipeline_router)
app.include_router(interview_router)
