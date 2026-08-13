from __future__ import annotations

from fastapi import FastAPI

from api.routes.interview import router as interview_router
from api.routes.pipeline import router as pipeline_router

app = FastAPI(title="AI Technical Interview")
app.include_router(pipeline_router)
app.include_router(interview_router)
