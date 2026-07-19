from __future__ import annotations

from fastapi import FastAPI

from api.routes.profile import router as profile_router

app = FastAPI(title="AI Mock Interview -- Phase 1 Parsing")
app.include_router(profile_router)
