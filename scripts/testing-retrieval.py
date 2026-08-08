from pathlib import Path

from core import CandidateProfile
from retrieval import RetrievalRuntime


profile = CandidateProfile.model_validate_json(
    Path("data/AI_QA_DS/yasen.json").read_text(encoding="utf-8")
)
with RetrievalRuntime() as runtime:
    print(runtime.retrieve(profile, limit=10).model_dump_json(indent=2))
