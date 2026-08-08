from pathlib import Path

from core import CandidateProfile
from retrieval.search import RetrievalService

profile_path = Path("data/AI_QA_DS/yasen.json")
output_path = Path("data/AI_QA_DS/retrieval_results.json")

profile = CandidateProfile.model_validate_json(
    profile_path.read_text(encoding="utf-8")
)

service = RetrievalService()

try:
    response = service.retrieve(profile, limit=10)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        response.model_dump_json(indent=2),
        encoding="utf-8",
    )

    print(f"Results saved to: {output_path.resolve()}")
finally:
    service.close()