# Phase 1 Schemas — Data Contract

The Phase 1 (Input & Parsing) data blueprint lives in
[`src/core/schemas.py`](src/core/schemas.py). These Pydantic v2 models are the
contract teammates on Phases 2–3 build against, and several double as
`response_schema` targets for structured LLM calls — so **every field description is
written as an instruction to the model**, not just documentation.

Import as `from core.schemas import ...` (`src/` is the pytest/source root; no
`src.` prefix).

## Pipeline flow

```
file ──▶ ExtractedDocument
CV text ─────────────▶ CVAnalysis        (LLM call 1)
JD text ─────────────▶ JDRequirements    (LLM call 2)
CVAnalysis + JDRequirements ─▶ AlignmentAnalysis   (deterministic score + LLM call 3)
all of the above ────▶ CandidateProfile  (Phase 2 input)
```

## Models

- **`ExtractedDocument`** — Raw text pulled from the uploaded CV before any LLM sees
  it. Records the source filename, `file_type`, and `extraction_method` (`pymupdf` /
  `docx` / `multimodal_fallback`), plus `page_count`, an `is_suspiciously_short` flag
  (scanned-PDF heuristic → triggers the multimodal fallback), and a computed
  `char_count`.

- **`SkillEvidence`** — One skill the candidate claims or demonstrates, with its
  grounding: canonical `name`, `category` (framework/concept/tool/language/domain),
  an `evidence_snippet` quote from the CV, a `depth` judgment
  (`mentioned`/`hands_on`/`expert_signal`), and `claimed_only` (listed but never
  demonstrated → a prime interview probe). Evidence-carrying by design so later
  stages can tell real competence from a keyword dump.

- **`Project`** — A project from the CV: `name`, `description`, `technologies`,
  `role`, and `outcomes`. Supplies the demonstrated context that backs `SkillEvidence`.

- **`CVAnalysis`** *(LLM call 1 output)* — Structured understanding of the CV:
  `professional_summary`, the `skills` and `projects` lists, `years_of_experience`,
  `seniority_signal`, `education_highlights`, and `probing_points` (gaps/ambiguities
  the interviewer should chase).

- **`JDRequirement`** — One normalized requirement from the job description: `text`,
  `category`, `must_have`, and a `weight` (0–1) used by the scorer.

- **`JDRequirements`** *(LLM call 2 output)* — Structured job description:
  `role_title`, `seniority_level`, the `requirements` list, `domain_focus`, and a
  `summary`. Independent of any CV, so it is cacheable per JD.

- **`RequirementMatch`** — One JD requirement paired with its best-matching CV
  `SkillEvidence`, the `similarity` (cosine, 0–1), and a `status`
  (`matched`/`partial`/`gap`). The similarity and status are computed
  deterministically from embeddings and thresholds — never invented by an LLM.

- **`AlignmentAnalysis`** — The CV↔JD result: the `matches` table, a reproducible
  `overall_score` (0–100, must-haves weighted above nice-to-haves), coverage stats
  (`must_have_coverage`, `nice_to_have_coverage`), and the LLM-written qualitative
  narrative (`strengths` / `gaps` / `recommendations` / `narrative`). Numbers come
  from the deterministic scorer; LLM call 3 only *explains* them.

- **`CandidateProfile`** *(Phase 1 output, Phase 2 input)* — Bundles `cv_summary`,
  `cv_analysis`, `jd_requirements`, and `alignment`, plus the derived
  `interview_focus_topics` (what Phase 2 retrieves questions for — claimed-but-
  undemonstrated skills and partial matches first). Carries a `schema_version` so
  downstream phases can detect breaking changes.

## Design notes

- **Flat by intent.** A future local LLM (Ollama) is weaker at deep nested JSON, so
  nesting is kept shallow and every closed set is an `Enum` to constrain the model's
  output space.
- **Forgiving but validated.** Models use `extra="ignore"` (a hallucinated stray key
  won't fail the whole structured call) while still enforcing types, enums, and
  bounds (score 0–100, similarity/coverage/weight 0–1, non-empty names).
- **Pure data.** No LangChain, no I/O, no side effects — LangChain stays confined to
  the gateway, and these models stay cheap to import from tests and every phase.

## Tests & fixtures

- Unit tests: [`tests/test_schemas.py`](tests/test_schemas.py) — valid construction,
  `model_dump_json` ↔ `model_validate_json` round-trips, and validator rejections.
  Run with `uv run pytest`.
- Mock inputs for Phases 2/3:
  [`tests/fixtures/candidate_profiles.py`](tests/fixtures/candidate_profiles.py) —
  factory functions returning fresh instances, e.g.:

  ```python
  from tests.fixtures.candidate_profiles import ml_engineer_profile

  profile = ml_engineer_profile()  # mid-level ML engineer vs a senior NLP role
  ```
