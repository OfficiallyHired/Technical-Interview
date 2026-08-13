# AI Technical Interview — API Contract

**Audience:** Frontend (React) and Backend (Laravel) integration teams
**Schema version:** `2.0` · **API prefix:** `/api/v1` · **Framework:** FastAPI

All payloads are versioned Pydantic models. Field names, casing, and nesting below are authoritative — the JSON is emitted verbatim by `model_dump(mode="json")`.

### Integration flow

```
[React]  --(1) multipart POST-->  /ai_pipeline/process   --> 200 {"status":"processing"}
                                        |
                                        | (background task: parse CV -> retrieve questions)
                                        v
[Laravel] <--(2) webhook POST--   {user_profile, retrieved_questions}
   |
   | (hand payload to the frontend; the interview runs client-side)
   v
[React]  --(3) JSON POST-->  /interview/start      --> welcome + first question   (state kept client-side)
[React]  --(4) JSON POST-->  /interview/finalize   --> comprehensive report
```

> This document covers the two **integration** endpoints: **`/ai_pipeline/process`** and **`/interview/finalize`**. `/interview/start` sits between them and simply echoes back a welcome line + the first question; it holds no server state.

---

## 1. Parsing & Retrieval — `POST /api/v1/ai_pipeline/process`

### Purpose
Accepts a CV file and a job description, then **immediately returns** while a background worker (FastAPI `BackgroundTasks`) parses the CV into a `CandidateProfile`, retrieves the matching interview questions, and **POSTs the combined result to the caller-supplied webhook URL**. The endpoint is stateless and safe to run behind multiple workers.

### Content-Type
`multipart/form-data`

### Request parameters

| Field | Type | Required | Default | Description |
|-------|------|:--------:|---------|-------------|
| `cv_file` | file (binary) | ✅ | — | Candidate CV. Must be **`.pdf`** or **`.docx`** (rejected with `415` otherwise). |
| `jd_text` | string | ✅ | — | Raw job-description text. |
| `webhook_url` | string (URL) | ✅ | — | Absolute URL that receives the result `POST` (see **Webhook Payload**). |
| `llm_provider` | string | ❌ | `inception` | Parsing chat provider: `inception` (mercury-2), `google_genai`, or `openai` (local server). |
| `llm_model` | string | ❌ | `mercury-2` | Chat model id used for CV/JD extraction. |
| `llm_base_url` | string | ❌ | `""` | Base URL of a local OpenAI-compatible chat server (only when `llm_provider=openai`). |
| `embedding_provider` | string | ❌ | `google_genai` | Embedding provider: `google_genai` or `openai`. |
| `embedding_model` | string | ❌ | `gemini-embedding-001` | Embedding model id for skill resolution. |
| `embedding_base_url` | string | ❌ | `""` | Base URL of a local OpenAI-compatible embedding server. |

> The primary chat model defaults to **`mercury-2`** (Inception provider). If the primary call fails for any reason, the gateway automatically falls back to the local llama.cpp model (`qwen2.5-7b-instruct` at `http://127.0.0.1:8080/v1`).

### Example request

```bash
curl -X POST "https://api.your-domain.com/api/v1/ai_pipeline/process" \
  -H "Content-Type: multipart/form-data" \
  -F "cv_file=@/path/to/amina_saleh_cv.pdf" \
  -F "jd_text=Junior Machine Learning Engineer. Requires solid Python and SQL..." \
  -F "webhook_url=https://laravel.your-domain.com/api/interview/ingest"
```

### Immediate response — `200 OK`

```json
{ "status": "processing" }
```

| Status | When | Body |
|--------|------|------|
| `200 OK` | Request accepted, background job queued. | `{"status":"processing"}` |
| `415 Unsupported Media Type` | `cv_file` is not `.pdf`/`.docx`. | `{"detail":"Unsupported file type '.txt'; expected .pdf or .docx."}` |

> ⚠️ A `200` means **accepted**, not **completed**. The actual result is delivered only via the webhook.

### Webhook payload (delivered to `webhook_url`)

The background task sends a single `POST` with `Content-Type: application/json`. There are two shapes:

**On success** — `status: "completed"`:

| Field | Type | Description |
|-------|------|-------------|
| `status` | string | Always `"completed"`. |
| `user_profile` | `CandidateProfile` | Full deterministic CV↔JD analysis (see schema below). |
| `retrieved_questions.questions` | `RetrievedQuestion[]` | Ranked interview questions (`len(interview_focus_topics) × 2`, capped at 30). |
| `retrieved_questions.covered_focus_topics` | string[] | Focus topics that got at least one question. |
| `retrieved_questions.uncovered_focus_topics` | string[] | Focus topics with no retrieved question. |

**On failure** — `status: "failed"` (parsing/retrieval raised, or the model gateway was unavailable):

```json
{ "status": "failed", "error": "LLMGatewayError: call='jd_analysis' failed after 3 attempts" }
```

#### Complete success payload example

```json
{
  "status": "completed",
  "user_profile": {
    "schema_version": "2.0",
    "cv_analysis": {
      "professional_summary": "Amina Saleh is a Machine Learning Engineer with 3 years of experience specializing in deep learning and natural language processing. She has a proven track record of taking models from data collection through to high-scale production deployment. Her expertise spans model training, optimization, and infrastructure management.",
      "skills": [
        {
          "name": "Python",
          "category": "language",
          "evidence_snippet": "Served models behind a FastAPI service handling 2M documents per day.",
          "depth": "hands_on",
          "claimed_only": false
        },
        {
          "name": "PyTorch",
          "category": "framework",
          "evidence_snippet": "Trained transformer models in PyTorch for customer-support intent classification.",
          "depth": "hands_on",
          "claimed_only": false
        }
      ],
      "projects": [
        {
          "name": "Recommender system",
          "description": "Built a collaborative filtering engine from scratch including matrix factorisation and an evaluation harness.",
          "technologies": ["NumPy"],
          "role": null,
          "outcomes": "Wrote up the derivation in a blog post."
        }
      ],
      "years_of_experience": 3.0,
      "seniority_signal": "mid",
      "education_highlights": ["BSc Computer Science, University of Damascus, 2021"],
      "probing_points": [
        "TensorFlow depth versus PyTorch projects",
        "Kubernetes in production"
      ]
    },
    "jd_requirements": {
      "role_title": "Junior Machine Learning Engineer",
      "seniority_level": "junior",
      "requirements": [
        {
          "text": "Solid Python engineering skills",
          "topic": "Python",
          "category": "language",
          "must_have": true,
          "weight": 0.9
        },
        {
          "text": "Comfortable writing SQL against a relational database",
          "topic": "SQL",
          "category": "language",
          "must_have": true,
          "weight": 0.8
        }
      ],
      "domain_focus": ["machine learning", "data engineering"],
      "summary": "This is a junior-level machine learning engineering role focused on building a strong foundation in modelling. The position offers structured mentorship and requires proficiency in Python and SQL, alongside a basic understanding of classical machine learning algorithms."
    },
    "alignment": {
      "matches": [
        {
          "requirement": {
            "text": "Solid Python engineering skills",
            "topic": "Python",
            "category": "language",
            "must_have": true,
            "weight": 0.9
          },
          "matched_evidence": {
            "name": "Python",
            "category": "language",
            "evidence_snippet": "Served models behind a FastAPI service handling 2M documents per day.",
            "depth": "hands_on",
            "claimed_only": false
          },
          "confidence": 0.9,
          "provenance": {
            "kind": "explicit",
            "requirement_node": "python",
            "evidence_node": "python",
            "path": ["python"],
            "hops": 0,
            "resolution_method": "lexical",
            "resolution_score": null,
            "note": "",
            "explanation": "python (explicit, 0 hop(s))"
          },
          "status": "matched"
        }
      ],
      "overall_score": 90.299,
      "must_have_coverage": 1.0,
      "nice_to_have_coverage": 0.25,
      "strengths": [],
      "gaps": [],
      "recommendations": [],
      "ontology_coverage": 1.0
    },
    "screening": {
      "outcome": "proceed",
      "reason": "Candidate meets the technical screening bar and is approved for the mock interview.",
      "unmet_must_haves": []
    },
    "interview_focus_topics": [
      {
        "topic": "pandas",
        "node_id": "pandas",
        "source": "partial_requirement",
        "priority": 0.476,
        "rationale": "partial match: pandas (explicit, 0 hop(s)); named on the CV but no work demonstrates it"
      },
      {
        "topic": "TensorFlow",
        "node_id": "tensorflow",
        "source": "partial_requirement",
        "priority": 0.454,
        "rationale": "partial match: tensorflow (explicit, 0 hop(s)); named on the CV but no work demonstrates it"
      }
    ]
  },
  "retrieved_questions": {
    "questions": [
      {
        "rank": 1,
        "id": "q_pandas_0007",
        "question": "Give an overview of Pandas and its significance in data manipulation.",
        "answer": "Pandas is a powerful Python library for data manipulation, analysis, and visualization. Key data structures are the Series (1-D) and the DataFrame (2-D)...",
        "primary_topic": "pandas",
        "topics": ["pandas", "data manipulation"],
        "seniority": ["junior", "mid"],
        "matched_focus_topics": ["pandas"],
        "focus_sources": ["partial_requirement"],
        "selection_reason": "top hybrid match for focus topic 'pandas'",
        "source_title": "Pandas Interview Questions",
        "source_url": "",
        "section": "Data Analysis",
        "score": 0.8123
      },
      {
        "rank": 2,
        "id": "q_tensorflow_0031",
        "question": "What is a tensor in TensorFlow and how does it differ from a NumPy array?",
        "answer": "A tensor is an n-dimensional array with a uniform dtype. Unlike a NumPy array, tensors can live on GPU/TPU and participate in automatic differentiation...",
        "primary_topic": "tensorflow",
        "topics": ["tensorflow", "tensors"],
        "seniority": ["junior"],
        "matched_focus_topics": ["TensorFlow"],
        "focus_sources": ["partial_requirement"],
        "selection_reason": "top hybrid match for focus topic 'TensorFlow'",
        "source_title": "TensorFlow Basics",
        "source_url": "",
        "section": "Deep Learning",
        "score": 0.7715
      }
    ],
    "covered_focus_topics": ["pandas", "TensorFlow"],
    "uncovered_focus_topics": []
  }
}
```

#### `RetrievedQuestion` fields

| Field | Type | Description |
|-------|------|-------------|
| `rank` | int ≥ 1 | Position in the deterministic ranking (1 = best). |
| `id` | string | Stable corpus id of the question. |
| `question` | string | The interview question text. |
| `answer` | string | Reference (ground-truth) answer — used later for scoring. |
| `primary_topic` | string | The question's main topic (ontology anchor). |
| `topics` | string[] | All topics tagged on the question. |
| `seniority` | `SeniorityLevel[]` | Seniority bands the question suits. |
| `matched_focus_topics` | string[] | Which of the candidate's focus topics this question covers. |
| `focus_sources` | `TopicSource[]` | Why those focus topics were on the list. |
| `selection_reason` | string | Human-readable reason this question was selected. |
| `source_title` | string | Origin document title (may be empty). |
| `source_url` | string | Origin URL (may be empty). |
| `section` | string | Origin section/category (may be empty). |
| `score` | float | Hybrid retrieval score. |

---

## 2. Interview Finalization — `POST /api/v1/interview/finalize`

### Purpose
Takes the **finished, already-scored interview transcript** and produces the comprehensive final report: a synthesized narrative (`strengths` / `gaps` / `recommendations`) computed from the whole transcript, merged with the dialogue output. The report is also persisted server-side to `data/reports/final_reports/{report_id}.json`.

### Content-Type
`application/json`

### Request body

| Field | Type | Required | Description |
|-------|------|:--------:|-------------|
| `transcript` | `QuestionRecord[]` | ✅ | The completed interview, one entry per main question. Must be non-empty and each entry must already contain `final_scores`. |

#### `QuestionRecord` fields

| Field | Type | Required | Description |
|-------|------|:--------:|-------------|
| `question` | string | ✅ | The main question asked. |
| `ground_truth` | string | ✅ | Reference answer (from `RetrievedQuestion.answer`). |
| `node_id` | string \| null | ✅ | Topic/ontology anchor (nullable, but the key must be present). |
| `main_answer` | string | ✅ | The candidate's first answer to the main question. |
| `follow_ups` | `FollowUpTurn[]` | ❌ (default `[]`) | Any follow-up exchanges (max 2 per question). |
| `combined_answer` | string | ✅ | Main answer + all follow-up answers joined — the text that was scored. |
| `final_scores` | object → `RubricScore` \| `ClaimBasedScore` | ✅ | Keyed by the 5 criteria (see below). |
| `feedback` | `EvaluationFeedback` | ✅ Required | Candidate-facing feedback (clarity/coherence/depth). Strictly required and non-null — a record without it is rejected with `422`. |

**`final_scores`** always has five keys. The value shape differs by criterion:

| Key | Value schema | Shape |
|-----|--------------|-------|
| `correctness` | `ClaimBasedScore` | `{ score, reasoning, details[] }` |
| `completeness` | `ClaimBasedScore` | `{ score, reasoning, details[] }` |
| `clarity` | `RubricScore` | `{ reasoning, score }` |
| `coherence` | `RubricScore` | `{ reasoning, score }` |
| `depth` | `RubricScore` | `{ reasoning, score }` |

- `RubricScore` → `reasoning: string`, `score: float (0–5)`
- `ClaimBasedScore` → `score: float (0–5)`, `reasoning: string`, `details: AnswerClaimAssessment[]`
- `AnswerClaimAssessment` → `answer_claim_id: string`, `category: "matched"|"contradicted"|"irrelevant"|"unverified"`, `matched_reference_claim_id: string|null`, `explanation: string|null`
- `FollowUpTurn` → `follow_up_type: FollowUpType`, `question: string`, `answer: string`, `evaluation: TurnEvaluation`
- `TurnEvaluation` → `scores: {criterion: float}`, `overall: float`, `action: Action`, `follow_up_type: FollowUpType|null`, `reason: string`
- `EvaluationFeedback` → `{ clarity, coherence, depth }`, each a `CriterionFeedback` → `status: "available"|"unavailable"`, `summary: string`, `improvement_actions: string[] (≤3)`

### Example request (abbreviated body)

```bash
curl -X POST "https://api.your-domain.com/api/v1/interview/finalize" \
  -H "Content-Type: application/json" \
  -d '{ "transcript": [ /* array of QuestionRecord objects, see below */ ] }'
```

### Final response — `200 OK`

| Field | Type | Description |
|-------|------|-------------|
| `report_id` | string | UUID (hex) of the report; also the saved filename. |
| `generated_at` | string (ISO-8601, UTC) | When the report was produced. |
| `overall` | float | Mean of `per_question_overall`. |
| `per_question_overall` | float[] | Per-question mean of the five criterion scores, rounded to 3 dp. |
| `narrative` | `NarrativeResponse` | `{ strengths[], gaps[], recommendations[] }` — synthesized from the transcript. |
| `transcript` | `QuestionRecord[]` | The transcript echoed back (unchanged). |

| Status | When | Body |
|--------|------|------|
| `200 OK` | Report generated and saved. | Full report (below). |
| `400 Bad Request` | `transcript` is empty. | `{"detail":"Transcript is empty."}` |
| `502 Bad Gateway` | Narrative LLM gateway failed. | `{"detail":"call='interview_narrative' failed ..."}` |

#### Complete response example

```json
{
  "report_id": "8f3c1e9a4b7d4e2f9a1c0b5d6e7f8a90",
  "generated_at": "2026-08-14T09:12:44.518293+00:00",
  "overall": 4.72,
  "per_question_overall": [4.8],
  "narrative": {
    "strengths": [
      "Demonstrated a thorough, accurate command of Pandas, covering its core data structures, I/O, time-series support, and integration with the scientific Python stack."
    ],
    "gaps": [
      "Left a few reference points on completeness uncovered — notably Pandas' cross-industry adoption and the breadth of its data-structure offerings."
    ],
    "recommendations": [
      "Probe hands-on depth with a live coding task (e.g. a groupby-then-merge) to confirm the breadth described is matched by practical fluency."
    ]
  },
  "transcript": [
    {
      "question": "Give an overview of Pandas and its significance in data manipulation.",
      "ground_truth": "Pandas is a powerful Python library for data manipulation, analysis, and visualization. Its flexibility and wealth of capabilities have made it indispensable across industries. …",
      "node_id": "pandas",
      "main_answer": "Pandas is a powerful Python library for data manipulation, analysis, and visualization. Its flexibility and wealth of capabilities have made it indispensable across industries. …",
      "follow_ups": [
        {
          "follow_up_type": "ADDITIONAL_FACTS",
          "question": "Can you provide a short code snippet that merges two DataFrames on a common column using an inner join, and describe the shape of the resulting DataFrame?",
          "answer": "Allows for custom function application through the apply() method. Supports multi-indexing… Integrates tools for dealing with null values… Pandas' str accessor enables efficient handling of text data…",
          "evaluation": {
            "scores": {
              "correctness": 5.0,
              "completeness": 4.0,
              "clarity": 5.0,
              "coherence": 5.0,
              "depth": 5.0
            },
            "overall": 4.8,
            "action": "MOVE_TO_NEXT_QUESTION",
            "follow_up_type": null,
            "reason": "answer satisfactory"
          }
        }
      ],
      "combined_answer": "Pandas is a powerful Python library for data manipulation, analysis, and visualization. …",
      "final_scores": {
        "correctness": {
          "score": 5.0,
          "reasoning": "28 matched, 0 contradicted, 3 unverified (excluded), 0 irrelevant (excluded) — correctness = 100.00%.",
          "details": [
            {
              "answer_claim_id": "c1",
              "category": "matched",
              "matched_reference_claim_id": "c1",
              "explanation": "Restates reference claim c1 that Pandas is a Python library for data manipulation, analysis, and visualization."
            }
          ]
        },
        "completeness": {
          "score": 4.0,
          "reasoning": "28 of 35 reference claims covered (recall = 80.00%).",
          "details": [
            {
              "answer_claim_id": "c1",
              "category": "matched",
              "matched_reference_claim_id": "c1",
              "explanation": "Restates reference claim c1 that Pandas is a Python library for data manipulation, analysis, and visualization."
            }
          ]
        },
        "clarity": {
          "reasoning": "The answer clearly lists Pandas' overview, its key components, and detailed functionalities in a straightforward manner without vague placeholders. …",
          "score": 5.0
        },
        "coherence": {
          "reasoning": "The response follows a logical order: overview, data structures, core functionalities, I/O, time series, visualization, performance, merging, filtering… ",
          "score": 5.0
        },
        "depth": {
          "reasoning": "The candidate answer covers all the topics and details present in the reference answer, matching its comprehensive explanation of Pandas' structures and capabilities. …",
          "score": 5.0
        }
      },
      "feedback": {
        "correctness": {
          "status": "available",
          "summary": "Your response perfectly aligns with the reference, correctly covering all key Pandas concepts without any contradictions. The few additional remarks are simply unverified, not erroneous.",
          "improvement_actions": [
            "Consider supporting unverified statements (e.g., industry indispensability) with brief evidence or citations.",
            "Add concrete examples or code snippets to illustrate the described functionalities."
          ]
        },
        "completeness": {
          "status": "available",
          "summary": "You covered 28 of the 35 reference points (80%), accurately describing Pandas' data structures, core functionalities, I/O, time-series support, visualization, performance optimizations, and integration with the scientific Python stack. The gaps are the explicit claims about cross-industry indispensability and data-structure richness.",
          "improvement_actions": [
            "Add a brief statement highlighting Pandas' widespread adoption and impact across industries.",
            "Explicitly note the richness of Pandas' data-structure offerings, such as hierarchical indexing and mixed-type columns."
          ]
        },
        "clarity": {
          "status": "available",
          "summary": "Your overview of Pandas is clear, comprehensive, and well-organized, covering key structures, functionalities, and use cases without vague language.",
          "improvement_actions": [
            "Add a short code example for each major feature to illustrate its use.",
            "Provide concrete performance comparisons or benchmarks where relevant."
          ]
        },
        "coherence": {
          "status": "available",
          "summary": "Your answer is well organized, presenting an overview of Pandas followed by a logical progression through its components and capabilities, which makes it easy to follow.",
          "improvement_actions": [
            "Add brief transition sentences between major sections to further smooth the flow.",
            "Maintain consistent heading formatting for each topic."
          ]
        },
        "depth": {
          "status": "available",
          "summary": "Your overview comprehensively mirrors the reference, covering all key structures, functionalities, and use cases of Pandas with clear explanations.",
          "improvement_actions": [
            "Add brief code examples to illustrate how specific functions (e.g., apply, merge) are used.",
            "Discuss trade-offs such as memory usage versus speed when employing chunking or Cython optimizations."
          ]
        }
      }
    }
  ]
}
```

---

## Appendix — Enumerations

Exact string values (all lowercase except the dialogue enums, which are uppercase):

| Enum | Values | Used in |
|------|--------|---------|
| `SeniorityLevel` | `intern`, `junior`, `mid`, `senior`, `staff`, `lead`, `principal` | CV/JD, `RetrievedQuestion.seniority` |
| `SkillCategory` | `framework`, `concept`, `tool`, `language`, `domain` | skills, requirements |
| `SkillDepth` | `mentioned`, `hands_on`, `expert_signal` | `SkillEvidence.depth` |
| `MatchStatus` | `matched`, `partial`, `gap` | `RequirementMatch.status` |
| `MatchEvidenceKind` | `explicit`, `specialization`, `prereq_implied`, `broader_implied`, `generalization`, `associated`, `duration`, `text_fallback`, `none` | `provenance.kind` |
| `ResolutionMethod` | `lexical`, `lexical_substring`, `embedding`, `unresolved` | `provenance.resolution_method` |
| `TopicSource` | `partial_requirement`, `gap_requirement`, `claimed_only`, `seniority`, `domain_focus` | focus topics, `focus_sources` |
| `ScreeningOutcome` | `proceed`, `reject`, `unassessable` | `screening.outcome` |
| `FollowUpType` | `ADDITIONAL_FACTS`, `CLARIFICATION`, `MODIFICATION_OF_CONDITIONS`, `CORRECTION` | `FollowUpTurn.follow_up_type` |
| `Action` | `MOVE_TO_NEXT_QUESTION`, `ASK_FOLLOW_UP` | `TurnEvaluation.action` |
| `CriterionFeedback.status` | `available`, `unavailable` | `feedback.*.status` |

---

**Two accuracy notes for the integrating teams:**

- **Score object shape is not uniform.** `correctness`/`completeness` (claim-based) put `score` first with a `details[]` array; `clarity`/`coherence`/`depth` (rubric) are `{reasoning, score}` with no `details`. Parse by key, not by position.
- **`/finalize` expects already-scored records with feedback.** Since the interview runs client-side, each `QuestionRecord` in the transcript must already carry both its `final_scores` **and** its `feedback` before it's sent (`feedback` is now strictly required — a missing/null value is rejected with `422`). The endpoint synthesizes the narrative but does not re-score answers or generate feedback.
