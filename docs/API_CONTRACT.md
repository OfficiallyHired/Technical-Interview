# AI Technical Interview — API Contract

**Audience:** Frontend (React) and Backend (Laravel) integration teams
**Schema version:** `2.0` · **API prefix:** `/api/v1` · **Framework:** FastAPI

All payloads are versioned Pydantic models. Field names, casing, and nesting below are authoritative — the JSON is emitted verbatim by `model_dump(mode="json")`.

### Integration flow

```
[React]  --(1) POST-->  [Laravel]  --multipart POST-->  /ai_pipeline/process  --> 200 {"status":"processing"}
                                                              |
                                                              | (background: parse CV -> retrieve -> sample 3)
                                                              v
                        [Laravel]  <--(2) webhook POST--  {user_profile, retrieved_questions}
                            |
                            | stores profile + questions (server-side only: they contain ground truth)
                            v
[React]  --(3) POST-->  [Laravel]  --POST-->  /interview/start  --> welcome + first prompt + STATE
                            |                                        (Laravel persists `state`)
                            v
[React]  --(4) POST-->  [Laravel]  --POST-->  /interview/turn   --> next prompt + updated STATE
   ^                        |                                        repeat while interview_finished == false
   +------------------------+
                            |
                            v
[React]  --(5) POST-->  [Laravel]  --POST-->  /interview/finalize --> comprehensive report
```

---

## What changed recently

If you integrated against an earlier draft, these are the breaking differences. Everything below is
already reflected in the tables and examples in this document.

| Area | Before | Now |
|---|---|---|
| Question fields | `{question, answer}` | **`{id, text, ground_truth, node_id}`** (`InterviewQuestion`) |
| Question payload | full 14-field `RetrievedQuestion` | narrowed to those 4 — retrieval-only fields are dropped (§1.8) |
| Transcript record | `main_answer`, `final_scores` | **`answer`**, **`evaluation`** |
| `/finalize` scores | `correctness` had `{score, reasoning, details[]}`; rubrics had `{reasoning, score}` | **uniform `evaluation.scores.{criterion} = {"score": float}`** + `evaluation.overall_score` (§4.4) |
| `/finalize` follow-ups | `evaluation` carried `action`, `follow_up_type`, `reason` | **`{scores, overall_score}`** only |
| `/finalize` feedback | included `status` | **`status` omitted** (archive only) |
| `/finalize` record | included `combined_answer` | **removed** |
| `/interview/start` response | echoed `questions[]`, `first_question`, `num_questions`, `question_index`, `interview_finished` | **`{welcome, prompt, total_questions, state}`** only (§2.4) |
| The interview loop | no turn endpoint existed | **`POST /interview/turn`** (§3) |
| `/interview/start` request | `{user_profile, retrieved_questions}` | **`user_name` added** (optional) — personalises the welcome and closing lines; also stored in `state.user_name` (§2.3) |
| `/interview/finalize` request | `state` **or** a legacy hand-built `transcript` | **`state` only, and now required** — the `transcript` field is removed; posting one returns `422` (§4.3) |

**The one that bites hardest:** scores in the `/finalize` response are now uniform, so the old
"parse claim-based and rubric criteria differently" branch is obsolete — see §4.4.

---

## Endpoints at a glance

| § | Endpoint | Sync? | Purpose |
|:--:|---|---|---|
| [1](#1-parsing--retrieval--post-apiv1ai_pipelineprocess) | `POST /ai_pipeline/process` | async → webhook | CV + JD → profile + 3 questions |
| [2](#2-interview-start--post-apiv1interviewstart) | `POST /interview/start` | sync | Open the interview → welcome, first question, initial `state` |
| [3](#3-interview-turn--post-apiv1interviewturn) | `POST /interview/turn` | sync (~10–40s) | **The loop.** One answer → next prompt + updated `state` |
| [4](#4-interview-finalization--post-apiv1interviewfinalize) | `POST /interview/finalize` | sync (~20–40s) | Finished `state` → feedback + narrative + report |

---

## Core concepts

### The AI service is stateless

It holds nothing between calls. The entire interview lives in the `state` object returned by
`/start` and `/turn`. **Laravel persists `state` and echoes it back on the next turn.** An AI
redeploy mid-interview loses nothing.

### `state` is server-side only

It embeds the ground truth, the scores and the feedback. Store it, echo it back **unmodified**, but
**never forward it to the browser**. Everything the candidate is allowed to see is already a
top-level field of the response next to it.

Its full contents are documented in [§3.5](#35-what-is-inside-state) — read it to size your database
column and to build your schema, but do not build application logic on its internal shape.

### Security rules (non-negotiable)

| Rule | Why |
|---|---|
| Never send `state` to the browser | Contains `questions[].ground_truth` — the answer key. |
| Never send `records[].ground_truth` / `evaluation` / `feedback` to the browser mid-interview | Lets a candidate game the remaining questions. |
| React never calls this API directly | The AI service must not be publicly routable; Laravel authenticates every request and proxies. |

`/turn` responses are already sanitised — forwarding those top-level fields as-is is safe.

---

## 1. Parsing & Retrieval — `POST /api/v1/ai_pipeline/process`

### 1.1 Purpose
Accepts a CV file and a job description, then **immediately returns** while a background worker (FastAPI `BackgroundTasks`) parses the CV into a `CandidateProfile`, retrieves the matching interview questions, and **POSTs the combined result to the caller-supplied webhook URL**. The endpoint is stateless and safe to run behind multiple workers.

### 1.2 Content-Type
`multipart/form-data`

### 1.3 Request parameters

| Field | Type | Required | Default | Description |
|-------|------|:--------:|---------|-------------|
| `cv_file` | file (binary) | ✅ | — | Candidate CV. Must be **`.pdf`** or **`.docx`** (rejected with `415` otherwise). |
| `jd_text` | string | ✅ | — | Raw job-description text. |
| `webhook_url` | string (URL) | ✅ | — | Absolute URL that receives the result `POST` (see **Webhook Payload**). |
| `llm_provider` | string | ❌ | from `.env` | Parsing chat provider: `inception` (mercury-2), `google_genai`, or `openai` (local server). |
| `llm_model` | string | ❌ | from `.env` | Chat model id used for CV/JD extraction. |
| `llm_base_url` | string | ❌ | from `.env` | Base URL of a local OpenAI-compatible chat server (only when `llm_provider=openai`). |
| `embedding_provider` | string | ❌ | from `.env` | Embedding provider: `google_genai` or `openai`. |
| `embedding_model` | string | ❌ | from `.env` | Embedding model id for skill resolution. |
| `embedding_base_url` | string | ❌ | from `.env` | Base URL of a local OpenAI-compatible embedding server. |

> **Omit any of the six model fields and the server's own `.env` configuration is used;
> send one to override it for that request only.**
>
> **Allowed values for the six model fields — including the full model-id catalogue, the
> provider auto-detection rules, and a JSON Schema you can validate against before POSTing —
> are in [MODEL_CONFIGURATION.md](MODEL_CONFIGURATION.md). Note that invalid values are not
> rejected with `4xx`; they surface as a `"status":"failed"` webhook.**

> The primary chat model defaults to **`mercury-2`** (Inception provider). If the primary call fails for any reason, the gateway automatically falls back to the local llama.cpp model (`qwen2.5-7b-instruct` at `http://127.0.0.1:8080/v1`).

### 1.4 Example request

```bash
curl -X POST "https://api.your-domain.com/api/v1/ai_pipeline/process" \
  -H "Content-Type: multipart/form-data" \
  -F "cv_file=@/path/to/amina_saleh_cv.pdf" \
  -F "jd_text=Junior Machine Learning Engineer. Requires solid Python and SQL..." \
  -F "webhook_url=https://laravel.your-domain.com/api/interview/ingest"
```

### 1.5 Immediate response — `200 OK`

```json
{ "status": "processing" }
```

| Status | When | Body |
|--------|------|------|
| `200 OK` | Request accepted, background job queued. | `{"status":"processing"}` |
| `415 Unsupported Media Type` | `cv_file` is not `.pdf`/`.docx`. | `{"detail":"Unsupported file type '.txt'; expected .pdf or .docx."}` |

> ⚠️ A `200` means **accepted**, not **completed**. The actual result is delivered only via the webhook.

### 1.6 Webhook payload (delivered to `webhook_url`)

The background task sends a single `POST` with `Content-Type: application/json`. There are two shapes:

**On success** — `status: "completed"`:

| Field | Type | Description |
|-------|------|-------------|
| `status` | string | Always `"completed"`. |
| `user_profile` | `CandidateProfile` | Full deterministic CV↔JD analysis (see schema below). |
| `retrieved_questions.questions` | `InterviewQuestion[]` | The **3 sampled** interview questions, each `{id, text, ground_truth, node_id}`. See §1.8. |
| `retrieved_questions.covered_focus_topics` | string[] | Focus topics that got at least one question. |
| `retrieved_questions.uncovered_focus_topics` | string[] | Focus topics with no retrieved question. |

**On failure** — `status: "failed"` (parsing/retrieval raised, or the model gateway was unavailable):

```json
{ "status": "failed", "error": "LLMGatewayError: call='jd_analysis' failed after 3 attempts" }
```

### 1.7 Complete success payload example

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
          "technologies": [
            "NumPy"
          ],
          "role": null,
          "outcomes": "Wrote up the derivation in a blog post."
        }
      ],
      "years_of_experience": 3.0,
      "seniority_signal": "mid",
      "education_highlights": [
        "BSc Computer Science, University of Damascus, 2021"
      ],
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
      "domain_focus": [
        "machine learning",
        "data engineering"
      ],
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
            "path": [
              "python"
            ],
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
        "id": "q_pandas_0007",
        "text": "Give an overview of Pandas and its significance in data manipulation.",
        "ground_truth": "Pandas is a powerful Python library for data manipulation, analysis, and visualization. Key data structures are the Series (1-D) and the DataFrame (2-D)...",
        "node_id": "pandas"
      },
      {
        "id": "q_tensorflow_0031",
        "text": "What is a tensor in TensorFlow and how does it differ from a NumPy array?",
        "ground_truth": "A tensor is an n-dimensional array with a uniform dtype. Unlike a NumPy array, tensors can live on GPU/TPU and participate in automatic differentiation...",
        "node_id": "tensorflow"
      }
    ],
    "covered_focus_topics": [
      "pandas",
      "TensorFlow"
    ],
    "uncovered_focus_topics": []
  }
}
```

### 1.8 `InterviewQuestion` fields

The webhook delivers only what the interview needs. Retrieval internally ranks a larger
`RetrievedQuestion` pool (with `rank`, `topics`, `seniority`, `focus_sources`,
`selection_reason`, `source_title`, `source_url`, `section`, `score`), then samples
`interview_question_count` (default **3**) and narrows each to these four fields — the
remaining ten are read by nothing downstream and would only inflate every payload and every
stored state.

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Stable corpus id of the question. Use it to correlate back to your question bank. |
| `text` | string | The interview question text. Safe to show the candidate. |
| `ground_truth` | string | **Reference answer.** Used for scoring — **never send to the browser.** |
| `node_id` | string \| null | Ontology anchor, carried from the retrieved question's `primary_topic`. Null when retrieval had none. Reappears on every transcript record. |

Post this array back to `/interview/start` unchanged (§2.3).


---

## 2. Interview Start — `POST /api/v1/interview/start`

### 2.1 Purpose

Opens the interview. Send back the profile and questions you stored from the §1 webhook; receive the
greeting, the first question, and the **initial `state`** to persist.

Cost: one LLM call (the welcome line), ~5–15s.

### 2.2 Content-Type

`application/json`

### 2.3 Request body

| Field | Type | Required | Description |
|-------|------|:--------:|-------------|
| `user_profile` | `CandidateProfile` | ✅ | The webhook's `user_profile` object, unmodified. |
| `retrieved_questions.questions` | `InterviewQuestion[]` | ✅ | The webhook's `retrieved_questions.questions` array (3 items). Must be non-empty. |
| `user_name` | `string` | ➖ | The candidate's display name, e.g. `"Amina"`. Used to personalise the welcome and closing lines. Send the **first name** — the interviewer speaks it aloud. Omitted or `""` falls back to a name-free greeting. |

> **Send the webhook's questions unchanged — extra keys are ignored.** The interview only needs
> `{id, text, ground_truth, node_id}` (`InterviewQuestion`); the other retrieval-only fields (`rank`,
> `topics`, `seniority`, `focus_sources`, `selection_reason`, `source_*`, `score`, ...) are read by
> nothing downstream and are dropped on validation. That is why `state.questions[]` comes back smaller
> than what you sent — it is not an error. Posting the already-narrowed 3-field shape works too. Keep
> your own copy of the full webhook payload if you want the retrieval metadata for analytics.

```json
{
  "user_profile":        { "...the webhook's user_profile object, verbatim..." },
  "retrieved_questions": { "questions": [ "...the webhook's 3 questions, verbatim..." ] },
  "user_name": "Amina"
}
```

> `user_name` is sent **only here**. It is stored inside `state`, so the closing line at the end of
> the interview is personalised too without you resending it on every `/turn`.

### 2.4 Response fields — `200 OK`

| Field | Type | Send to browser? | Notes |
|---|---|:--:|---|
| `welcome` | `string` | ✅ | Greeting to show before the first question. |
| `prompt` | `string` | ✅ | The first question's text. |
| `total_questions` | `int` | ✅ | Normally `3`. For the "Question 1 of N" indicator. |
| `state` | `object` | ❌ **never** | Persist it; echo it into the first `/turn`. |

`question_index` and `interview_finished` are **not** returned — at start they are always `0` and
`false`. Start your counter at `0` and go straight to `/turn`.

> The response deliberately does **not** echo the questions back. `ground_truth` is the reference
> answer, so returning that array would put the full answer key one careless `return $response`
> away from the candidate.

### 2.5 Complete success payload example

Real output, 2 questions shown (production sends 3). Every key the endpoint can emit is present.

```json
{
  "welcome": "Hello Amina, welcome. I'm your interviewer today. We'll go through a few questions on your ML background - take your time.",
  "next_question": "Give an overview of Pandas and its significance in data manipulation.",
  "total_questions": 2,
  "state": {
    "questions": [
      {
        "id": "q_pandas_0007",
        "text": "Give an overview of Pandas and its significance in data manipulation.",
        "ground_truth": "Pandas is a Python library for data manipulation and analysis. Its core structures are the 1-D Series and the 2-D DataFrame.",
        "node_id": "pandas"
      },
      {
        "id": "q_tensorflow_0031",
        "text": "What is a tensor in TensorFlow and how does it differ from a NumPy array?",
        "ground_truth": "A tensor is an n-dimensional array with a uniform dtype. Unlike a NumPy array it can live on GPU/TPU and participate in automatic differentiation.",
        "node_id": "tensorflow"
      }
    ],
    "current_question_index": 0,
    "current_history": [],
    "follow_ups_asked_for_current": 0,
    "records": [],
    "finished": false,
    "pending_follow_up": null,
    "follow_up_turns": [],
    "pending_prompt": "Give an overview of Pandas and its significance in data manipulation.",
    "closing": null,
    "turn_index": 0,
    "seniority": "mid",
    "summary": "Amina Saleh is a Machine Learning Engineer with 3 years of experience specializing in deep learning and natural language processing. She has a proven track record of taking models from data collection through to high-scale production deployment. Her expertise spans model training, optimization, and infrastructure management.",
    "user_name": "Amina"
  }
}
```

### 2.6 Errors

| Code | When | Body |
|---|---|---|
| `400` | `retrieved_questions.questions` is empty. | `{"detail":"No questions to interview with."}` |
| `422` | `user_profile` missing or malformed. | Pydantic validation detail. |

---

## 3. Interview Turn — `POST /api/v1/interview/turn`

### 3.1 Purpose — the interview loop

Submit **one** answer, get the next prompt. **Repeat while `interview_finished` is `false`.**

The AI decides whether that next prompt is a *follow-up on the same question* or the *next main
question* — the caller never makes that decision. A question may receive at most **2 follow-ups**
before the interview moves on, so a 3-question interview is between **3 and 9 turns**.

```
state = start_response.state
loop:
    answer   = ask the candidate (show `prompt`)
    response = POST /interview/turn { state, answer, turn_index: state.turn_index }
    state    = response.state            # persist before replying to the browser
    if response.interview_finished: break
    prompt   = response.prompt           # follow-up or next question
then: POST /interview/finalize { state }
```

Cost: 3–4 LLM calls per turn (~10–40s). Set the client timeout to **120s**.

### 3.2 Content-Type

`application/json`

### 3.3 Request body

| Field | Type | Required | Description |
|-------|------|:--------:|-------------|
| `state` | `object` | ✅ | The `state` from the previous `/start` or `/turn`, **unmodified**. |
| `answer` | `string` | ✅ | The candidate's answer. Must be non-empty after trimming. |
| `turn_index` | `int` | ⬜ | Replay guard. When supplied it must equal `state.turn_index`, else `409`. Strongly recommended. |

```json
{
  "state": { "...the exact object from the previous response, unmodified..." },
  "answer": "Pandas is a Python library for working with tables.",
  "turn_index": 0
}
```

### 3.4 Response fields — `200 OK`

| Field | Type | Send to browser? | Notes |
|---|---|:--:|---|
| `prompt` | `string \| null` | ✅ | Next question or follow-up. `null` once finished. |
| `is_follow_up` | `bool` | ✅ | `true` when `prompt` digs into the same question. |
| `question_index` | `int` | ✅ | 0-based index of the current question. Equals `total_questions` when finished. |
| `total_questions` | `int` | ✅ | Normally `3`. |
| `interview_finished` | `bool` | ✅ | **Loop until this is `true`.** |
| `closing` | `string \| null` | ✅ | Sign-off line; non-null only on the final turn. |
| `turn_index` | `int` | ✅ | Incremented each turn; send back as the next request's `turn_index`. |
| `state` | `object` | ❌ **never** | Updated envelope — persist and echo next turn. |

Everything except `state` is already sanitised: it carries **no** scores, feedback or ground truth,
so the whole object minus `state` is safe to return to the browser as-is.

### 3.5 What is inside `state`

You never build or parse this — store what you were given and send it back byte-for-byte. It is
documented so you can **model your database schema and size the column**.

| Field | Type | Meaning |
|---|---|---|
| `questions` | `InterviewQuestion[]` | The sampled questions: `{id, text, ground_truth, node_id}`. **`ground_truth` is the reference answer.** Never changes during the interview. |
| `current_question_index` | `int` | Which question is being asked (0-based). Equals `questions.length` once finished. |
| `current_history` | `string[]` | Answers given to the *current* question so far. Reset to `[]` when the question is finalized. |
| `follow_ups_asked_for_current` | `int` | Follow-ups asked on the current question. Hard-capped at `2`, reset to `0` per question. |
| `records` | `QuestionRecord[]` | Completed questions with scores. Grows by one per finalized question. **Richer than the `/finalize` response transcript** — see the note under §4.4. |
| `finished` | `bool` | Mirrors the response's `interview_finished`. |
| `pending_follow_up` | `object \| null` | `{follow_up_type, question}` while a follow-up awaits an answer, else `null`. |
| `follow_up_turns` | `FollowUpTurn[]` | Follow-ups for the *in-progress* question; moved into the record on finalization, then reset to `[]`. |
| `pending_prompt` | `string \| null` | The prompt awaiting an answer — same text as the response's `prompt`. |
| `closing` | `string \| null` | Sign-off line, set on the final turn. |
| `turn_index` | `int` | Incremented every turn. The replay guard. |
| `seniority` | `string` | Persona input derived from the profile at `/start`. |
| `summary` | `string` | Persona input derived from the profile at `/start`. |
| `user_name` | `string` | The `user_name` you sent to `/start` (`""` if omitted). Carried here so the closing line can address the candidate by name without you resending it. |

**Size** (measured): **~1.4 KB** at `/start`, **~5.4 KB** for a finished 2-question interview,
**~7–10 KB** for a finished 3-question interview. `records[]` (scores, claim details, feedback)
is ~70% of that; the questions are only ~10%. A MongoDB document or a MySQL `JSON`/`LONGTEXT`
column holds this comfortably — no compression needed.

> **Expected empty values.** These keys are always present but are `null`/`[]` much of the time:
> `pending_follow_up` (null unless a follow-up is outstanding), `follow_up_turns` (`[]` between
> questions), `closing` (null until the last turn), `pending_prompt` (null once finished),
> `current_history` (`[]` between questions), `records[].follow_ups` (`[]` when a question was
> answered well first time), and `records[].feedback.*.improvement_actions` (`[]` until `/finalize`).
> Model them as nullable/optional — none of them ever disappear from the object.

### 3.6 Complete payload example — mid-interview (follow-up asked)

The candidate answered weakly, so the policy asked a `CORRECTION` follow-up instead of advancing.
Note `records` is still `[]`: **a question only lands in `records` when it is finalized.**

```json
{
  "next_question": "Which of the two structures would you use for tabular data, and why?",
  "is_follow_up": true,
  "question_index": 0,
  "total_questions": 2,
  "interview_finished": false,
  "closing": null,
  "turn_index": 1,
  "state": {
    "questions": [
      {
        "id": "q_pandas_0007",
        "text": "Give an overview of Pandas and its significance in data manipulation.",
        "ground_truth": "Pandas is a Python library for data manipulation and analysis. Its core structures are the 1-D Series and the 2-D DataFrame.",
        "node_id": "pandas"
      },
      {
        "id": "q_tensorflow_0031",
        "text": "What is a tensor in TensorFlow and how does it differ from a NumPy array?",
        "ground_truth": "A tensor is an n-dimensional array with a uniform dtype. Unlike a NumPy array it can live on GPU/TPU and participate in automatic differentiation.",
        "node_id": "tensorflow"
      }
    ],
    "current_question_index": 0,
    "current_history": [
      "Pandas is a Python library for working with tables."
    ],
    "follow_ups_asked_for_current": 1,
    "records": [],
    "finished": false,
    "pending_follow_up": {
      "follow_up_type": "CORRECTION",
      "question": "Which of the two structures would you use for tabular data, and why?"
    },
    "follow_up_turns": [],
    "pending_prompt": "Which of the two structures would you use for tabular data, and why?",
    "closing": null,
    "turn_index": 1,
    "seniority": "mid",
    "summary": "Amina Saleh is a Machine Learning Engineer with 3 years of experience specializing in deep learning and natural language processing. She has a proven track record of taking models from data collection through to high-scale production deployment. Her expertise spans model training, optimization, and infrastructure management.",
    "user_name": "Amina"
  }
}
```

### 3.7 Complete payload example — final turn (interview finished)

**This is the full, finished interview state — model your MongoDB schema on this object.** Every key
the API can emit is present. `prompt` is `null`, `closing` is set, `interview_finished` is `true`,
and `records` holds one entry per question (the first with a follow-up, the second without).

```json
{
  "next_question": null,
  "is_follow_up": false,
  "question_index": 2,
  "total_questions": 2,
  "interview_finished": true,
  "closing": "That's everything from me, Amina. Thanks for your time today - your report will be ready shortly.",
  "turn_index": 3,
  "state": {
    "questions": [
      {
        "id": "q_pandas_0007",
        "text": "Give an overview of Pandas and its significance in data manipulation.",
        "ground_truth": "Pandas is a Python library for data manipulation and analysis. Its core structures are the 1-D Series and the 2-D DataFrame.",
        "node_id": "pandas"
      },
      {
        "id": "q_tensorflow_0031",
        "text": "What is a tensor in TensorFlow and how does it differ from a NumPy array?",
        "ground_truth": "A tensor is an n-dimensional array with a uniform dtype. Unlike a NumPy array it can live on GPU/TPU and participate in automatic differentiation.",
        "node_id": "tensorflow"
      }
    ],
    "current_question_index": 2,
    "current_history": [],
    "follow_ups_asked_for_current": 0,
    "records": [
      {
        "question": "Give an overview of Pandas and its significance in data manipulation.",
        "ground_truth": "Pandas is a Python library for data manipulation and analysis. Its core structures are the 1-D Series and the 2-D DataFrame.",
        "node_id": "pandas",
        "answer": "Pandas is a Python library for working with tables.",
        "follow_ups": [
          {
            "follow_up_type": "CORRECTION",
            "question": "Which of the two structures would you use for tabular data, and why?",
            "answer": "The DataFrame, because it is two-dimensional and labelled.",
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
        "combined_answer": "Pandas is a Python library for working with tables. The DataFrame, because it is two-dimensional and labelled.",
        "evaluation": {
          "correctness": {
            "score": 5.0,
            "reasoning": "28 matched, 0 contradicted \u2014 correctness = 100.00%.",
            "details": [
              {
                "answer_claim_id": "c1",
                "category": "matched",
                "matched_reference_claim_id": "c1",
                "explanation": "Restates reference claim c1 that Pandas is a Python library for data manipulation."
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
                "explanation": "Restates reference claim c1 that Pandas is a Python library for data manipulation."
              }
            ]
          },
          "clarity": {
            "reasoning": "Clear, well-ordered explanation.",
            "score": 5.0
          },
          "coherence": {
            "reasoning": "Logical progression.",
            "score": 5.0
          },
          "depth": {
            "reasoning": "Covers the reference mechanisms.",
            "score": 5.0
          }
        },
        "feedback": {
          "clarity": {
            "status": "unavailable",
            "summary": "Feedback is being generated.",
            "improvement_actions": []
          },
          "coherence": {
            "status": "unavailable",
            "summary": "Feedback is being generated.",
            "improvement_actions": []
          },
          "depth": {
            "status": "unavailable",
            "summary": "Feedback is being generated.",
            "improvement_actions": []
          }
        }
      },
      {
        "question": "What is a tensor in TensorFlow and how does it differ from a NumPy array?",
        "ground_truth": "A tensor is an n-dimensional array with a uniform dtype. Unlike a NumPy array it can live on GPU/TPU and participate in automatic differentiation.",
        "node_id": "tensorflow",
        "answer": "A tensor is an n-dimensional array that can run on a GPU and supports autodiff.",
        "follow_ups": [],
        "combined_answer": "A tensor is an n-dimensional array that can run on a GPU and supports autodiff.",
        "evaluation": {
          "correctness": {
            "score": 5.0,
            "reasoning": "28 matched, 0 contradicted \u2014 correctness = 100.00%.",
            "details": [
              {
                "answer_claim_id": "c1",
                "category": "matched",
                "matched_reference_claim_id": "c1",
                "explanation": "Restates reference claim c1 that Pandas is a Python library for data manipulation."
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
                "explanation": "Restates reference claim c1 that Pandas is a Python library for data manipulation."
              }
            ]
          },
          "clarity": {
            "reasoning": "Clear, well-ordered explanation.",
            "score": 5.0
          },
          "coherence": {
            "reasoning": "Logical progression.",
            "score": 5.0
          },
          "depth": {
            "reasoning": "Covers the reference mechanisms.",
            "score": 5.0
          }
        },
        "feedback": {
          "clarity": {
            "status": "unavailable",
            "summary": "Feedback is being generated.",
            "improvement_actions": []
          },
          "coherence": {
            "status": "unavailable",
            "summary": "Feedback is being generated.",
            "improvement_actions": []
          },
          "depth": {
            "status": "unavailable",
            "summary": "Feedback is being generated.",
            "improvement_actions": []
          }
        }
      }
    ],
    "finished": true,
    "pending_follow_up": null,
    "follow_up_turns": [],
    "pending_prompt": null,
    "closing": "That's everything from me, Amina. Thanks for your time today - your report will be ready shortly.",
    "turn_index": 3,
    "seniority": "mid",
    "summary": "Amina Saleh is a Machine Learning Engineer with 3 years of experience specializing in deep learning and natural language processing. She has a proven track record of taking models from data collection through to high-scale production deployment. Her expertise spans model training, optimization, and infrastructure management.",
    "user_name": "Amina"
  }
}
```

> **`records[].feedback` is `"unavailable"` here and that is correct** — feedback is generated in one
> concurrent batch at `/finalize` (§4), not during the interview. `summary` and
> `improvement_actions` are filled in there. Note the `status` flag exists only inside `state` and
> the archived report; the `/finalize` response omits it (§4.4).

### 3.8 Errors

| Code | When | Recovery |
|---|---|---|
| `409` | Interview already finished, **or** stale `turn_index`. | Re-read your stored `state`; do not resend. |
| `422` | Empty `answer`, or malformed `state`. | Fix the request. |
| `502` | Primary **and** fallback LLM failed. | **State was not advanced** — safely retry the same turn. |

---

## 4. Interview Finalization — `POST /api/v1/interview/finalize`

### 4.1 Purpose
Takes the **finished interview state**, generates every question's feedback concurrently, and produces the comprehensive final report: a synthesized narrative (`strengths` / `gaps` / `recommendations`) computed from the whole transcript, merged with the dialogue output. The report is also persisted server-side to `data/reports/final_reports/{report_id}.json`.

Answers were already scored during `/turn`; only feedback and the narrative are produced here. That is ~10 LLM calls but **not 10 round-trips**: all 9 feedback calls (3 questions × 3 criteria) are issued concurrently, then the narrative runs once. Wall time is therefore about **two LLM round-trips, ~20–40s**.

This endpoint is **synchronous** — it returns the finished report in the response body. There is no webhook. Call it from a **Laravel queued job** (a worker blocking ~30s is exactly what queues are for) and have React poll for the report; set the client timeout to **180s**.

### 4.2 Content-Type
`application/json`

### 4.3 Request body

| Field | Type | Required | Description |
|-------|------|:--------:|-------------|
| `state` | `object` | ✅ | The `state` from the final `/turn` (the one with `interview_finished: true`). The only accepted input. |

> Scores are never accepted from a caller. The report is built exclusively from the `records[]`
> the service itself wrote during `/turn`, so a client cannot submit its own evaluations.

```json
{ "state": { "...the state from the last turn..." } }
```

### 4.4 Transcript entry fields (response shape)

The response transcript is **deliberately leaner than the archived report**. Scores appear
without their `reasoning`/`details` evidence, `combined_answer` is dropped, and the feedback
`status` flag is omitted. The full record — including the claim-level audit trail behind
every number — is still written to `data/reports/final_reports/{report_id}.json`.

| Field | Type | Description |
|-------|------|-------------|
| `question` | string | The main question asked. |
| `ground_truth` | string | Reference answer. **Server-side only.** |
| `node_id` | string \| null | Ontology anchor. |
| `answer` | string | The candidate's first answer to the main question. |
| `follow_ups` | array | Follow-up exchanges (max 2 per question); see below. |
| `evaluation.scores` | object | `{criterion: {score}}` for all five criteria. |
| `evaluation.overall_score` | float | Mean of the five criterion scores, rounded to 3 dp. Same value as this question's entry in `per_question_overall`. |
| `feedback` | object | `{clarity, coherence, depth}`, each `{summary, improvement_actions[]}`. |

**`follow_ups[]`** → `follow_up_type`, `question`, `answer`, and
`evaluation: {scores: {criterion: {score}}, overall_score}` — the same shape as the record's own
`evaluation`, scoring the answer *at that point in the exchange*.

**`evaluation.scores`** always carries the same five keys — `correctness`, `completeness`,
`clarity`, `coherence`, `depth` — each `{"score": float}` in the 0–5 range. The claim-based
and rubric criteria share one uniform shape, so you can parse them with a single branch.
**`evaluation.overall_score`** is their mean, so you never have to compute it client-side.

`improvement_actions` holds at most 3 strings and may be empty.

### 4.5 Example request

```bash
curl -X POST "https://api.your-domain.com/api/v1/interview/finalize" \
  -H "Content-Type: application/json" \
  -d '{ "state": { "...the state from the final /turn..." } }'
```

### 4.6 Response fields — `200 OK`

| Field | Type | Description |
|-------|------|-------------|
| `report_id` | string | UUID (hex) of the report; also the saved filename. |
| `generated_at` | string (ISO-8601, UTC) | When the report was produced. |
| `overall` | float | Mean of `per_question_overall`. |
| `per_question_overall` | float[] | Per-question mean of the five criterion scores, rounded to 3 dp. |
| `narrative` | `NarrativeResponse` | `{ strengths[], gaps[], recommendations[] }` — synthesized from the transcript. |
| `transcript` | array | One entry per question, in order. **Slimmed for the response** — see §4.4. |

| Status | When | Body |
|--------|------|------|
| `200 OK` | Report generated and saved. | Full report (below). |
| `400 Bad Request` | `state.records` is empty — no question was completed. | `{"detail":"Transcript is empty."}` |
| `422 Unprocessable Entity` | `state` missing or malformed. | Pydantic validation detail. |
| `502 Bad Gateway` | Feedback or narrative LLM gateway failed. | `{"detail":"call='interview_narrative' failed ..."}` |

### 4.7 Complete success payload example

```json
{
  "report_id": "8f3c1e9a4b7d4e2f9a1c0b5d6e7f8a90",
  "generated_at": "2026-08-16T09:12:44.518293+00:00",
  "overall": 4.8,
  "narrative": {
    "strengths": [
      "Demonstrated an accurate command of Pandas' core data structures."
    ],
    "gaps": [
      "Left a few completeness points uncovered, notably cross-industry adoption."
    ],
    "recommendations": [
      "Probe hands-on depth with a live groupby-then-merge task."
    ]
  },
  "transcript": [
    {
      "question": "Give an overview of Pandas and its significance in data manipulation.",
      "ground_truth": "Pandas is a Python library for data manipulation and analysis. Its core structures are the 1-D Series and the 2-D DataFrame.",
      "node_id": "pandas",
      "answer": "Pandas is a Python library for working with tables.",
      "follow_ups": [
        {
          "follow_up_type": "CORRECTION",
          "question": "Which of the two structures would you use for tabular data, and why?",
          "answer": "The DataFrame, because it is two-dimensional and labelled.",
          "evaluation": {
            "scores": {
              "correctness": {
                "score": 5.0
              },
              "completeness": {
                "score": 4.0
              },
              "clarity": {
                "score": 5.0
              },
              "coherence": {
                "score": 5.0
              },
              "depth": {
                "score": 5.0
              }
            },
            "overall_score": 4.8
          }
        }
      ],
      "evaluation": {
        "scores": {
          "correctness": {
            "score": 5.0
          },
          "completeness": {
            "score": 4.0
          },
          "clarity": {
            "score": 5.0
          },
          "coherence": {
            "score": 5.0
          },
          "depth": {
            "score": 5.0
          }
        },
        "overall_score": 4.8
      },
      "feedback": {
        "clarity": {
          "summary": "You covered Pandas' core structures accurately and explained the DataFrame clearly.",
          "improvement_actions": [
            "Add a short code example for merge().",
            "Mention memory trade-offs when chunking."
          ]
        },
        "coherence": {
          "summary": "You covered Pandas' core structures accurately and explained the DataFrame clearly.",
          "improvement_actions": [
            "Add a short code example for merge().",
            "Mention memory trade-offs when chunking."
          ]
        },
        "depth": {
          "summary": "You covered Pandas' core structures accurately and explained the DataFrame clearly.",
          "improvement_actions": [
            "Add a short code example for merge().",
            "Mention memory trade-offs when chunking."
          ]
        }
      }
    },
    {
      "question": "What is a tensor in TensorFlow and how does it differ from a NumPy array?",
      "ground_truth": "A tensor is an n-dimensional array with a uniform dtype. Unlike a NumPy array it can live on GPU/TPU and participate in automatic differentiation.",
      "node_id": "tensorflow",
      "answer": "A tensor is an n-dimensional array that can run on a GPU and supports autodiff.",
      "follow_ups": [],
      "evaluation": {
        "scores": {
          "correctness": {
            "score": 5.0
          },
          "completeness": {
            "score": 4.0
          },
          "clarity": {
            "score": 5.0
          },
          "coherence": {
            "score": 5.0
          },
          "depth": {
            "score": 5.0
          }
        },
        "overall_score": 4.8
      },
      "feedback": {
        "clarity": {
          "summary": "You covered Pandas' core structures accurately and explained the DataFrame clearly.",
          "improvement_actions": [
            "Add a short code example for merge().",
            "Mention memory trade-offs when chunking."
          ]
        },
        "coherence": {
          "summary": "You covered Pandas' core structures accurately and explained the DataFrame clearly.",
          "improvement_actions": [
            "Add a short code example for merge().",
            "Mention memory trade-offs when chunking."
          ]
        },
        "depth": {
          "summary": "You covered Pandas' core structures accurately and explained the DataFrame clearly.",
          "improvement_actions": [
            "Add a short code example for merge().",
            "Mention memory trade-offs when chunking."
          ]
        }
      }
    }
  ]
}
```

---

## Appendix A — Enumerations

Exact string values (all lowercase except the dialogue enums, which are uppercase):

| Enum | Values | Used in |
|------|--------|---------|
| `SeniorityLevel` | `intern`, `junior`, `mid`, `senior`, `staff`, `lead`, `principal` | `cv_analysis.seniority_signal`, `jd_requirements.seniority_level`, `state.seniority` |
| `SkillCategory` | `framework`, `concept`, `tool`, `language`, `domain` | skills, requirements |
| `SkillDepth` | `mentioned`, `hands_on`, `expert_signal` | `SkillEvidence.depth` |
| `MatchStatus` | `matched`, `partial`, `gap` | `RequirementMatch.status` |
| `MatchEvidenceKind` | `explicit`, `specialization`, `prereq_implied`, `broader_implied`, `generalization`, `associated`, `duration`, `text_fallback`, `none` | `provenance.kind` |
| `ResolutionMethod` | `lexical`, `lexical_substring`, `embedding`, `unresolved` | `provenance.resolution_method` |
| `TopicSource` | `partial_requirement`, `gap_requirement`, `claimed_only`, `seniority`, `domain_focus` | focus topics, `focus_sources` |
| `ScreeningOutcome` | `proceed`, `reject`, `unassessable` | `screening.outcome` |
| `FollowUpType` | `ADDITIONAL_FACTS`, `CLARIFICATION`, `MODIFICATION_OF_CONDITIONS`, `CORRECTION` | `follow_ups[].follow_up_type` |
| `Action` | `MOVE_TO_NEXT_QUESTION`, `ASK_FOLLOW_UP` | Internal (drives the follow-up policy). Not in any response. |
| `CriterionFeedback.status` | `available`, `unavailable` | Internal / archived report only. Omitted from the `/finalize` response. |

---

## Appendix B — Integration notes


- **In the response, all five scores share one shape.** `evaluation.scores.{criterion}` is always `{"score": float}` (0–5) for `correctness`, `completeness`, `clarity`, `coherence` and `depth` alike — parse them with a single branch. The claim-based vs rubric distinction (the `reasoning` text and `details[]` claim assessments) exists only in the **archived** report on disk.
- **`/finalize` takes `state`, not a hand-built transcript.** The AI scores every answer itself during `/turn` and generates all feedback at `/finalize`. Callers must **not** try to produce `evaluation` or `feedback` — doing so requires the ground truth, the rubrics and the LLM, which are internal to this service. Send `{"state": <the state from the last turn>}` — it is the only accepted input. A hand-built `transcript` is **rejected with `422`**; the service will not build a report from scores it did not compute itself.
- **Never show `state` to the candidate.** It embeds ground truth and per-criterion scores. `/turn` responses are already sanitised — forward those fields, not the envelope.
