# Model Configuration — Allowed Values

**Audience:** Backend (Laravel) integration team
**Scope:** the six optional model-selection form fields on `POST /api/v1/ai_pipeline/process`
**Defaulting:** every field is optional and defaults to `None`. An omitted field falls through
to the server's `Settings()` (the deployed `.env`); a supplied one overrides it for that request
only. The tables below show the `.env` defaults shipped in `.env.example`, not hard-coded values.
**Companion to:** [API_CONTRACT.md](API_CONTRACT.md) §1

This document is the authoritative value list for the six fields the backend may send to take
full control of which models the parsing pipeline uses. Every table below is derived from
source, not from provider marketing pages — see the "Derived from" line under each section.

---

## 0. Read this first — three things that will bite you

**1. These six fields control `/ai_pipeline/process` only.**
`/interview/start`, `/interview/turn`, and `/interview/finalize` never construct a `Settings`
object. Answer evaluation and feedback are hardcoded to `mercury-2`
(`ModelName.INCEPTION_MERCURY_2`) via `Interviewer._feedback_model` and `_eval_model`. Sending
these fields to an interview endpoint does nothing. Changing the interview models today
requires a code change, not a request field.

> Derived from: [interview.py](../src/api/routes/interview.py) (no `Settings` import),
> [orchestrator.py:64](../src/dialogue/orchestrator.py#L64)

**2. Bad values do not return `4xx`. They fail into your webhook.**
None of the six fields has a pydantic validator. `Settings(llm_provider="banana")` constructs
happily. `/process` returns `200 {"status":"processing"}`, then the background task fails when
it tries to build the model, and you receive:

```json
{ "status": "failed", "error": "UnsupportedProviderError: llm_provider='banana' is not implemented. Supported: ['google_genai', 'openai'] plus 'inception'..." }
```

Validate against §7 **before** you POST, or you will only learn about a typo one webhook later.

> Derived from: [config.py:28-79](../src/core/config.py#L28-L79) (no `field_validator` on these
> fields), [pipeline.py:78](../src/api/routes/pipeline.py#L78) (failure webhook)

**3. `embedding_provider` fails *silently*, unlike `llm_provider`.**
`build_embeddings` special-cases exactly one value — `"openai"`. **Everything else falls through
to Google**, including typos. `embedding_provider="banan"` does not raise; it quietly bills your
Gemini key. There is no "unsupported embedding provider" error anywhere in the codebase.

> Derived from: [embeddings.py:211-218](../src/core/embeddings.py#L211-L218)

---

## 1. `llm_provider`

Three accepted values. Anything else raises `UnsupportedProviderError` at model-build time.

| Value | Routes to | Credential | Base URL field | Notes |
|---|---|---|---|---|
| `inception` | **Auto-detect from `llm_model`** — see §2 | depends on detected route | ignored | Not really "Inception"; it is the string-router escape hatch. Unlocks OpenRouter and Google too. |
| `google_genai` | Gemini API via `ChatGoogleGenerativeAI` | `GEMINI_API_KEY` | ignored | `max_retries=0` — the gateway's own retry loop handles it. |
| `openai` | **Local** OpenAI-compatible server (llama.cpp, vLLM, Ollama) | none — key is hardcoded `"local"` | **`llm_base_url` required** | Cannot reach api.openai.com: the API key is literally the string `local`. |

**`openai` does not mean OpenAI.** It means "an OpenAI-*compatible* HTTP server you host". To
reach real OpenAI models, use `llm_provider=inception` with an OpenRouter model id (§2).

> Derived from: [constants.py:166](../src/core/schemas/constants.py#L166)
> (`SUPPORTED_PROVIDERS = {"google_genai", "openai"}`),
> [llm.py:50-90](../src/core/llm.py#L50-L90) (`_provider_kwargs`, `_build_model`)

---

## 2. `llm_model`

### 2.1 How the value is routed

When `llm_provider` is `google_genai` or `openai`, `llm_model` is passed through verbatim — use
whatever id that provider/server advertises.

When `llm_provider=inception` (the default), the model **string itself** picks the provider, via
`detect_provider()`. Rules are evaluated top to bottom, first match wins:

| # | Pattern | Route | Credential |
|:--:|---|---|---|
| 1 | starts with `inception/` or `mercury` | `inception` | `INCEPTION_API_KEY` |
| 2 | starts with `openrouter/`, **or** contains any of `:free`, `openai/`, `anthropic/`, `deepseek/`, `meta-llama/`, `mistralai/`, `cohere/`, `nvidia/`, `poolside/`, `inclusionai/` | `openrouter` | `OPENROUTER_API_KEY` |
| 3 | starts with `gemini`, `gemma`, `models/gemini`, or `google/` | `google` | `GOOGLE_API_KEY` or `GEMINI_API_KEY` |
| 4 | contains `/` | `openrouter` | `OPENROUTER_API_KEY` |
| 5 | anything else | `inception` | `INCEPTION_API_KEY` |

Rule 5 is a catch-all, so an unrecognised bare string like `"gpt-4o"` is sent to **Inception**,
where it will fail as an unknown model rather than as a config error.

> Derived from: [llm.py:319-342](../src/core/llm.py#L319-L342)

### 2.2 Known model ids

Generated by running `detect_provider()` over every member of the `ModelName` enum.

**Inception** — needs `INCEPTION_API_KEY`

| Model id | Note |
|---|---|
| `mercury-2` | **Default.** The model the whole pipeline is tuned against. |

**Google** — needs `GOOGLE_API_KEY` or `GEMINI_API_KEY`

| Model id |
|---|
| `gemini-1.5-flash` *(also the `vision_llm_model` default)* |
| `gemini-1.5-pro` |
| `gemini-2.0-flash` |
| `gemini-3.1-flash-lite` |
| `gemini-3.5-flash` |
| `gemini-pro` |
| `gemma-4-26b-a4b-it` |
| `gemma-4-31b-it` |
| `google/lyria-3-clip-preview` ⚠️ |
| `google/lyria-3-pro-preview` ⚠️ |

⚠️ These two are named `OPENROUTER_LYRIA_*` in the `ModelName` enum, but `detect_provider`
routes them to **Google** (rule 3 catches `google/` because rule 2 needs a `:free` suffix that
these lack). The enum name is misleading; the routing above is what actually happens. They are
also music/audio models — not chat models — so they are listed for completeness, not for use.

**OpenRouter** — needs `OPENROUTER_API_KEY`

| Model id | Free tier |
|---|:--:|
| `openrouter/free` | ✅ |
| `anthropic/claude-3.5-sonnet` | — |
| `openai/gpt-4o` | — |
| `deepseek/deepseek-r1` | — |
| `openai/gpt-oss-20b:free` | ✅ |
| `google/gemma-4-26b-a4b-it:free` | ✅ |
| `google/gemma-4-31b-it:free` | ✅ |
| `inclusionai/ling-3.0-flash:free` | ✅ |
| `cohere/north-mini-code:free` | ✅ |
| `poolside/laguna-s-2.1:free` | ✅ |
| `poolside/laguna-xs-2.1:free` | ✅ |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | ✅ |
| `nvidia/nemotron-3-super-120b-a12b:free` | ✅ |
| `nvidia/nemotron-3-nano-30b-a3b:free` | ✅ |
| `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | ✅ |
| `nvidia/nemotron-3.5-content-safety:free` | ✅ |
| `nvidia/nemotron-nano-12b-v2-vl:free` | ✅ |
| `nvidia/nemotron-nano-9b-v2:free` | ✅ |

The list is not a whitelist — any OpenRouter id matching rule 2 or 4 is forwarded as-is. The
enum is a convenience catalogue, not an enforcement point.

**Local server** (`llm_provider=openai`) — whatever id your server advertises, e.g.
`qwen2.5-7b-instruct` (the repo's `fallback_llm_model` default).

> Derived from: [evaluation_models.py:9-49](../src/core/schemas/evaluation_models.py#L9-L49)

### 2.3 Structured output is mandatory

Every pipeline call uses `.with_structured_output(...)` and retries on schema violations. A
model that cannot reliably emit conforming JSON will burn `max_retries` and then fail the whole
request. Very small local models are the usual culprit.

> Derived from: [llm.py:137-200](../src/core/llm.py#L137-L200)

---

## 3. `llm_base_url`

| | |
|---|---|
| **Type** | string (URL) or `""` |
| **Default** | `""` |
| **Used when** | `llm_provider=openai` **only** — ignored for `inception` and `google_genai` |
| **Format** | Must include the OpenAI API version path, e.g. `http://127.0.0.1:8080/v1` |
| **Required** | Yes, when `llm_provider=openai`. Empty string + `openai` = connection failure at request time. |

Reference values from the repo's own defaults: `http://127.0.0.1:8080/v1` (chat fallback server).

⚠️ **Container networking:** `127.0.0.1` inside the container is the container itself, not your
host. From Docker use `http://host.docker.internal:8080/v1`, or the compose service name.

⚠️ This same field is reused for vision auto-routing — `build_vision_chat_model` passes
`settings.llm_base_url`, not a vision-specific URL.

> Derived from: [config.py:40-44](../src/core/config.py#L40-L44),
> [llm.py:110-119](../src/core/llm.py#L110-L119)

---

## 4. `embedding_provider`

Only **two** meaningful values, and only one of them is actually branched on.

| Value | Backend built | Credential | Behaviour |
|---|---|---|---|
| `google_genai` | `GoogleEmbeddings`, wrapped in `FallbackEmbeddings` | `GEMINI_API_KEY` | Uses `task_type="SEMANTIC_SIMILARITY"`. Falls back to the local standby server on quota/outage. |
| `openai` | `OpenAILocalEmbeddings` | none (key hardcoded `"local"`) | **`embedding_base_url` required.** No fallback wrapper. |
| *anything else* | `GoogleEmbeddings` | `GEMINI_API_KEY` | ⚠️ **Silently treated as `google_genai`.** No error. |

The Google path is only wrapped in `FallbackEmbeddings` when `embedding_fallback_base_url` is
non-empty (default `http://127.0.0.1:8081/v1`); otherwise the bare backend is returned and a
failure propagates.

**The fallback switch is sticky and deliberate.** The hosted model returns 3072 dimensions and
the local standby 1024 — vectors from the two are meaningless against each other, so the backend
switches wholesale and never mixes. Each keeps its own cache keyed on the model that actually
produced the vector.

> Derived from: [embeddings.py:211-218](../src/core/embeddings.py#L211-L218),
> [embeddings.py:152-170](../src/core/embeddings.py#L152-L170)

---

## 5. `embedding_model`

| | |
|---|---|
| **Type** | string |
| **Default** | `gemini-embedding-001` (3072 dimensions) |
| **Validation** | None. Passed verbatim to the provider. |

| Model id | Provider | Dimensions | Status in this repo |
|---|---|---:|---|
| `gemini-embedding-001` | `google_genai` | 3072 | **Default; the only hosted model exercised.** Thresholds are calibrated for it. |
| `qwen3-embedding` | local (`openai`) | 1024 | The standby's id — also used as the cache slug. |
| any other Gemini embedding id | `google_genai` | varies | Accepted and forwarded, but **not exercised**. Recalibrate before use. |
| whatever your local server advertises | `openai` | varies | Accepted and forwarded. |

### ⚠️ Changing this field silently degrades skill resolution

`resolver_accept_threshold` (`0.62`) and `resolver_margin` (`0.04`) are **properties of the
embedding model, not preferences**. They are tuned for `gemini-embedding-001`. Swapping the
embedding model without recalibrating them produces a resolver that is quietly too permissive or
too strict — alignment keeps returning results, they are just wrong. These two knobs are *not*
exposed as form fields, so a per-request `embedding_model` override cannot compensate for itself.

Treat `embedding_model` as a deployment-level decision, not a per-request one.

Also note the node-vector cache filename embeds the embedding model plus an ontology hash, so a
changed model regenerates the cache rather than silently reusing stale vectors — correct, but it
means the first request after a change pays the full re-embed cost.

> Derived from: [config.py:72-79](../src/core/config.py#L72-L79),
> [config.py:155-176](../src/core/config.py#L155-L176)

---

## 6. `embedding_base_url`

| | |
|---|---|
| **Type** | string (URL) or `""` |
| **Default** | `""` |
| **Used when** | `embedding_provider=openai` **only** |
| **Format** | Include the version path, e.g. `http://127.0.0.1:8081/v1` |
| **Required** | Yes, when `embedding_provider=openai` |

Note this is distinct from `embedding_fallback_base_url` (default `http://127.0.0.1:8081/v1`),
which is the standby used by the **Google** path and is not exposed as a form field. The two
default to the same port in the repo's local stack.

The local embedding client sets `check_embedding_ctx_length=False`, so the server is trusted to
handle its own truncation.

> Derived from: [config.py:76-79](../src/core/config.py#L76-L79),
> [embeddings.py:140-148](../src/core/embeddings.py#L140-L148)

---

## 7. JSON Schema — all collections, one document

Draft 2020-12. Every enumerated collection lives in `$defs`. Use this to validate the form
payload **before** POSTing, since the API itself will not.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://github.com/mnourzureik/technical-interview/docs/model-configuration.schema.json",
  "title": "AI Technical Interview — model selection overrides",
  "description": "Optional multipart/form-data fields on POST /api/v1/ai_pipeline/process. All six are optional; an omitted field falls through to the server's .env configuration rather than a hard-coded default. These fields affect the parsing pipeline only, never the interview endpoints.",
  "type": "object",

  "properties": {
    "llm_provider": {
      "$ref": "#/$defs/LlmProvider",
      "default": null
    },
    "llm_model": {
      "$ref": "#/$defs/LlmModel",
      "default": null
    },
    "llm_base_url": {
      "$ref": "#/$defs/BaseUrl",
      "default": null,
      "description": "Required when llm_provider is 'openai'; ignored otherwise."
    },
    "embedding_provider": {
      "$ref": "#/$defs/EmbeddingProvider",
      "default": null
    },
    "embedding_model": {
      "$ref": "#/$defs/EmbeddingModel",
      "default": null
    },
    "embedding_base_url": {
      "$ref": "#/$defs/BaseUrl",
      "default": null,
      "description": "Required when embedding_provider is 'openai'; ignored otherwise."
    }
  },

  "allOf": [
    {
      "if": {
        "properties": { "llm_provider": { "const": "openai" } },
        "required": ["llm_provider"]
      },
      "then": {
        "required": ["llm_base_url"],
        "properties": { "llm_base_url": { "minLength": 1, "not": { "const": "" } } },
        "$comment": "provider 'openai' targets a self-hosted OpenAI-compatible server; the API key is hardcoded to 'local', so a base URL is the only way to reach it."
      }
    },
    {
      "if": {
        "properties": { "embedding_provider": { "const": "openai" } },
        "required": ["embedding_provider"]
      },
      "then": {
        "required": ["embedding_base_url"],
        "properties": { "embedding_base_url": { "minLength": 1, "not": { "const": "" } } }
      }
    }
  ],

  "$defs": {

    "LlmProvider": {
      "title": "Chat provider",
      "type": "string",
      "enum": ["inception", "google_genai", "openai"],
      "description": "'inception' auto-detects the real provider from llm_model. 'openai' means a self-hosted OpenAI-compatible server, NOT api.openai.com.",
      "x-enumDescriptions": {
        "inception": "String-router escape hatch: detect_provider(llm_model) picks inception | google | openrouter.",
        "google_genai": "Gemini API via ChatGoogleGenerativeAI. Needs GEMINI_API_KEY.",
        "openai": "Local llama.cpp / vLLM / Ollama at llm_base_url. API key hardcoded 'local'."
      }
    },

    "EmbeddingProvider": {
      "title": "Embedding provider",
      "type": "string",
      "enum": ["google_genai", "openai"],
      "description": "Only 'openai' is branched on in build_embeddings; every other value (including typos) silently falls through to Google. This enum is therefore stricter than the runtime, on purpose.",
      "x-enumDescriptions": {
        "google_genai": "Gemini embeddings, task_type=SEMANTIC_SIMILARITY, wrapped in a sticky local-standby fallback.",
        "openai": "Local OpenAI-compatible embedding server at embedding_base_url. No fallback wrapper."
      }
    },

    "BaseUrl": {
      "title": "OpenAI-compatible server base URL",
      "type": "string",
      "anyOf": [
        { "const": "", "description": "Unset." },
        { "format": "uri", "pattern": "^https?://[^\\s]+/v[0-9]+/?$" }
      ],
      "examples": ["", "http://127.0.0.1:8080/v1", "http://host.docker.internal:8081/v1"],
      "$comment": "Must include the API version path. Inside a container 127.0.0.1 is the container itself — use host.docker.internal or the compose service name."
    },

    "LlmModel": {
      "title": "Chat model id",
      "type": "string",
      "minLength": 1,
      "description": "Not a whitelist. Under llm_provider=inception the string is routed by pattern (see InceptionRoutingRules); under google_genai/openai it is forwarded verbatim.",
      "anyOf": [
        { "$ref": "#/$defs/InceptionModels" },
        { "$ref": "#/$defs/GoogleChatModels" },
        { "$ref": "#/$defs/OpenRouterModels" },
        { "type": "string", "minLength": 1, "description": "Any id advertised by a local server, e.g. qwen2.5-7b-instruct." }
      ]
    },

    "InceptionModels": {
      "title": "Routes to Inception (INCEPTION_API_KEY)",
      "type": "string",
      "enum": ["mercury-2"],
      "$comment": "Also matches any id starting with 'inception/' or 'mercury'. mercury-2 is the model the pipeline is tuned against."
    },

    "GoogleChatModels": {
      "title": "Routes to Google (GOOGLE_API_KEY or GEMINI_API_KEY)",
      "type": "string",
      "enum": [
        "gemini-1.5-flash",
        "gemini-1.5-pro",
        "gemini-2.0-flash",
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash",
        "gemini-pro",
        "gemma-4-26b-a4b-it",
        "gemma-4-31b-it",
        "google/lyria-3-clip-preview",
        "google/lyria-3-pro-preview"
      ],
      "$comment": "The two google/lyria-* ids are named OPENROUTER_* in the ModelName enum but detect_provider sends them to Google; they are also audio models, not chat models. gemini-1.5-flash is the vision_llm_model default."
    },

    "OpenRouterModels": {
      "title": "Routes to OpenRouter (OPENROUTER_API_KEY)",
      "type": "string",
      "enum": [
        "openrouter/free",
        "anthropic/claude-3.5-sonnet",
        "openai/gpt-4o",
        "deepseek/deepseek-r1",
        "openai/gpt-oss-20b:free",
        "google/gemma-4-26b-a4b-it:free",
        "google/gemma-4-31b-it:free",
        "inclusionai/ling-3.0-flash:free",
        "cohere/north-mini-code:free",
        "poolside/laguna-s-2.1:free",
        "poolside/laguna-xs-2.1:free",
        "nvidia/nemotron-3-ultra-550b-a55b:free",
        "nvidia/nemotron-3-super-120b-a12b:free",
        "nvidia/nemotron-3-nano-30b-a3b:free",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        "nvidia/nemotron-3.5-content-safety:free",
        "nvidia/nemotron-nano-12b-v2-vl:free",
        "nvidia/nemotron-nano-9b-v2:free"
      ],
      "$comment": "Convenience catalogue from the ModelName enum, not an enforcement point — any id matching the OpenRouter routing patterns is forwarded as-is."
    },

    "EmbeddingModel": {
      "title": "Embedding model id",
      "type": "string",
      "minLength": 1,
      "anyOf": [
        {
          "const": "gemini-embedding-001",
          "title": "Gemini, 3072 dimensions — default and the only calibrated option"
        },
        {
          "const": "qwen3-embedding",
          "title": "Local standby, 1024 dimensions"
        },
        {
          "type": "string",
          "minLength": 1,
          "title": "Any other provider/server id — accepted, forwarded, uncalibrated"
        }
      ],
      "$comment": "resolver_accept_threshold (0.62) and resolver_margin (0.04) are calibrated for gemini-embedding-001 and are NOT exposed as form fields. Changing this value without recalibrating them degrades skill resolution silently."
    },

    "InceptionRoutingRules": {
      "title": "detect_provider() — evaluated top to bottom, first match wins",
      "description": "Reference only; not a validation constraint. Applies when llm_provider='inception'.",
      "type": "array",
      "items": { "type": "object" },
      "const": [
        { "rule": 1, "match": "starts with 'inception/' or 'mercury'", "route": "inception",  "credential": "INCEPTION_API_KEY" },
        { "rule": 2, "match": "starts with 'openrouter/' OR contains ':free' | 'openai/' | 'anthropic/' | 'deepseek/' | 'meta-llama/' | 'mistralai/' | 'cohere/' | 'nvidia/' | 'poolside/' | 'inclusionai/'", "route": "openrouter", "credential": "OPENROUTER_API_KEY" },
        { "rule": 3, "match": "starts with 'gemini' | 'gemma' | 'models/gemini' | 'google/'", "route": "google", "credential": "GOOGLE_API_KEY or GEMINI_API_KEY" },
        { "rule": 4, "match": "contains '/'", "route": "openrouter", "credential": "OPENROUTER_API_KEY" },
        { "rule": 5, "match": "anything else (catch-all)", "route": "inception", "credential": "INCEPTION_API_KEY" }
      ]
    },

    "Credentials": {
      "title": "Container environment variables, by resolved route",
      "description": "Supplied via docker-compose env_file, NOT per request. The backend cannot swap keys per call.",
      "type": "object",
      "const": {
        "inception": "INCEPTION_API_KEY (required; no fallback)",
        "google": "GOOGLE_API_KEY or GEMINI_API_KEY (GOOGLE_API_KEY wins if both set)",
        "openrouter": "OPENROUTER_API_KEY",
        "openai_local": "none — the key is hardcoded to the string 'local'"
      }
    }
  },

  "examples": [
    {
      "$comment": "Default stack — hosted Inception chat + hosted Gemini embeddings.",
      "llm_provider": "inception",
      "llm_model": "mercury-2",
      "llm_base_url": "",
      "embedding_provider": "google_genai",
      "embedding_model": "gemini-embedding-001",
      "embedding_base_url": ""
    },
    {
      "$comment": "Fully local / air-gapped — no hosted calls, no API keys.",
      "llm_provider": "openai",
      "llm_model": "qwen2.5-7b-instruct",
      "llm_base_url": "http://host.docker.internal:8080/v1",
      "embedding_provider": "openai",
      "embedding_model": "qwen3-embedding",
      "embedding_base_url": "http://host.docker.internal:8081/v1"
    },
    {
      "$comment": "All-Google.",
      "llm_provider": "google_genai",
      "llm_model": "gemini-2.0-flash",
      "llm_base_url": "",
      "embedding_provider": "google_genai",
      "embedding_model": "gemini-embedding-001",
      "embedding_base_url": ""
    },
    {
      "$comment": "OpenRouter chat via the inception string-router, hosted embeddings.",
      "llm_provider": "inception",
      "llm_model": "anthropic/claude-3.5-sonnet",
      "llm_base_url": "",
      "embedding_provider": "google_genai",
      "embedding_model": "gemini-embedding-001",
      "embedding_base_url": ""
    },
    {
      "$comment": "Local chat, hosted embeddings — the usual cost-control mix.",
      "llm_provider": "openai",
      "llm_model": "qwen2.5-7b-instruct",
      "llm_base_url": "http://host.docker.internal:8080/v1",
      "embedding_provider": "google_genai",
      "embedding_model": "gemini-embedding-001",
      "embedding_base_url": ""
    }
  ]
}
```

---

## 8. Preset combinations

The five entries in `examples` above, summarised:

| Preset | `llm_provider` / `llm_model` | `embedding_provider` / `embedding_model` | Keys needed |
|---|---|---|---|
| **Default** | `inception` / `mercury-2` | `google_genai` / `gemini-embedding-001` | `INCEPTION_API_KEY`, `GEMINI_API_KEY` |
| **Fully local** | `openai` / your server's id | `openai` / your server's id | none |
| **All-Google** | `google_genai` / `gemini-2.0-flash` | `google_genai` / `gemini-embedding-001` | `GEMINI_API_KEY` |
| **OpenRouter chat** | `inception` / `anthropic/claude-3.5-sonnet` | `google_genai` / `gemini-embedding-001` | `OPENROUTER_API_KEY`, `GEMINI_API_KEY` |
| **Local chat + hosted embeddings** | `openai` / your server's id | `google_genai` / `gemini-embedding-001` | `GEMINI_API_KEY` |

Only the **Default** preset is calibrated end to end. The others work, but the resolver
thresholds were tuned against `gemini-embedding-001` (§5).

---

## 9. Credentials are deployment-level, not per-request

The six form fields choose *which* model. They cannot supply *credentials*. API keys are read
from the container environment (`env_file: .env` in `docker-compose.yml`) and `Settings` is
cached process-wide via `@lru_cache(maxsize=1)`.

| Env var | Needed when | Fallback if missing |
|---|---|---|
| `INCEPTION_API_KEY` | any route resolving to `inception` | none — raises `ValueError` |
| `GEMINI_API_KEY` | `llm_provider=google_genai`, or any Google embedding path | none |
| `GOOGLE_API_KEY` | Google route via `resolve_llm` | falls back to `GEMINI_API_KEY` |
| `OPENROUTER_API_KEY` | any route resolving to `openrouter` | an embedded default key |

Consequence: a request selecting a provider whose key is absent still returns
`200 {"status":"processing"}`, then fails into the webhook. Keep the deployed key set and the
values the backend is allowed to send in sync.

> Derived from: [config.py:297-299](../src/core/config.py#L297-L299),
> [llm.py:294-316](../src/core/llm.py#L294-L316)
