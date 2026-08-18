# Model Versions — Experiment Reproducibility

All models and packages used in the benchmarking experiment, pinned for reproducibility.

## LLM Judge Models

| Model | Version / Identifier | Provider | Notes |
|-------|---------------------|----------|-------|
| `mercury-2` | via Inception API (`sk_0a32...`) | Inception AI | Production judge (A0, A1, B0) |
| `qwen2.5:7b` | Ollama digest `845dbda0ea48` (Q4_K_M, 4.7GB) | Local (Ollama at `localhost:11434`) | A2 G-Eval, A3 self-consistency, A4 cross-model |

## Task-Specific Models

| Model | HuggingFace ID | Local Path | Size | Purpose |
|-------|---------------|------------|------|---------|
| NLI Cross-Encoder | `cross-encoder/nli-deberta-v3-base` | `D:\models\nli-deberta-v3-base` | ~737MB (safetensors) | B1 claim verification |
| Question Generation | `valhalla/t5-base-qg-hl` | `D:\models\t5-base-qg-hl` | ~891MB | B2 question generation |
| Extractive QA | `deepset/roberta-base-squad2` | `D:\models\roberta-base-squad2` | ~496MB | B2 question answering |
| BERTScore backbone | `deepset/roberta-base-squad2` | `D:\models\roberta-base-squad2` | ~496MB | B3 token-level similarity |

## Python Packages

| Package | Version | Purpose |
|---------|---------|---------|
| `bert-score` | 0.3.13 | B3 BERTScore computation |
| `rouge-score` | 0.1.2 | B4 ROUGE-L computation |
| `sentence-transformers` | 5.5.1 (venv: 5.7.0) | CrossEncoder for B1 NLI |
| `transformers` | 4.57.6 (venv) | QG/QA pipelines for B2 |
| `torch` | 2.13.0+cpu (venv) | Backend for all local models |
| `langchain` | >=1.3.13 | LLM chain orchestration |
| `langchain-openai` | >=0.1.0 | Ollama OpenAI-compatible client |
| `pandas` | (installed) | Analysis and logging |
| `pyyaml` | >=6.0.3 | Config file parsing |

## Environment

| Item | Value |
|------|-------|
| Python | 3.12 |
| OS | Windows |
| GPU | None (CPU-only inference for local models) |
| Ollama endpoint | `http://localhost:11434` |
| Inception API | `https://api.inceptionlabs.ai/v1` |
| OpenRouter API | `https://openrouter.ai/api/v1` |
