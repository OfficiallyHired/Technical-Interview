# syntax=docker/dockerfile:1
# =====================================================================
#  Debian Slim (glibc) base. Required because the app depends on torch (CPU)
#  + sentence-transformers at REQUEST time and uses Embedded Weaviate --
#  all of which ship glibc-only binaries/wheels and do NOT run on Alpine/musl.
# =====================================================================

# --------------------------- Builder stage ---------------------------
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

# Toolchain for building any native wheels (glibc)
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc g++ make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy dependency manifests first so the (slow) dependency layer is cached
# and only rebuilds when pyproject.toml / uv.lock change.
COPY pyproject.toml uv.lock ./

# Build the isolated production venv (deps only; project runs from source).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# --------------------------- Runtime stage ---------------------------
FROM python:3.12-slim AS runtime

# Dedicated non-root system user + group (Debian). UID/GID pinned to 10001 so
# mounted named volumes can be chown-ed deterministically (see scripts/seed_volumes.sh).
RUN groupadd -r -g 10001 appuser && useradd -r -u 10001 -g appuser appuser

# --no-install-project means the app is NOT installed into the venv, so both
# src/ (api, core, ...) and the repo root (the `logs` namespace package) must
# be importable via PYTHONPATH. HF_HOME points the SentenceTransformer/HF cache at
# an appuser-writable path under a persistent volume (default ~/.cache is unwritable
# for this system user).
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/src:/app" \
    HF_HOME="/app/.cache/huggingface" \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app

# Pre-built virtual environment from the builder stage
COPY --from=builder /app/.venv /app/.venv

# Operational code only. src/ carries knowledge/data (ontologies + node
# embeddings); logs/ carries logger.py (a source module, not just output).
COPY src/ ./src/
COPY logs/ ./logs/

# App writes rotating logs under /app/logs; give the whole tree to appuser.
RUN chown -R appuser:appuser /app

USER appuser
EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
