# syntax=docker/dockerfile:1

# =====================================================================
#  Debian (glibc), not Alpine -- verified against the indexes this project
#  actually resolves from, not assumed:
#
#    torch          PyPI + download.pytorch.org/whl/cpu publish ONLY
#                   manylinux_2_28 wheels. Zero musllinux. (~719 MB built
#                   from source on musl, if it builds at all.)
#    scikit-learn   No musllinux wheels. Hard dependency of
#                   sentence-transformers, so it cannot be dropped.
#
#  Everything else in the lock (numpy, scipy, tokenizers, safetensors,
#  lxml, grpcio, pymupdf) does ship musllinux_1_2_x86_64, and embedded
#  Weaviate's binary is statically linked Go, so those are not the
#  blockers -- torch and scikit-learn are. Re-audit with
#  scripts/audit_musl_wheels.py before revisiting Alpine.
# =====================================================================

# --------------------------- Builder stage ---------------------------
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

# UV_HTTP_TIMEOUT: the default 30s is measured per-request and torch alone is a
# ~200 MB wheel, so a merely slow link (CI runner, home uplink) fails the build
# with a misleading "network timeout" rather than just taking longer.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_HTTP_TIMEOUT=180

WORKDIR /app

# Manifests first, so the slow resolve+download layer is cached and reruns
# only when pyproject.toml / uv.lock actually change.
COPY pyproject.toml uv.lock ./

# Deps only -- the app runs from source via PYTHONPATH, it is never installed.
# No gcc/g++/make is installed on purpose: every locked dependency ships a
# manylinux wheel, so the toolchain was pure build-time weight.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# torch ships its C++ headers and gtest suite so callers can compile
# extensions against it. Python-side inference imports neither. ~145 MB.
RUN rm -rf /app/.venv/lib/python3.12/site-packages/torch/include \
           /app/.venv/lib/python3.12/site-packages/torch/test

# --------------------------- Assets stage ----------------------------
# Everything the container would otherwise fetch from the internet on its FIRST
# REQUEST is downloaded here instead, so the published image is self-contained
# and a cold start needs no network at all.
FROM builder AS assets

# The venv built above is not on PATH in this stage; put it there so the bake
# script runs against the same torch / sentence-transformers the runtime uses.
ENV PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/opt/hf \
    HF_HUB_DISABLE_TELEMETRY=1

# Which encoder specs to bake. Must cover the model_spec recorded in the ACTIVE
# Weaviate generation manifest: the query vector has to come from the same model
# the index was built with, and EmbeddingModelSpec.fingerprint enforces it.
# Active generation today is snowflake-native (768d).
# Pass "snowflake-native qwen-native" to bake both (~+1.2 GB).
ARG MODEL_SPECS="snowflake-native"
ARG WEAVIATE_VERSION=1.38.3

# Standalone module (stdlib imports only), copied flat so this expensive layer
# does not rebuild whenever unrelated application code changes.
COPY src/core/model_specs.py /tmp/model_specs.py

# Mirrors LocalEmbeddingProvider._load_sentence_transformer exactly, so the
# weights AND the trust_remote_code modules land in the cache under the same
# keys the runtime looks them up by.
RUN python <<'PYTHON'
import os, sys
sys.path.insert(0, "/tmp")
import torch
from model_specs import get_model_spec
from sentence_transformers import SentenceTransformer

for key in os.environ["MODEL_SPECS"].split():
    spec = get_model_spec(key)
    print(f"baking {spec.key} -> {spec.model_id}@{spec.revision}", flush=True)
    SentenceTransformer(
        spec.model_id,
        revision=spec.revision,
        trust_remote_code=spec.trust_remote_code,
        device="cpu",
        model_kwargs={"torch_dtype": torch.float32},
        config_kwargs=dict(spec.config_overrides),
    )
PYTHON

# Embedded Weaviate's server binary. The client derives the filename purely from
# the version tag -- weaviate-<tag>-<sha256(tag)>, see embedded.py:132-138 -- so
# pre-placing it under that exact name makes the runtime skip its download.
RUN python <<'PYTHON'
import hashlib, os, tarfile, urllib.request
from pathlib import Path

tag = "v" + os.environ["WEAVIATE_VERSION"]
out = Path("/opt/weaviate/bin")
out.mkdir(parents=True, exist_ok=True)
url = (
    "https://github.com/weaviate/weaviate/releases/download/"
    f"{tag}/weaviate-{tag}-Linux-amd64.tar.gz"
)
print(f"downloading {url}", flush=True)
archive = out / "weaviate.tgz"
urllib.request.urlretrieve(url, archive)
with tarfile.open(archive) as handle:
    handle.extract("weaviate", path=out)
archive.unlink()
target = out / f"weaviate-{tag}-{hashlib.sha256(tag.encode()).hexdigest()}"
(out / "weaviate").rename(target)
target.chmod(0o755)
print("baked", target, flush=True)
PYTHON

# --------------------------- Runtime stage ---------------------------
# Pinned to bookworm to match the builder. A floating python:3.12-slim can
# roll forward to a new Debian release, leaving the copied venv pointing at
# an interpreter built against a different glibc.
FROM python:3.12-slim-bookworm AS runtime

# UID/GID pinned so mounted named volumes can be chown-ed deterministically.
RUN groupadd -r -g 10001 appuser && useradd -r -u 10001 -g appuser appuser

# --no-install-project means the app is NOT inside the venv, so both src/ and
# the repo root (for the `logs` namespace package) must be importable.
# HF_HOME points at the baked, image-resident cache -- deliberately NOT under a
# volume, so a mount can never shadow the weights. HF_HUB_OFFLINE=1 turns a
# missing model into an immediate, obvious error instead of a silent multi-
# minute download on the first request.
# RETRIEVAL_WEAVIATE_BINARY_PATH moves the server binary out of /app/.weaviate
# (a volume) to a baked path, keeping immutable assets in the image and mutable
# state in the volume. APP_LOG_DIR does the mirror image of that: it moves log
# OUTPUT out of /app/logs, which is a source package, so the log volume mounts
# over a directory that contains nothing the image needs to ship.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/src:/app" \
    HF_HOME="/opt/hf" \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    RETRIEVAL_WEAVIATE_BINARY_PATH="/opt/weaviate/bin" \
    APP_LOG_DIR="/app/data/logs"

WORKDIR /app

# --chown on COPY, never a trailing `RUN chown -R /app`: a recursive chown
# over the 1.2 GB venv rewrites every file into a second layer and very
# nearly doubles the final image.
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv

# Baked assets: encoder weights (~1.2 GB) + the embedded Weaviate binary
# (~155 MB). These are what previously made the first request hit the network.
COPY --from=assets --chown=appuser:appuser /opt/hf /opt/hf
COPY --from=assets --chown=appuser:appuser /opt/weaviate /opt/weaviate

# Operational code only. src/ carries knowledge/data (ontologies + node
# embeddings); logs/ carries logger.py, a source module and not just output.
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser logs/ ./logs/

# Offline harnesses, unreachable from api.main. They enter the build context
# because the seeder stage below needs them, so the pruning has to happen
# here -- and here is also the only place it belongs, since "what the serving
# image does not ship" is a property of this stage, not of the context.
#   retrieval/__main__.py         indexing / benchmark / bootstrap CLI
#   retrieval/evaluation          benchmark suite, imported only by __main__
#   retrieval/indexing/indexer.py index-time writer
# NOTE: retrieval/indexing/loader.py must STAY -- retrieval/database/
# collections.py imports it at module level on the request path.
RUN rm -rf ./src/retrieval/__main__.py \
           ./src/retrieval/evaluation \
           ./src/retrieval/indexing/indexer.py

# Paths written at request time: rotating logs (logs/logger.py), final reports
# (api/routes/interview.py), and embedded Weaviate's data dir. Pre-created so
# the container still runs correctly when no volume is mounted over them.
RUN mkdir -p /app/data/logs /app/data/reports/final_reports /app/.weaviate/data \
    && chown -R appuser:appuser /app/data /app/.weaviate

USER appuser
EXPOSE 8000

# slim has no curl or wget, but the venv's python is already on PATH.
# /openapi.json is always served by FastAPI, so this needs no app route.
# start-period covers the torch + transformers import on cold start.
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/openapi.json', timeout=5)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]


# ---------------------------- Seeder stage ---------------------------
# One-shot companion to the runtime image, NOT a fatter version of it. A fresh
# deployment gets an empty weaviate-data volume, and the serving image cannot
# fill it: the indexing CLI and the corpus are deliberately absent from it.
# This stage adds back exactly those two things and nothing else, so the image
# that stays running in production carries none of it.
#
# The layers below the seam are shared with `runtime`, so the extra cost on
# disk is the corpus (~15 MB) plus a few hundred KB of tooling -- not a second
# copy of the venv or the baked encoder weights.
#
# Deliberately NOT added: src/question_bank and src/parsing/approaches. They
# are offline research tooling that reaches for scikit-learn and rapidfuzz,
# neither of which is a runtime dependency, and seeding never imports them.
FROM runtime AS seeder

USER root
COPY --chown=appuser:appuser src/retrieval/__main__.py ./src/retrieval/__main__.py
COPY --chown=appuser:appuser src/retrieval/evaluation ./src/retrieval/evaluation
COPY --chown=appuser:appuser \
     src/retrieval/indexing/indexer.py ./src/retrieval/indexing/indexer.py
# JSON form: the directory name contains a space, which the shell form splits.
COPY --chown=appuser:appuser ["data/AI_QA_DS/AI_QA/Ready DS", "/app/data/AI_QA_DS/AI_QA/Ready DS"]
USER appuser

# The inherited healthcheck probes an HTTP server this container never starts,
# which would report a perfectly healthy seeding run as unhealthy.
HEALTHCHECK NONE

# Compose overrides this to chain seed-claims; the default keeps a bare
# `docker run` on the seeder image doing the useful thing.
CMD ["python", "-m", "retrieval", "bootstrap", "--model", "snowflake-native"]
