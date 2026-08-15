#!/usr/bin/env bash
#
# One-time seeding of the production named volumes for interview-ai-prod.
#
#   weaviate-data  <-  ./.weaviate   (the pre-built 2,425-question index + binary)
#   hf-cache       <-  (empty; downloaded on first run, only ownership is fixed)
#
# Both volumes are created root-owned by Docker; the container runs as the
# non-root appuser (UID/GID 10001, pinned in the Dockerfile), so each volume is
# chown-ed to 10001:10001 or the app cannot write to it.
#
# Run once from the repository root, BEFORE `docker compose up`:
#   ./scripts/seed_volumes.sh
#
set -euo pipefail

APPUSER_UID=10001
APPUSER_GID=10001
WEAVIATE_VOLUME="weaviate-data"
HF_VOLUME="hf-cache"
LOCAL_WEAVIATE_DIR="$(pwd)/.weaviate"

if [ ! -d "${LOCAL_WEAVIATE_DIR}" ]; then
  echo "ERROR: ${LOCAL_WEAVIATE_DIR} not found." >&2
  echo "       Run this from the repo root, on a machine that holds the built index." >&2
  exit 1
fi

echo "==> Creating named volumes (idempotent)"
docker volume create "${WEAVIATE_VOLUME}" >/dev/null
docker volume create "${HF_VOLUME}" >/dev/null

echo "==> Seeding ${WEAVIATE_VOLUME} from ${LOCAL_WEAVIATE_DIR} and fixing ownership"
docker run --rm \
  -v "${WEAVIATE_VOLUME}:/dest" \
  -v "${LOCAL_WEAVIATE_DIR}:/src:ro" \
  busybox sh -c "cp -a /src/. /dest/ && chown -R ${APPUSER_UID}:${APPUSER_GID} /dest"

echo "==> Pre-owning ${HF_VOLUME} (model weights download on first run)"
docker run --rm \
  -v "${HF_VOLUME}:/dest" \
  busybox chown -R "${APPUSER_UID}:${APPUSER_GID}" /dest

echo "==> Done. Both volumes are ready. Launch with: docker compose up -d --build"
