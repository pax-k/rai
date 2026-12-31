#!/usr/bin/env bash
set -euo pipefail

# One-command onboarding helper for vetted Rai community GPU volunteers (ADR 0010).
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/pax-k/rai/main/deploy/compute/join.sh | \
#     TS_AUTHKEY="tskey-auth-..." \
#     RAI_WORKER_TOKEN="rai_w_..." \
#     RAI_COORDINATOR="https://coord.yourdomain.ro" \
#     bash

IMAGE="${RAI_WORKER_IMAGE:-ghcr.io/rai-llm/rai-worker:latest}"
CONTAINER_NAME="${RAI_WORKER_CONTAINER:-rai-worker}"
CACHE_VOLUME="${RAI_CACHE_VOLUME:-rai-cache}"
SHM_SIZE="${RAI_SHM_SIZE:-16g}"

if [[ -z "${RAI_COORDINATOR:-}" ]]; then
  echo "error: set RAI_COORDINATOR (e.g. https://coord.yourdomain.ro)" >&2
  exit 2
fi
if [[ -z "${RAI_WORKER_TOKEN:-}" ]]; then
  echo "error: set RAI_WORKER_TOKEN (provided by the Rai operator)" >&2
  exit 2
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "error: Docker is not installed. Install Docker Engine first: https://docs.docker.com/engine/install/" >&2
  exit 1
fi

GPU_FLAGS=()
if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -qi nvidia || command -v nvidia-smi >/dev/null 2>&1; then
  GPU_FLAGS+=(--gpus all)
else
  echo "warning: NVIDIA GPU runtime not detected; starting container without --gpus all"
fi

TUN_FLAGS=()
if [[ -c /dev/net/tun ]]; then
  TUN_FLAGS+=(--cap-add=NET_ADMIN --device=/dev/net/tun)
fi

echo "==> Pulling ${IMAGE}"
docker pull "${IMAGE}"

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "==> Replacing existing container ${CONTAINER_NAME}"
  docker rm -f "${CONTAINER_NAME}" >/dev/null
fi

docker volume create "${CACHE_VOLUME}" >/dev/null

echo "==> Starting ${CONTAINER_NAME} (coordinator: ${RAI_COORDINATOR})"
docker run -d \
  --name "${CONTAINER_NAME}" \
  --restart unless-stopped \
  --ipc=host \
  --shm-size="${SHM_SIZE}" \
  "${GPU_FLAGS[@]}" \
  "${TUN_FLAGS[@]}" \
  -v "${CACHE_VOLUME}:/cache" \
  -e TS_AUTHKEY="${TS_AUTHKEY:-}" \
  -e RAI_WORKER_TOKEN="${RAI_WORKER_TOKEN}" \
  -e RAI_COORDINATOR="${RAI_COORDINATOR}" \
  -e RAI_GPU_TIER="${RAI_GPU_TIER:-default}" \
  "${IMAGE}"

echo ""
echo "Rai community worker started!"
echo "  Logs  : docker logs -f ${CONTAINER_NAME}"
echo "  Stop  : docker rm -f ${CONTAINER_NAME}"
