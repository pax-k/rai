#!/usr/bin/env bash
set -euo pipefail

# One-command onboarding helper for vetted Rai community GPU volunteers (ADR 0010).
# Supports both NVIDIA/CUDA and AMD/ROCm, plus optional resource & schedule limits.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/pax-k/rai/main/deploy/compute/join.sh | \
#     TS_AUTHKEY="tskey-auth-..." \
#     RAI_WORKER_TOKEN="rai_w_..." \
#     RAI_COORDINATOR="https://coord.yourdomain.ro" \
#     bash
#
# Optional resource & schedule controls:
#   RAI_BACKEND            auto | cuda | rocm (default: auto)
#   RAI_GPU_DEVICES        NVIDIA device selector, e.g. "all" or "device=0" (default: all)
#   RAI_MAX_RAM            Docker memory cap, e.g. "32g" (default: unset)
#   RAI_MAX_CPUS           Docker CPU cap, e.g. "8" (default: unset)
#   RAI_SHM_SIZE           Shared memory size (default: 16g)
#   RAI_ACTIVE_HOURS       UTC-only window when worker may claim jobs, e.g. "23:00-07:00"
#   RAI_MAX_JOB_SECONDS    Hard timeout per job in seconds, e.g. "14400" (4h)
#   RAI_VERIFY_ATTESTATION Set "true" to verify GitHub Artifact Attestation via `gh` before run

BACKEND="${RAI_BACKEND:-auto}"
CONTAINER_NAME="${RAI_WORKER_CONTAINER:-rai-worker}"
CACHE_VOLUME="${RAI_CACHE_VOLUME:-rai-cache}"
SHM_SIZE="${RAI_SHM_SIZE:-16g}"
GPU_DEVICES="${RAI_GPU_DEVICES:-all}"
VERIFY_ATTESTATION="${RAI_VERIFY_ATTESTATION:-false}"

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

if [[ "${BACKEND}" == "auto" ]]; then
  if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -qi nvidia || command -v nvidia-smi >/dev/null 2>&1; then
    BACKEND="cuda"
  elif [[ -e /dev/kfd ]] || command -v rocm-smi >/dev/null 2>&1; then
    BACKEND="rocm"
  else
    BACKEND="cpu"
  fi
fi

GPU_FLAGS=()
if [[ "${BACKEND}" == "cuda" ]]; then
  IMAGE="${RAI_WORKER_IMAGE:-ghcr.io/rai-llm/rai-worker:latest}"
  GPU_FLAGS+=(--gpus "${GPU_DEVICES}")
elif [[ "${BACKEND}" == "rocm" ]]; then
  IMAGE="${RAI_WORKER_IMAGE:-ghcr.io/rai-llm/rai-worker-rocm:latest}"
  GPU_FLAGS+=(--device=/dev/kfd --device=/dev/dri --group-add video --group-add render --security-opt seccomp=unconfined)
else
  IMAGE="${RAI_WORKER_IMAGE:-ghcr.io/rai-llm/rai-worker:latest}"
  echo "warning: no NVIDIA CUDA or AMD ROCm runtime detected; starting container in CPU-only mode"
fi

LIMIT_FLAGS=()
if [[ -n "${RAI_MAX_RAM:-}" ]]; then
  LIMIT_FLAGS+=(--memory "${RAI_MAX_RAM}")
fi
if [[ -n "${RAI_MAX_CPUS:-}" ]]; then
  LIMIT_FLAGS+=(--cpus "${RAI_MAX_CPUS}")
fi

TUN_FLAGS=()
if [[ -c /dev/net/tun ]]; then
  TUN_FLAGS+=(--cap-add=NET_ADMIN --device=/dev/net/tun)
fi

if [[ "${VERIFY_ATTESTATION}" == "true" ]]; then
  if ! command -v gh >/dev/null 2>&1; then
    echo "error: RAI_VERIFY_ATTESTATION=true requires GitHub CLI ('gh')" >&2
    exit 1
  fi
  echo "==> Verifying GitHub Artifact Attestation for ${IMAGE}"
  gh attestation verify "oci://${IMAGE}" --owner pax-k
fi

echo "==> Pulling ${IMAGE} (backend=${BACKEND})"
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
  --shm-size="${SHM_SIZE}" \
  "${GPU_FLAGS[@]}" \
  "${LIMIT_FLAGS[@]}" \
  "${TUN_FLAGS[@]}" \
  -v "${CACHE_VOLUME}:/cache" \
  -e TS_AUTHKEY="${TS_AUTHKEY:-}" \
  -e RAI_WORKER_TOKEN="${RAI_WORKER_TOKEN}" \
  -e RAI_COORDINATOR="${RAI_COORDINATOR}" \
  -e RAI_GPU_TIER="${RAI_GPU_TIER:-default}" \
  -e RAI_ACTIVE_HOURS="${RAI_ACTIVE_HOURS:-}" \
  -e RAI_MAX_JOB_SECONDS="${RAI_MAX_JOB_SECONDS:-}" \
  "${IMAGE}"

echo ""
echo "Rai community worker started! (backend=${BACKEND})"
echo "  Logs  : docker logs -f ${CONTAINER_NAME}"
echo "  Stop  : docker rm -f ${CONTAINER_NAME}"
