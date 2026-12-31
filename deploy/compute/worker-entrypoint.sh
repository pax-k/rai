#!/usr/bin/env bash
set -euo pipefail

# Container entrypoint for vetted Rai community GPU workers (ADR 0010).
# Brings up Tailscale inside the container (when TS_AUTHKEY is provided) and launches compute/worker.py.

if [[ -z "${RAI_COORDINATOR:-}" ]]; then
  echo "error: RAI_COORDINATOR is required (e.g. https://coord.yourdomain.ro)" >&2
  exit 2
fi

if [[ -z "${RAI_WORKER_TOKEN:-}" ]]; then
  echo "error: RAI_WORKER_TOKEN is required" >&2
  exit 2
fi

TAILSCALED_PID=""
cleanup() {
  if [[ -n "${TAILSCALED_PID}" ]]; then
    kill "${TAILSCALED_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if [[ -n "${TS_AUTHKEY:-}" ]]; then
  TUN_ARGS=()
  if [[ ! -c /dev/net/tun ]]; then
    echo "warning: /dev/net/tun not present; starting tailscaled in userspace-networking mode." >&2
    echo "warning: TorchFT DiLoCo / Gloo over tailscale0 requires a real TUN device (--cap-add=NET_ADMIN --device=/dev/net/tun) and will NOT work in userspace-networking mode." >&2
    TUN_ARGS+=(--tun=userspace-networking)
  else
    TUN_ARGS+=(--tun=tailscale0)
  fi

  tailscaled \
    --state=/var/lib/tailscale/tailscaled.state \
    --socket=/var/run/tailscale/tailscaled.sock \
    "${TUN_ARGS[@]}" >/tmp/tailscaled.log 2>&1 &
  TAILSCALED_PID=$!

  for _ in $(seq 1 30); do
    if [[ -S /var/run/tailscale/tailscaled.sock ]]; then
      break
    fi
    sleep 0.5
  done

  TS_HOSTNAME="${RAI_WORKER_HOSTNAME:-rai-worker-$(hostname -s)}"
  tailscale --socket=/var/run/tailscale/tailscaled.sock up \
    --authkey="${TS_AUTHKEY}" \
    --hostname="${TS_HOSTNAME}" \
    --accept-routes=false \
    --ssh=false
  unset TS_AUTHKEY

  TS_IP="$(tailscale --socket=/var/run/tailscale/tailscaled.sock ip -4 | head -n 1 || true)"
  if [[ -n "${TS_IP}" ]]; then
    export RAI_TAILSCALE_IP="${TS_IP}"
    echo "Tailscale connected: ${TS_HOSTNAME} (${RAI_TAILSCALE_IP})"
  fi
else
  unset TS_AUTHKEY
  echo "note: TS_AUTHKEY not set; starting worker in standalone-only mode (no Tailscale mesh)"
fi

export PYTHONPATH="/app:${PYTHONPATH:-}"
# Pass RAI_WORKER_TOKEN strictly via environment (popped immediately by compute/worker.py), never via argv.
exec python /app/compute/worker.py \
  --coordinator "${RAI_COORDINATOR}" \
  --cache-dir "${RAI_CACHE_DIR:-/cache}" \
  "$@"
