#!/usr/bin/env bash
set -euo pipefail

# Idempotent Ubuntu 24.04 LTS bootstrap for the Rai Community Compute Coordinator VPS (ADR 0010).
#
# Usage (as root):
#   sudo COORD_DOMAIN="coord.yourdomain.ro" \
#        TS_AUTHKEY_COORD="tskey-auth-..." \
#        bash deploy/compute/provision-vps.sh
#
# Optional environment overrides:
#   RAI_REPO_URL      (default: https://github.com/pax-k/rai.git)
#   RAI_REPO_BRANCH   (default: main)
#   RAI_INSTALL_DIR   (default: /opt/rai)
#   RAI_DATA_DIR      (default: /var/lib/rai-coordinator)
#   HF_WRITE_TOKEN    (optional; can also be added later to /opt/rai/deploy/compute/.env)
#   HF_READ_TOKEN     (optional; scoped read-only token for rai-llm bucket pulls)
#   ENABLE_MLFLOW     (default: false; set true to also start MLflow on tailscale0:5000)

if [[ "${EUID}" -ne 0 ]]; then
  echo "error: run this script as root (e.g. sudo bash $0)" >&2
  exit 1
fi

COORD_DOMAIN="${COORD_DOMAIN:-localhost}"
RAI_REPO_URL="${RAI_REPO_URL:-https://github.com/pax-k/rai.git}"
RAI_REPO_BRANCH="${RAI_REPO_BRANCH:-main}"
RAI_INSTALL_DIR="${RAI_INSTALL_DIR:-/opt/rai}"
RAI_DATA_DIR="${RAI_DATA_DIR:-/var/lib/rai-coordinator}"
ENABLE_MLFLOW="${ENABLE_MLFLOW:-false}"

echo "==> [1/7] Installing base system packages & hardening tools"
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y --no-install-recommends \
  ca-certificates \
  curl \
  fail2ban \
  git \
  gnupg \
  jq \
  openssl \
  ufw \
  unattended-upgrades

echo "==> [2/7] Installing Docker Engine & Compose plugin (if absent)"
if ! command -v docker >/dev/null 2>&1; then
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  chmod a+r /etc/apt/keyrings/docker.asc
  . /etc/os-release
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
    > /etc/apt/sources.list.d/docker.list
  apt-get update -y
  apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
fi
systemctl enable --now docker

echo "==> [3/7] Installing & connecting Tailscale (tag:rai-coord)"
if ! command -v tailscale >/dev/null 2>&1; then
  curl -fsSL https://tailscale.com/install.sh | sh
fi
systemctl enable --now tailscaled

if [[ -n "${TS_AUTHKEY_COORD:-}" ]]; then
  tailscale up \
    --authkey="${TS_AUTHKEY_COORD}" \
    --advertise-tags=tag:rai-coord \
    --hostname="rai-coord" \
    --accept-routes=false
else
  echo "note: TS_AUTHKEY_COORD not set; skipping 'tailscale up' (run manually if not already joined)"
fi

TAILSCALE_IP="$(tailscale ip -4 2>/dev/null | head -n 1 || true)"
if [[ -z "${TAILSCALE_IP}" ]]; then
  TAILSCALE_IP="127.0.0.1"
  echo "warning: Tailscale IPv4 unavailable; defaulting RAI_TAILSCALE_IP=127.0.0.1 until joined"
else
  echo "Tailscale coordinator IP: ${TAILSCALE_IP}"
fi

echo "==> [4/7] Configuring UFW firewall (public: 22/80/443; tailscale0: Lighthouse 29510-29599, Grafana 3000)"
ufw default deny incoming
ufw default allow outgoing
ufw limit 22/tcp comment "SSH rate-limited"
ufw allow 80/tcp comment "Caddy HTTP ACME challenge"
ufw allow 443/tcp comment "Caddy HTTPS coordinator API"
ufw allow in on tailscale0 to any port 29510:29599 proto tcp comment "torchft Lighthouse"
ufw allow in on tailscale0 to any port 3000 proto tcp comment "Grafana over Tailscale"
if [[ "${ENABLE_MLFLOW}" == "true" ]]; then
  ufw allow in on tailscale0 to any port 5000 proto tcp comment "MLflow over Tailscale"
fi
ufw --force enable
systemctl enable --now fail2ban

echo "==> [5/7] Checking out Rai repository and creating persistent data directory"
mkdir -p "${RAI_DATA_DIR}/artifacts" "${RAI_DATA_DIR}/mlflow"
chmod 750 "${RAI_DATA_DIR}"

if [[ -d "${RAI_INSTALL_DIR}/.git" ]]; then
  git -C "${RAI_INSTALL_DIR}" fetch origin "${RAI_REPO_BRANCH}"
  git -C "${RAI_INSTALL_DIR}" checkout "${RAI_REPO_BRANCH}"
  git -C "${RAI_INSTALL_DIR}" pull --ff-only origin "${RAI_REPO_BRANCH}"
else
  git clone --branch "${RAI_REPO_BRANCH}" "${RAI_REPO_URL}" "${RAI_INSTALL_DIR}"
fi

ENV_FILE="${RAI_INSTALL_DIR}/deploy/compute/.env"
if [[ ! -f "${ENV_FILE}" ]]; then
  ADMIN_TOKEN="rai_adm_$(openssl rand -hex 24)"
  GRAFANA_ADMIN_PASSWORD="$(openssl rand -hex 16)"
  if [[ "${COORD_DOMAIN}" == "localhost" ]]; then
    PUBLIC_URL="http://localhost"
  else
    PUBLIC_URL="https://${COORD_DOMAIN}"
  fi
  cat > "${ENV_FILE}" <<EOF
COORD_DOMAIN=${COORD_DOMAIN}
RAI_PUBLIC_URL=${PUBLIC_URL}
RAI_TAILSCALE_IP=${TAILSCALE_IP}
RAI_ADMIN_TOKEN=${ADMIN_TOKEN}
RAI_WORKER_IMAGE=ghcr.io/rai-llm/rai-worker:latest
RAI_STREAMS_BUCKET=${RAI_STREAMS_BUCKET:-rai-llm/rai-streams}
HF_WRITE_TOKEN=${HF_WRITE_TOKEN:-}
HF_READ_TOKEN=${HF_READ_TOKEN:-}
RAI_AUTO_SYNC_HF=false
RAI_HEARTBEAT_TTL=90
RAI_LIGHTHOUSE_PORT_START=29510
RAI_LIGHTHOUSE_PORT_END=29599
GRAFANA_ADMIN_USER=admin
GRAFANA_ADMIN_PASSWORD=${GRAFANA_ADMIN_PASSWORD}
EOF
  chmod 600 "${ENV_FILE}"
  echo "Generated ${ENV_FILE} with a fresh RAI_ADMIN_TOKEN."
else
  # Refresh Tailscale IP if it changed while preserving existing secrets.
  sed -i "s|^RAI_TAILSCALE_IP=.*|RAI_TAILSCALE_IP=${TAILSCALE_IP}|" "${ENV_FILE}"
  chmod 600 "${ENV_FILE}"
  echo "Preserved existing ${ENV_FILE} (updated RAI_TAILSCALE_IP=${TAILSCALE_IP})."
fi

echo "==> [6/7] Installing systemd unit /etc/systemd/system/rai-coordinator.service"
COMPOSE_PROFILES=""
if [[ "${ENABLE_MLFLOW}" == "true" ]]; then
  COMPOSE_PROFILES="--profile mlflow"
fi

cat > /etc/systemd/system/rai-coordinator.service <<EOF
[Unit]
Description=Rai Community Compute Coordinator (FastAPI + Caddy + torchft Lighthouse)
Requires=docker.service tailscaled.service
After=docker.service tailscaled.service network-online.target

[Service]
Type=oneshot
RemainAfterExit=yes
WorkingDirectory=${RAI_INSTALL_DIR}/deploy/compute
ExecStart=/usr/bin/docker compose -f docker-compose.coordinator.yml --env-file .env ${COMPOSE_PROFILES} up -d --build
ExecStop=/usr/bin/docker compose -f docker-compose.coordinator.yml --env-file .env ${COMPOSE_PROFILES} down
TimeoutStartSec=300

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now rai-coordinator.service

echo "==> [7/7] Running post-provision verification"
for _ in $(seq 1 20); do
  if curl -fsS http://127.0.0.1:8788/healthz >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

curl -fsS http://127.0.0.1:8788/healthz
echo ""
echo "=================================================================="
echo "Rai Community Compute Coordinator is live!"
echo "  Config file : ${ENV_FILE}"
echo "  Tailscale IP: ${TAILSCALE_IP}"
echo "  Next steps  :"
echo "    1. Add HF_WRITE_TOKEN and HF_READ_TOKEN to ${ENV_FILE} and run:"
echo "       sudo systemctl restart rai-coordinator"
echo "    2. Copy RAI_ADMIN_TOKEN to your laptop and run:"
echo "       uv run python compute/ctl.py volunteer add <name>"
echo "=================================================================="
