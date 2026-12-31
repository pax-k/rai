# Sandboxed GPU worker image for vetted Rai community volunteers (ADR 0010).
# Supports both standalone workloads (eval, posttrain, nanotron, TorchTitan) and pooled
# `torchft` + `torchtitan` DiLoCo pretraining over Tailscale.
FROM pytorch/pytorch:2.7.0-cuda12.6-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    RAI_CACHE_DIR=/cache \
    GLOO_SOCKET_IFNAME=tailscale0 \
    NCCL_SOCKET_IFNAME=lo

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      git \
      gnupg \
      iproute2 \
      iptables \
      jq \
    && curl -fsSL https://pkgs.tailscale.com/stable/ubuntu/noble.noarmor.gpg \
         -o /usr/share/keyrings/tailscale-archive-keyring.gpg \
    && curl -fsSL https://pkgs.tailscale.com/stable/ubuntu/noble.tailscale-keyring.list \
         -o /etc/apt/sources.list.d/tailscale.list \
    && apt-get update && apt-get install -y --no-install-recommends tailscale \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
COPY configs ./configs
COPY compute ./compute
COPY eval ./eval
COPY train ./train
COPY posttrain ./posttrain
COPY tools ./tools
COPY tokenizer ./tokenizer
COPY deploy/compute/worker-entrypoint.sh /usr/local/bin/rai-worker-entrypoint.sh

RUN chmod +x /usr/local/bin/rai-worker-entrypoint.sh

ARG TORCHFT_VERSION=0.1.0
ARG TORCHTITAN_REF=v0.1.0

# Install Rai + compute + eval deps, plus pinned TorchFT and TorchTitan.
RUN uv pip install --system --no-cache \
      . \
      "fastapi>=0.115.0" \
      "httpx>=0.28.0" \
      "python-multipart>=0.0.20" \
      "tomli-w>=1.2.0" \
      "lm-eval[hf,ifeval]>=0.4.13" \
      "torchft==${TORCHFT_VERSION}" \
      "torchtitan @ git+https://github.com/pytorch/torchtitan.git@${TORCHTITAN_REF}"

RUN mkdir -p /cache /var/run/tailscale /var/lib/tailscale

VOLUME ["/cache"]
ENTRYPOINT ["/usr/local/bin/rai-worker-entrypoint.sh"]
