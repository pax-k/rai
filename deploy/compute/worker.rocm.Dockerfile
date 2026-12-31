# Sandboxed AMD ROCm GPU worker image for vetted Rai community volunteers (ADR 0010).
# Supports both standalone workloads (eval, posttrain, TorchTitan) and pooled
# `torchft` + `torchtitan` DiLoCo pretraining over Tailscale.
FROM rocm/pytorch:rocm6.3.3_ubuntu24.04_py3.12_pytorch_release_2.6.0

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

# Install Rai + compute + eval deps, plus pinned TorchFT and TorchTitan while strictly preserving
# the base ROCm PyTorch wheel (preventing PyPI CUDA torch from overwriting it).
RUN python -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/rocm-constraints.txt \
    && uv pip install --system --no-cache --no-deps . \
    && uv pip install --system --no-cache -c /tmp/rocm-constraints.txt \
      "datatrove[io,processing]>=0.11.0" \
      "huggingface-hub>=2.8.0" \
      "pyarrow>=27.0.0" \
      "pyyaml>=6.0.5" \
      "tokenizers>=0.23.3" \
      "transformers>=5.27.1" \
      "fastapi>=0.115.0" \
      "httpx>=0.28.0" \
      "python-multipart>=0.0.20" \
      "tomli-w>=1.2.0" \
      "lm-eval[hf,ifeval]>=0.4.13" \
    && uv pip install --system --no-cache --no-deps \
      "torchft==${TORCHFT_VERSION}" \
      "torchtitan @ git+https://github.com/pytorch/torchtitan.git@${TORCHTITAN_REF}" \
    && python -c "import torch; assert torch.version.hip is not None, 'ROCm PyTorch was overwritten'" \
    && rm -f /tmp/rocm-constraints.txt

RUN mkdir -p /cache /var/run/tailscale /var/lib/tailscale

VOLUME ["/cache"]
ENTRYPOINT ["/usr/local/bin/rai-worker-entrypoint.sh"]
