# Slim CPU image for the Rai Community Compute Coordinator + torchft Lighthouse (ADR 0010).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
COPY configs ./configs
COPY compute ./compute
COPY tools/sync_hub.py ./tools/sync_hub.py

# Install Rai compute coordinator deps + lightweight torchft Lighthouse CLI + hf CLI.
RUN uv pip install --system --no-cache \
      . \
      "fastapi>=0.115.0" \
      "uvicorn[standard]>=0.32.0" \
      "httpx>=0.28.0" \
      "python-multipart>=0.0.20" \
      "tomli-w>=1.2.0" \
      "torchft"

RUN mkdir -p /data/artifacts

EXPOSE 8788
CMD ["python", "compute/coordinator.py", "--host", "127.0.0.1", "--port", "8788"]
