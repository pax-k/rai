# Rai Inference Infrastructure Runbook

Production-ready, open-source serving stacks for Rai (`Qwen3ForCausalLM`), starting with
**`rai-llm/rai-150m-base`** and scaling unchanged to 500M, 1B, 3B, and 8B. See
[ADR 0009](../docs/adr/0009-inference-infrastructure.md) and
[docs/inference-infrastructure.md](../docs/inference-infrastructure.md) for architecture, KV-cache
sizing, gateway comparisons, and operational lessons.

## 1. Local Mock & Contract Verification (No GPU, Offline)

```bash
pnpm -r typecheck && pnpm -r build && pnpm -r test
```

## 2. Export Multi-Target Artifacts (`rai-150m-base`)

Produces verified `server_safetensors` (`bf16`), `edge_gguf` (`q8_0` + `q4_k_m` + Ollama `Modelfile`),
and `browser_onnx` (`q4` MatMulNBits):

```bash
# Dry run (offline check)
uv run python export/run.py configs/export/150m-base.yaml --dry-run

# Real export (pin --revision to a commit SHA for production releases)
uv run python export/run.py configs/export/150m-base.yaml --revision <commit-sha>
uv run python export/verify.py outputs/export/rai-150m-base
```

## 3. Serve on CPU (`llama.cpp` `llama-server`)

Ideal for local Docker testing or a low-cost CPU VPS for `rai-150m-base`:

```bash
cp deploy/.env.example deploy/.env
# Edit deploy/.env: set RAI_API_KEYS, UPSTREAM_API_KEY, GGUF_DIR, GGUF_FILE
docker compose -f deploy/docker-compose.cpu.yml --env-file deploy/.env up -d
```

## 4. Serve on GPU (`vLLM`)

Recommended production path (scales identically from 150M on T4/L4 to 8B on L40S/H100):

```bash
cp deploy/.env.example deploy/.env
# Edit deploy/.env: set DOMAIN, RAI_API_KEYS, UPSTREAM_API_KEY, MODEL_ID, MODEL_REVISION
docker compose -f deploy/docker-compose.vllm.yml --env-file deploy/.env up -d
```

Verify the live stack:

```bash
curl -s http://localhost/healthz
curl -s http://localhost/v1/models -H "Authorization: Bearer <RAI_API_KEY>"
curl -s http://localhost/v1/completions \
  -H "Authorization: Bearer <RAI_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"model":"rai-150m-base","prompt":"România este un stat situat în sud-estul Europei Centrale,","max_tokens":80,"temperature":0.5,"top_p":0.85,"repeat_penalty":1.18}'
```

> **Notes for local CPU (`llama-server`) & Open WebUI:**
> - `deploy/docker-compose.cpu.yml` sets `--ctx-size 16384 --parallel 4` (giving each slot the full **4,096-token** context) and `--cache-type-k q8_0 --cache-type-v q8_0` (2× KV RAM efficiency).
> - `@rai-llm/api` automatically strips `tools` / `tool_choice` for models without `"tools"` in `capabilities`, preventing Open WebUI's built-in tool schemas from overflowing a 4k context window.
> - `rai-150m-base` is a pretrained base model (no ChatML SFT yet): use `/v1/completions` with properly cased Romanian + diacritics for best quality, or run `posttrain/` SFT to produce `rai-150m-instruct` for Open WebUI chat.

## 5. Enable Observability & Team Playground

Combine `deploy/docker-compose.observability.yml` with either `cpu` or `vllm`:

| Service | Local URL | Notes |
|---|---|---|
| **API Gateway** (via Caddy) | `http://localhost/v1/*` | Bearer auth via `RAI_API_KEYS`; `/metrics` blocked (`403`) publicly |
| **Grafana** | `http://127.0.0.1:3000` | Pre-provisioned **Rai Inference Overview** dashboard (TTFT, KV %, prefix hit %, queue) |
| **Prometheus** | `http://127.0.0.1:9090` | Scrapes `api:8787/metrics`, `vllm:8000/metrics`, `llama-server:8000/metrics` |
| **Open WebUI** (`--profile playground`) | `http://127.0.0.1:3001` | Pre-wired to `http://api:8787/v1` |
| **Langfuse** (`--profile langfuse`) | `http://127.0.0.1:3002` | Self-hosted chat traces & user feedback |

```bash
# Prometheus (127.0.0.1:9090) + Grafana (127.0.0.1:3000, pre-provisioned Rai dashboard)
docker compose -f deploy/docker-compose.vllm.yml -f deploy/docker-compose.observability.yml \
  --env-file deploy/.env --profile gpu up -d

# Add Open WebUI playground (127.0.0.1:3001) and/or self-hosted Langfuse (127.0.0.1:3002)
docker compose -f deploy/docker-compose.vllm.yml -f deploy/docker-compose.observability.yml \
  --env-file deploy/.env --profile playground --profile langfuse up -d
```

## 6. Load Testing & Benchmarks

```bash
# Gateway HTTP load test (requires k6)
BASE_URL=http://localhost API_KEY=<RAI_API_KEY> MODEL_ID=rai-150m-base k6 run deploy/bench/k6-gateway.js

# Engine throughput & TTFT sweep (requires vllm or guidellm)
BASE_URL=http://127.0.0.1:8000 MODEL_ID=rai-llm/rai-150m-base ./deploy/bench/run_vllm_bench.sh
```

## 7. Cloud-Agnostic GPU Scaling (SkyPilot)

```bash
# 150M / 500M / 1B on L4/T4/A10G
sky serve up deploy/skypilot/vllm-150m.yaml -n rai-150m --env UPSTREAM_API_KEY=<secret>

# 3B / 8B with autoscaling on L40S / H100 / A100-80GB
sky serve up deploy/skypilot/vllm-scale.yaml -n rai-8b \
  --env MODEL_ID=rai-llm/rai-8b-instruct --env UPSTREAM_API_KEY=<secret>
```
