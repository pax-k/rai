# ADR 0009: Inference infrastructure and multi-target serving

Status: proposed (30 December 2026)

## Context

Rai exports converted Hugging Face checkpoints as standard `Qwen3ForCausalLM` weights (GQA, RoPE,
RMSNorm, QK-norm, SwiGLU, tied embeddings on prototype rungs, 4k context, `bpe-96k-ro70` tokenizer,
and canonical ChatML template in `src/rai/chat_template.jinja`).

To serve models starting from `rai-llm/rai-150m-base` (~240M total / ~142M non-embedding params,
~480 MB bf16 weights, 24 KB/token KV cache) and scale through 500M, 1B, 3B and 8B without rewriting
application or client code, we need a reproducible, vendor-neutral, open-source inference stack.

## Decision

1. **Protocol-first serving boundary:** All clients (`@rai-llm/sdk`, `packages/demo-ui`, official
   OpenAI JS/Python SDKs, Open WebUI) talk exclusively to the portable OpenAI-compatible gateway in
   `packages/api/`. The gateway talks to private upstream engines over standard OpenAI HTTP/SSE.
2. **Interchangeable open-source inference engines:**
   - **GPU production path:** **vLLM** (Apache 2.0) — PagedAttention, continuous batching, prefix
     caching, Prometheus `/metrics`, native `Qwen3ForCausalLM` support from 150M to 8B+.
   - **CPU / edge / local dev path:** **`llama.cpp` (`llama-server`)** (MIT) — GGUF (`Q8_0`,
     `Q4_K_M`, `Q6_K`) serving on modest CPU hardware and local developer machines.
   - **In-browser path:** **Transformers.js + ONNX Runtime Web** (`q4` MatMulNBits ONNX; never
     `QInt8` on tied-embedding models).
3. **Hardened gateway & private engine network:**
   - Upstream inference engines bind to a private network only (`UPSTREAM_API_KEY` required) and are
     never exposed directly to the public internet.
   - `packages/api` enforces API-key authentication (supporting plaintext or `sha256:`-hashed keys),
     sliding-window rate limiting (`memory` for single instance, **Valkey** for multi-replica),
     upstream connect/TTFT timeouts, client-disconnect `AbortSignal` propagation, concurrent-stream
     backpressure, SSE `model` alias rewriting, stripping `tools`/`tool_choice` for models that do
     not declare `"tools"` capability, and Prometheus `/metrics`.
   - **Caddy** (Apache 2.0) terminates automatic TLS in front of `packages/api` and blocks public
     access to `/metrics`.
4. **KV-cache strategy:**
   - Enable PagedAttention + `--enable-prefix-caching` on vLLM (with configurable `KV_CACHE_DTYPE`
     supporting `auto` bf16 and `fp8` for 2× capacity on Ada/Hopper GPUs) and `q8_0` KV cache
     (`--cache-type-k q8_0 --cache-type-v q8_0`) with `--ctx-size = 4096 × parallel` on `llama-server`.
   - Defer external KV offloading (**LMCache**) and multi-replica prefix-aware routing (**vLLM
     Production Stack**) until 3B–8B long-context or ≥2-replica scale.
5. **Multi-target export pipeline (`export/run.py`):**
   - One declarative YAML profile (`configs/export/*.yaml`) produces verified `server_safetensors`,
     `edge_gguf` (plus Ollama `Modelfile`, automatically mapping Rai's custom `bpe-96k-ro70`
     pre-tokenizer hash to `qwen2` in `convert_hf_to_gguf.py`), and `browser_onnx` artifacts (with
     an explicit guard rejecting `QInt8` on tied-embedding models) with SHA-256 manifests and
     automated Romanian diacritic / stop-token / format-header checks (`export/verify.py`).
6. **Observability, benchmarking, gateway alternatives, and cloud-agnostic scaling:**
   - **Prometheus + Grafana** scrape both `packages/api/metrics` and `vllm`/`llama-server` metrics
     (tracking TTFT, KV-cache %, prefix-cache hit rate, queue depth, preemptions) plus optional
     NVIDIA DCGM Exporter. Optional self-hosted **Langfuse** captures chat traces and user feedback.
   - **k6** and **`vllm bench serve` / GuideLLM** validate latency/throughput SLOs before launch.
   - **SkyPilot** (Apache 2.0) defines cloud-agnostic GPU deployment and autoscaling specs.
   - Keep `@rai-llm/api` (Apache 2.0) for 150M–1B; if self-serve virtual keys/budgets are later
     required, prefer **Bifrost** (Apache 2.0, Go) or **LiteLLM** (MIT) over AGPLv3+`ee/` gateways
     such as `theopenco/llmgateway` (see [docs/inference-infrastructure.md](../inference-infrastructure.md)).
7. **Secrets & provenance:** No API keys, tokens, or private eval sets are committed; all credentials
   are injected via `*_env` references and `deploy/.env` (ignored by git). Production model refs pin
   explicit revisions rather than floating branches.

## Consequences

- Zero vendor lock-in: the exact same gateway, SDK, demos, and Compose/SkyPilot manifests move
  between local laptops, single GPU VMs, European clouds, and multi-replica clusters.
- The 150M prototype validates every production path (completions, metrics, abort propagation,
  rate limiting, export verification) months before 1B/3B/8B compute is spent.
- Base checkpoints (`rai-150m-base`) declare `capabilities: [completions]` until SFT checkpoints
  (`rai-150m-instruct`) enable `capabilities: [chat, completions]`.
