# Inference Infrastructure, KV Cache & Gateway Guide

Reference guide for serving Rai models (`Qwen3ForCausalLM`, `bpe-96k-ro70`) from **`rai-llm/rai-150m-base`** through 500M, 1B, 3B, and 8B. Formal architectural decisions live in [ADR 0009](adr/0009-inference-infrastructure.md); step-by-step launch commands live in [deploy/README.md](../deploy/README.md).

---

## 1. End-to-End Serving Architecture

```mermaid
flowchart LR
    U["Clients / @rai-llm/sdk / Demo UI / Open WebUI"] -->|"HTTPS"| C["Caddy<br/>(TLS + blocks public /metrics)"]
    C -->|"HTTP"| API["@rai-llm/api<br/>(Auth, Valkey RL, Caps, Tool Strip, SSE, /metrics)"]
    API <-->|"Lua Sliding Window"| VK["Valkey 8<br/>(internal network)"]
    API -->|"Private Net + UPSTREAM_API_KEY"| ENG["vLLM (GPU) or llama-server (CPU)<br/>(internal network only)"]
    ENG --- VOL[("Persistent Volume<br/>HF / GGUF Weights")]
    PROM["Prometheus"] -.->|"scrape /metrics"| API
    PROM -.->|"scrape /metrics"| ENG
    PROM --> GRAF["Grafana<br/>(TTFT, TPOT, KV%, Prefix Hit%, Queue)"]
    API -.->|"async trace (optional)"| LF["Langfuse<br/>(Traces & Feedback)"]
```

- **Protocol boundary:** All clients speak standard OpenAI HTTP/SSE to `@rai-llm/api` (`packages/api/`). The gateway is Web-Standard `Request`/`Response` and swaps between local `llama-server`, single-GPU `vLLM`, and multi-replica clusters by changing YAML config only.
- **Network isolation:** `vllm` / `llama-server` and `valkey` attach exclusively to Docker's `internal: true` network (never publicly reachable). `caddy` terminates TLS on `edge` and returns `403` on public `/metrics`. Local observability UIs (`grafana`, `prometheus`, `open-webui`, `langfuse`) attach to both `internal` (to scrape/query) and `edge` (to publish `127.0.0.1` ports).

---

## 2. KV-Cache Sizing Across the Model Ladder

All Rai shapes in [src/rai/model_shapes.py](../src/rai/model_shapes.py) use GQA with `head_dim = 128` and `context = 4096`:

$$\text{KV per token (bf16)} = 2 \times \text{depth} \times n_{\text{kv\_heads}} \times 128 \times 2\text{ B}$$

| Model | Depth / KV heads | Weights (bf16) | KV / token (bf16) | Full 4k req (bf16) | Full 4k req (FP8/Q8 KV) | Est. concurrent 4k reqs |
|---|---:|---:|---:|---:|---:|---|
| **`150m`** | 12 / 4 | ~0.48 GB | **24 KB** | **96 MB** | 48 MB | ~190 on 1× L4 (24 GB) |
| **`500m`** | 20 / 4 | ~1.3 GB | **40 KB** | **160 MB** | 80 MB | ~110 on 1× L4 (24 GB) |
| **`1b`** | 22 / 8 | ~2.4 GB | **88 KB** | **352 MB** | 176 MB | ~50 on 1× L4 (24 GB) |
| **`3b-deep`** | 36 / 4 | ~6.0 GB | **72 KB** | **288 MB** | 144 MB | ~115 on 1× L40S (48 GB) |
| **`3b-balanced`** | 28 / 8 | ~6.2 GB | **112 KB** | **448 MB** | 224 MB | ~75 on 1× L40S (48 GB) |
| **`8b`** | 32 / 8 | ~15.5 GB | **128 KB** | **512 MB** | 256 MB | ~48 on 1× L40S / ~100 on H100 |

> **Architecture takeaway:** `3b-deep` (`n_kv_heads = 4`, SmolLM3-3B style) uses **36% less KV cache** per request than `3b-balanced` (`n_kv_heads = 8`).

### KV-Cache Optimization Ladder (When to Enable Each)

1. **Prompt-prefix discipline (always on):** Keep static Romanian system prompts and tool definitions at the very start of `messages` (never prepend timestamps or request IDs, which bust prefix caching). vLLM runs with `--enable-prefix-caching`; Grafana tracks `vllm:gpu_prefix_cache_hit_rate` and `vllm:gpu_cache_usage_perc`.
2. **Quantized KV cache (2× capacity):**
   - **CPU (`llama-server`):** `--cache-type-k q8_0 --cache-type-v q8_0` (enabled by default in `deploy/docker-compose.cpu.yml`).
   - **GPU (`vLLM`):** Set `KV_CACHE_DTYPE=fp8` in `deploy/.env` or `deploy/skypilot/vllm-scale.yaml` on Ada/Hopper GPUs (L4, L40S, H100) once Romanian eval/diacritic parity is checked.
3. **Tiered KV offloading (3B–8B / long-context YaRN 16k–32k+):** Add **[LMCache](https://github.com/LMCache/LMCache)** *(Apache 2.0, native vLLM connector)* or **[Mooncake](https://github.com/kvcache-ai/Mooncake)** *(Apache 2.0)* to spill cold KV blocks from GPU VRAM to host RAM/NVMe for multi-turn chat and shared Romanian legal/institutional RAG documents.
4. **Prefix-aware multi-replica routing (≥2 GPU replicas):** Standard round-robin destroys prefix cache hit rates across replicas. Put **[vLLM Production Stack](https://github.com/vllm-project/production-stack)** *(Apache 2.0)* or **Envoy AI Gateway** behind `@rai-llm/api` so follow-up turns route to the GPU holding their KV blocks.

---

## 3. Open-Source Ecosystem & AI Gateway Comparison

We evaluated external open-source LLM gateways against keeping our own `@rai-llm/api`:

| Project | Language | License | Strengths | Fit for Rai |
|---|---|---|---|---|
| **`@rai-llm/api`** *(this repo)* | TypeScript | **Apache 2.0** | Zero bloat, Web-Standard portable, already wired to Valkey + Prometheus + Caddy + `@rai-llm/sdk` | **Default for 150M → 1B** and single-cluster deploys |
| **[Bifrost](https://github.com/maximhq/bifrost)** *(Maxim)* | Go | **Apache 2.0** (core) | Sub-millisecond overhead (~11µs–1–2ms p50), virtual keys, budgets, semantic cache, MCP | **Best future upgrade** if Rai launches a multi-tenant public developer API with billing/budgets |
| **[LiteLLM Proxy](https://github.com/BerriAI/litellm)** | Python | **MIT** (core) | Largest provider ecosystem, built-in admin UI for virtual keys & team budgets | Good if a turnkey admin UI matters more than raw Go throughput |
| **[LLMGateway](https://github.com/theopenco/llmgateway)** | TypeScript | **AGPLv3** + `ee/` | OpenRouter-style multi-provider UI + OpenAI/Anthropic endpoints | **Not recommended for Rai:** AGPLv3 copyleft + proprietary `ee/` paywall for billing/teams/retention |
| **[Portkey Gateway](https://github.com/Portkey-AI/gateway)** | TypeScript | **MIT** (core) | Guardrails, caching, fallbacks | Heavier enterprise features tied to commercial control plane |
| **[Envoy AI Gateway](https://github.com/envoyproxy/ai-gateway)** | Go / C++ | **Apache 2.0** | Native Kubernetes Gateway API / Envoy mesh | Best if Rai standardizes on Kubernetes + Envoy |
| **[vLLM Production Stack](https://github.com/vllm-project/production-stack)** | Python / K8s | **Apache 2.0** | KV-cache / prefix-aware routing + LMCache across vLLM replicas | **Complementary layer** *behind* `@rai-llm/api` at ≥2 GPUs |
| *TensorZero* | Rust | Apache 2.0 | Gateway + feedback/experimentation | **Archived mid-2026** — avoid for new deployments |

---

## 4. Operational Lessons Verified Live on `rai-llm/rai-150m-base`

Running the full containerized stack live against `rai-llm/rai-150m-base` (`487 MB` bf16 → `247 MB` `Q8_0` GGUF, 134 tensors) surfaced five concrete operational rules that are now baked into the codebase:

1. **GGUF pre-tokenizer mapping (`src/rai/export/builders.py`):**
   - `llama.cpp`'s `convert_hf_to_gguf.py` raises `NotImplementedError` on Rai's custom `bpe-96k-ro70` pre-tokenizer hash (`d55302ec03a34663f3e0b289df155d4f4037b9096e44fdc1a0367464e6e2233b`).
   - Because `SPLIT_PATTERN` in [src/rai/tokenization.py](../src/rai/tokenization.py) matches `llama.cpp`'s `qwen2` pre-tokenizer (single-digit `\p{N}`, no English contractions), `build_edge_gguf()` automatically wraps `convert_hf_to_gguf.py` with a `qwen2` fallback shim.
2. **`llama-server` per-slot context sizing (`deploy/docker-compose.cpu.yml`):**
   - In `llama-server`, `--ctx-size` is split across `--parallel` slots (`--ctx-size 4096 --parallel 8` only gives 512 tokens/slot!). Always size `--ctx-size = 4096 × parallel` (e.g. `--ctx-size 16384 --parallel 4` → `n_ctx_slot = 4096`, ~192 MB total `Q8_0` KV cache).
3. **Stripping unsupported `tools` schemas (`packages/api/src/gateway.ts`):**
   - Modern chat UIs like Open WebUI (`:main`) automatically inject ~11k tokens of built-in tool schemas into `/v1/chat/completions`, which overflows a 4k-context model. `@rai-llm/api` now treats `"tools"` as an explicit capability (`capabilities: [chat, completions, tools]`) and strips `tools` / `tool_choice` / `parallel_tool_calls` for models that do not declare `"tools"`.
4. **Base vs. Instruct behavior & tuned sampling (`rai-150m-base`):**
   - `rai-150m-base` is a pretrained base model never trained on `<|im_start|>`/`<|im_end|>` ChatML turns. Wrapping prompts in ChatML (as Open WebUI does) causes repetition/topic drift; raw `/v1/completions` with proper Romanian casing + comma-below diacritics and the HF Space defaults (`temperature=0.50`, `top_p=0.85`, `repeat_penalty=1.18`, `max_tokens=80`) produces clean Romanian continuations. Run `posttrain/` SFT to produce `rai-150m-instruct` before enabling production chat.
5. **Container healthchecks & network isolation:**
   - `ghcr.io/ggml-org/llama.cpp:server` includes `curl` (not `wget`), so healthchecks use `curl -sf http://127.0.0.1:8000/health`.
   - Observed CPU-only Docker baseline on `rai-150m-base` (`Q8_0` GGUF): **~88.7 tok/s prefill**, **~16.7 tok/s decode** (native Apple Silicon Metal or L4 GPU is substantially faster).
