# Public Release & Demo: End-to-End Playbook and Refactor Plan

Status: draft (30 December 2026)  
Branch: `feat/public-release`  
Worktree: `.worktrees/public-release`

This document defines the end-to-end architecture, repository refactor, and phased execution playbook to take Rai from a training/evaluation repository to its first public release and interactive demo:

- Post-training pipeline (SFT and optional DPO, including synthetic data generation and hygiene gates)
- Artifact export and contract verification (server weights, local/edge weights, browser weights)
- Inference serving + portable OpenAI-compatible API gateway
- Zero-dependency TypeScript SDK
- Client-side (in-browser) and server-side interactive demos + standalone developer examples

Everything in this plan is **config-driven and protocol-first**: no model IDs, teacher endpoints, datasets, or hosting providers are hardcoded in source code. A fast preview/demo release and a full production release run the exact same code with different YAML configs.

---

## 1. Design Principles

1. **Additive over `main`:** Do not break or alter existing `data/`, `tokenizer/`, `train/`, `eval/`, or `src/rai/` pipelines. Keep the branch cleanly mergeable back into `main`.
2. **Reuse existing primitives:** Reuse `src/rai/text.py` (NFC, comma-below normalization, CNP masking), `src/rai/manifest.py` (run provenance), `src/rai/chat_template.jinja` (ChatML / tools / reasoning), and `tools/publish.py` (licence & privacy guards per ADR 0007).
3. **Config-driven boundaries:** Models, tokenizers, teacher endpoints, datasets, export quantizations, API model aliases, limits, and demo endpoints all live in declarative configs under `configs/` or runtime environment variables.
4. **Protocol boundaries, not vendor lock-in:**
   - Inference ↔ API gateway communicates over standard OpenAI-compatible HTTP/SSE.
   - API gateway is implemented against Web Standard `Request` / `Response` so it runs identically in Node, Bun, Deno, containers, or edge runtimes.
   - TypeScript SDK uses zero runtime dependencies (`fetch`, `ReadableStream`, `AbortSignal`).
   - Demo UI talks to a minimal `InferenceTransport` interface with pluggable server-side and client-side adapters.
5. **Offline-first testability:** Every stage has a `smoke.yaml` / mock-server test that runs on CPU with no network and no GPU before real compute is spent.
6. **Governance & licence hygiene:** Every dataset and synthetic source declares its licence and provenance in `manifest.json`; private evaluation sets (`eval-fresh`, held-out data), secrets, and raw PII never enter git, client bundles, or public artifacts.

---

## 2. Target Repository Structure (Additive Refactor)

```text
rai/
├── pyproject.toml                  # add optional extras: [posttrain], [export]
├── package.json                    # JS workspace root (packages/*, examples/*)
├── configs/
│   ├── posttrain/
│   │   ├── smoke.yaml              # offline CPU smoke recipe (CI-safe)
│   │   └── <recipe>.yaml           # SFT or DPO recipe configs (preview, full, etc.)
│   ├── export/
│   │   └── <profile>.yaml          # target artifact formats & quantization configs
│   └── serve/
│       └── <env>.yaml              # public model aliases, upstream URLs, limits, auth config
├── src/rai/
│   ├── posttrain/                  # pure library code (unit + Hypothesis tested)
│   │   ├── schema.py               # canonical SFT & DPO JSONL record validation
│   │   ├── config.py               # YAML recipe schema validation
│   │   ├── ingest.py               # format adapters for external datasets & GitHub generators
│   │   ├── generate.py             # resumable OpenAI-compatible SFT/DPO candidate generator
│   │   ├── judge.py                # deterministic quality filters, rubric judge & DPO pairer
│   │   ├── prepare.py              # normalize, PII-mask, dedup, decontam, token-filter, split
│   │   └── train.py                # config-driven SFT/DPO runner & assistant loss masking
│   └── export/                     # pure library code for export & verification
│       ├── config.py               # export profile validation
│       └── verify.py               # template, stop-token, UTF-8/diacritic contract checks
├── posttrain/                      # thin CLI entrypoints (one per stage + orchestrator)
│   ├── ingest.py                   # map external / third-party generator outputs -> canonical JSONL
│   ├── generate.py                 # optional: seed-grounded SFT or multi-sample DPO generation
│   ├── judge.py                    # optional: deterministic filters + rubric/pair builder
│   ├── prepare.py                  # assemble sources + hygiene + gates -> train/val + manifest
│   ├── train.py                    # SFT or DPO runner (LoRA or full) -> HF checkpoint
│   └── pipeline.py                 # single entrypoint to run configured stages end to end
├── export/                         # thin CLI entrypoints
│   ├── run.py                      # produce configured artifacts + checksums + manifest
│   └── verify.py                   # run contract verification on exported artifacts
├── packages/
│   ├── api/                        # portable OpenAI-compatible gateway + contract test suite
│   ├── sdk/                        # zero-dependency TypeScript SDK
│   └── demo-ui/                    # shared chat UI + server-side & client-side adapters
├── examples/
│   ├── openai-compat/              # drop-in usage with standard OpenAI JS/Python clients
│   ├── server/                     # minimal backend + CLI using the TS SDK
│   └── client/                     # minimal standalone in-browser demo
└── tests/
    └── posttrain/                  # offline pytest + Hypothesis property tests
```

### Minimal touchpoints on existing files
- `pyproject.toml`: Add `[project.optional-dependencies]` groups `posttrain` and `export` so base `uv sync` stays lightweight.
- `configs/release/hub.yaml` & `tools/publish.py`: Add artifact/preview entries only when ready to publish, preserving all `private_path_patterns` and licence guards.
- `.gitignore`: Add JS/TS build and dependency ignores (`node_modules/`, `dist/`, `.env.local`, `.worktrees/`).

---

## 3. Architecture & Contracts

```text
                      ┌──────────────────────────────────────────────────┐
                      │  Track A: Model & Artifacts (Python)             │
                      │  base checkpoint -> posttrain/ -> eval/ ->       │
                      │  export/ (server weights + local/browser weights)│
                      └──────────────────────┬───────────────────────────┘
                                             │
                 ┌───────────────────────────┴───────────────────────────┐
                 ▼                                                       ▼
      Server weights (HF)                                   Browser / Edge weights
                 │                                                       │
                 ▼                                                       ▼
    Any OpenAI-compatible engine                             Browser Worker runtime
    (configured via UPSTREAM_URL)                            (configured artifact URL)
                 │                                                       │
                 ▼                                                       │
    packages/api (OpenAI Gateway)                                        │
    - /v1/models, /v1/chat/completions, /v1/completions                  │
    - auth, rate-limits, model aliases, caps, CORS, SSE                  │
                 │                                                       │
        ┌────────┴─────────┐                                             │
        ▼                  ▼                                             │
  Official OpenAI     packages/sdk (TS SDK)                              │
  JS / Python SDKs    (zero-dep Web Fetch + SSE)                         │
                           │                                             │
                           ▼                                             ▼
                    Server-side demo                              Client-side demo
                    (/api/chat -> SDK)                     (packages/demo-ui + Web Worker)
```

### Canonical post-training data contracts
Every data source (synthetic, external, or hand-curated) is converted to one of two strict JSONL schemas:

- **SFT record:**
  ```json
  {
    "id": "string",
    "messages": [
      {"role": "system | user | assistant | tool", "content": "string"}
    ],
    "source": "string",
    "licence": "string",
    "meta": {}
  }
  ```
- **DPO record:**
  ```json
  {
    "id": "string",
    "prompt": [{"role": "system | user", "content": "string"}],
    "chosen": [{"role": "assistant", "content": "string"}],
    "rejected": [{"role": "assistant", "content": "string"}],
    "source": "string",
    "licence": "string",
    "meta": {}
  }
  ```

### Post-training recipe schema (`configs/posttrain/*.yaml`)
```yaml
name: <run-name>
seed: 42
method: sft                     # sft | dpo

model:
  base: <local-path-or-repo-id>
  tokenizer: <local-path-or-repo-id>
  chat_template: src/rai/chat_template.jinja
  max_seq_len: 4096

sources:
  - name: <source-name>
    path: <local-jsonl-or-dataset-ref>
    licence: <declared-licence>
    verified: false             # required true under --strict-release
    weight: 1.0
    repeat: 1

prepare:
  decontam_paths: []            # e.g. eval/decontam/*.jsonl
  val_ratio: 0.02
  drop_over_max_len: true

train:
  tuning: lora                  # lora | full
  merge_adapter: true           # always emit a standard merged HF checkpoint
  epochs: 2
  learning_rate: 2.0e-5
  batch_size: 32
  lora: { r: 32, alpha: 64, dropout: 0.05 }

output_dir: outputs/posttrain/<run-name>
```

### Shared Demo UI transport contract (`packages/demo-ui`)
```ts
export interface InferenceTransport {
  listModels(): Promise<ModelInfo[]>;
  streamChat(request: ChatRequest, signal?: AbortSignal): AsyncIterable<ChatChunk>;
}
```
Both server-side and client-side demos implement this single interface; all model lists, API URLs, and browser artifact URLs are injected via runtime config.

---

## 4. Phased Execution Playbook

After **Phase 1**, **Track A (Phases 2–3)** and **Track B (Phases 4–5)** execute in parallel with zero blocking dependencies on each other, converging in **Phase 6**.

### Phase 1 — Contracts, Config Schemas & Offline Scaffolds
- [x] Update `pyproject.toml` with optional `posttrain` and `export` dependency groups; initialize root `package.json` workspaces for `packages/*` and `examples/*`.
- [x] Implement `src/rai/posttrain/schema.py` and `src/rai/posttrain/config.py` with strict validation for SFT/DPO JSONL and recipe YAMLs.
- [x] Implement `src/rai/export/config.py` and `configs/serve/` schema.
- [x] Define shared TypeScript wire types for `/v1/models`, `/v1/chat/completions`, `/v1/completions`, SSE chunks, and error envelopes.
- [x] Add `configs/posttrain/smoke.yaml`, mock OpenAI HTTP/SSE test server, and offline test suites.
- **Exit gate:** `uv run pytest` and workspace TS tests pass 100% offline with zero GPU and zero network access.

### Phase 2 — Post-Training Pipeline (`posttrain/`) *(Track A)*
- [x] **Three interchangeable data-ingestion channels (`posttrain/ingest.py` + `posttrain/generate.py`):**
  - **External datasets:** Schema adapters (`canonical`, `messages`, `sharegpt`, `alpaca`, `qa`, `dpo_strings`, plus custom `column_map`) normalizing local JSONL/Parquet or Hub datasets into canonical SFT/DPO JSONL with required licence metadata.
  - **Pluggable open-source synthetic generators:** Any Apache-2.0 / MIT generator (`Red-Hat-AI-Innovation-Team/sdg_hub`, `NVIDIA-NeMo/DataDesigner`, `bespokelabsai/curator`, `argilla-io/distilabel`, `meta-llama/synthetic-data-kit`, `Lexsi-Labs/CuratorKIT`) can produce raw JSONL/Parquet and plug straight into `posttrain/ingest.py` -> `posttrain/prepare.py` with zero code changes.
  - **Built-in `posttrain/generate.py`:** Zero-extra-dep resumable async generator talking to any OpenAI-compatible endpoint configured via YAML/env for seed-grounded SFT synthesis and multi-sample (including on-policy) DPO candidate generation.
- [x] **`posttrain/judge.py`:** Deterministic checks (language/diacritic quality, length, format/JSON, repetition, clean stop) + optional model rubric scoring and DPO `(chosen, rejected)` pairing with margin and length-bias guards.
- [x] **`posttrain/audit.py` & `posttrain/build_decontam_index.py` (`src/rai/posttrain/quality.py`):** Zero-dependency read-only, content-minimizing SFT auditor (strict JSONL, NFC/decomposed/stray cedilla warnings, read-only Romanian PII flags, deterministic MinHashLSH near-dedup, 3-tier & opaque G4 `.blind_index.json` overlap checks, Karina Issue #2 pilot rubric validation, and Cohen's κ / Krippendorff's α IAA metrics) synced for interop with `Romanian-AI-Initiative/sft-quality-toolkit` (see `docs/sft-toolkit-interop.md`).
- [x] **`posttrain/prepare.py`:** Source assembly, `src/rai/text.py` normalization & full Romanian PII masking (`mask_pii`: CNP, IBAN, email, RO phone), licence validation (`--strict-release`), optional strict JSONL & pilot rubric gating, prompt deduplication + optional MinHashLSH near-dedup, exact + diacritic-folded + opaque G4 blind-index decontamination (with short-item fallback), tokenizer length filtering, deterministic train/val split, and `manifest.json` output.
- [x] **`posttrain/train.py` & `posttrain/pipeline.py`:** Config-driven SFT and DPO training supporting both `lora` (with optional merge) and `full` fine-tuning, assistant-only loss masking derived from `chat_template.jinja`, Transformers 4.x/5.x & vLLM tokenizer compatibility checks, outputting a standard HF checkpoint + `manifest.json`.
- [ ] **Execute & evaluate:** Run SFT recipe (and optional DPO recipe chaining `base: <sft-output-dir>`). Evaluate `base` vs. `sft` (vs. `dpo`) via `eval/run.py` plus a fixed Romanian qualitative smoke suite (multi-turn, grounded QA, diacritics, formatting, refusals, stop tokens).
- **Exit gate:** Selected checkpoint passes regression checks, follows chat formatting and stop tokens cleanly, and includes a complete provenance `manifest.json`.

### Phase 3 — Artifact Export & Verification (`export/`) *(Track A)*
- [x] **`export/run.py`:** Reads `configs/export/<profile>.yaml` and produces all enabled targets (server safetensors, optional local/edge quantized format, optional browser quantized format) with file sizes, SHA-256 checksums, and `manifest.json`.
- [x] **`export/verify.py`:** Automated contract verification per artifact (clean load, `chat_template.jinja` parity, stop-token termination, UTF-8 / Romanian diacritic round-trip, generation sanity).
- [ ] Publish verified artifacts to configured hosting/registry destinations via guarded publish tooling.
- **Exit gate:** Every configured target passes `export/verify.py` and is reachable from its configured URL.

### Phase 4 — Inference Runtime & OpenAI-Compatible API (`packages/api/`) *(Track B)*
- [x] Implement portable gateway against Web `Request` / `Response` with thin runtime adapter(s).
- [x] Load model registry from `configs/serve/<env>.yaml` (public model alias -> upstream URL, upstream model name, context & output caps, capabilities).
- [x] Implement pluggable middleware: API key authentication (plus optional scoped public-demo tier), per-key and per-IP rate limiting, request validation, CORS, and structured latency/TTFT/token logging.
- [x] Support `/v1/models`, `/v1/chat/completions`, `/v1/completions` (sync + SSE streaming), `/healthz`, and standard OpenAI error envelopes.
- [x] Build `packages/api/tests/contract.test.ts` runnable against any `BASE_URL` (tests streaming, non-streaming, stop sequences, limits, error codes, `/metrics`, Valkey rate limiting, timeouts, and drop-in compatibility with official OpenAI JS/Python clients).
- [x] Provide production deployment stacks (`deploy/docker-compose.vllm.yml`, `deploy/docker-compose.cpu.yml`, `deploy/docker-compose.observability.yml`, `deploy/skypilot/`, `deploy/bench/`, documented in `deploy/README.md` and [ADR 0009](../adr/0009-inference-infrastructure.md)).
- [ ] Wire real inference engine behind `UPSTREAM_URL` on live staging host and re-run contract tests live.
- **Exit gate:** Full OpenAI contract test suite passes against both local mock and live serving stack.

### Phase 5 — TypeScript SDK (`packages/sdk/`) & Examples (`examples/`) *(Track B)*
- [x] Implement zero-dependency client (`baseUrl`, `apiKey`, `timeoutMs`, `maxRetries`, custom `fetch`) exposing `models.list()`, `completions.create()`, and `chat.completions.create()` with async-iterable SSE streaming, `AbortSignal` cancellation, retries on transient errors, and typed error classes.
- [x] Configure clean ESM + CJS + `.d.ts` build and package metadata.
- [x] Add unit tests (mock HTTP/SSE server) and live integration test suite (`BASE_URL`).
- [x] Create standalone, minimal examples:
  - `examples/openai-compat/` (official OpenAI JS + Python client drop-in)
  - `examples/server/` (server-side backend route + Node CLI using the TS SDK)
  - `examples/client/` (standalone in-browser inference page)
- **Exit gate:** SDK unit & live integration tests pass; every example runs cleanly from scratch using its README.

### Phase 6 — Client-Side & Server-Side Demos (`packages/demo-ui/`) & Release Gate
- [x] Build shared chat UI around `InferenceTransport`: streaming markdown/code renderer, TTFT & tokens/sec display, context meter, parameter controls, and Romanian prompt presets driven by runtime config.
- [x] Implement **server-side adapter** + thin backend route (`/api/chat`, `/api/models`) calling `packages/sdk` with server-held credentials and per-IP abuse protection.
- [x] Implement **client-side adapter** running the configured browser artifact inside a Web Worker with hardware capability detection, download progress, browser caching indicator, and graceful fallback when hardware acceleration is unavailable.
- [ ] Run the **Pre-Launch Readiness Checklist** below before public announcement.

---

## 5. Pre-Launch Readiness Checklist

- [ ] **Isolation & secrets:** No API keys, `.env` files, private eval sets (`eval-fresh`, held-out sets), or raw PII in git history, client bundles, or public artifacts.
- [ ] **API hardening:** Upstream inference engine is not publicly exposed; rate limiting, `max_tokens`, and context caps are verified under concurrent load; CORS is locked to allowed origins.
- [ ] **OpenAI compatibility:** Official OpenAI JS and Python clients work out-of-the-box with only `base_url` and `api_key` configured.
- [ ] **Client-side resilience:** Tested in desktop & mobile browsers, with and without GPU acceleration, verifying clean fallback and cached reload.
- [ ] **Provenance & legal:** Every released model/dataset artifact has a `manifest.json`, verified licence register entries, Apache 2.0 `LICENSE`/`NOTICE`, and clear release/preview labelling.
- [ ] **Documentation:** Public quickstart covering `curl`, OpenAI drop-in, TypeScript SDK, self-hosted inference, and browser demo.

---

## 6. Open Decisions (To Fill Into Configs Before Execution)

These are intentionally kept out of code and resolved via config files when starting each phase:

1. **Post-training recipe(s):** Which base checkpoint(s), data sources, teacher endpoint (if synthesizing), and whether v1 stops at SFT or includes DPO.
2. **Export targets:** Which artifact formats and quantization levels to ship for server, local/edge, and browser inference.
3. **Hosting & runtime:** Where the inference engine, API gateway, and static/server demos will be deployed, and public domain/URL layout.
4. **Distribution:** Package name/scope for the TypeScript SDK and whether demos ship inside this repo or mirrored to external demo hosts/Spaces.
