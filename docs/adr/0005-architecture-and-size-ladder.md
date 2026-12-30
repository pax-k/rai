# ADR 0005: Dense Llama-style decoder and a 150M–500M–1B ladder

Status: proposed (for 20 January 2027)

## Decision
A standard **dense decoder-only transformer, Llama-style**, grown in three steps:

- **Attention:** grouped-query attention, **8 KV heads at 1B**.
- **Positions:** RoPE, extended later with YaRN.
- **Layers:** RMSNorm pre-norm, QK-norm, SwiGLU.
- **Context:** **4k tokens in the prototype**, 8k or more at scale.
- **Embeddings:** input and output embeddings **tied for 150M, 500M, 1B, and (default candidate) 3B**; **untied at 8B** (matches Qwen3, Llama 3.1/3.2, SmolLM3, Ministral 3, Gemma 3, Apertus; see [architecture-benchmark.md](../architecture-benchmark.md)).
- **Ecosystem isomorphism:** preserve **1:1 `Qwen3ForCausalLM` weight compatibility** (`GQA` + `RoPE` + `Pre-RMSNorm` + `QK-norm` + `SwiGLU`, no `no_rope_layer`) so checkpoints serve out of the box in `Transformers`, `vLLM`, `SGLang`, `llama.cpp`, `Megatron Core`, and `TorchTitan` (enforced in `tools/convert_nanotron_model.py`).
- **Dense up to about 8B**; mixture-of-experts, hybrid SSM/linear-attention layers (Gated DeltaNet, Mamba 2/3), gated short convolutions (LFM3), KV-compression schemes (CSA2/YOCO, LastKV), Looped Transformers / MoR, tokenizer-free byte models (H-Net), JEPA, Per-Layer Embeddings (Gemma 4 PLE), and custom activations (xIELU) are deliberately skipped until post-8B scale or clear evidence ([architecture-benchmark.md](../architecture-benchmark.md)).
- **Size ladder**, each at about 20 tokens per parameter; each run decides the next. Parameter counts
  are non-embedding parameters:

| Step | Parameters | Training tokens | Purpose | Approx. H100-hours |
|---|---|---|---|---|
| 1 | 150M | 3B | Test pipeline, tokenizer (ADR 0002) and mixes (ADR 0006) cheaply | ~6 |
| 2 | 500M | 10B | Confirm the best mix and settings | ~21 |
| 3 | 1B | 20B | The April prototype | ~84 |

Hours are 6 × parameters × tokens at 40% of an H100's 989 TFLOPS (12% for 150M, which is too small to
keep an H100 busy: Neurograf measured 12.4% at 160M and 48–52% from 560M to 3.2B,
[Table 10](https://arxiv.org/abs/2610.13134)), before 20–50% more for restarts and evaluation. Hours count the body only: the output layer, still
computed with tied embeddings, adds roughly 50–100% at 150M, 25–45% at 500M and 15–30% at 1B for
64k–128k vocabularies; the canonical figures and prices are in [cost-estimates.csv](../inventory/cost-estimates.csv).

## Why
- The settled default: tooling and know-how transfer directly, and if the prototype fails the cause is
  the data or the tokenizer, not a new architecture. Research effort goes to data and evaluation.
- GQA keeps the serving cache small; Neurograf's full multi-head attention is costly to serve.
- RMSNorm, QK-norm and SwiGLU are stable and current practice.
- Neurograf calls its 2,048-token context too short for legal documents, so we start at 4k. The earlier
  decision record proposed an 8k start; the prototype uses 4k to keep runs cheap and extends later.
  Neurograf recommends extending context with a RoPE-compatible method plus training on genuinely long
  sequences ([Neurograf, Section 8.2](https://arxiv.org/abs/2610.13134)), which matches our YaRN plan.
- Tied embeddings keep small models from spending most of their parameters on the vocabulary:
  Neurograf's untied 80k embeddings are about 77% of its 160M model
  ([Neurograf, Section 3.8](https://arxiv.org/abs/2610.13134)). Counting non-embedding parameters lets
  vocabulary candidates (ADR 0002) share the same model body.
- MoE gives more quality per FLOP but is hard to train and serve for a small team.
- About 20 tokens per parameter is enough to compare settings; the 1B run needs only about 8B Romanian
  tokens, so it can use the cleanest tier. Evidence and sources: [decision log](../decisions/log.md).

## Reopen if
- A step's results do not justify the next: each run decides whether the ladder continues.
- The April gate fails (ADR 0006); the architecture for an adapted model is then that model's own.

## Open items
- Done (30 December 2026, Spec 003): final 150M, 500M, and 1B ladder shapes live in `src/rai/model_shapes.py` (fixed `head_dim=128`, power-of-2 TP-divisible KV heads: `150m` `12×1024` 8Q/4KV, `500m` `20×1536` 12Q/4KV, `1b` `22×2048` 16Q/8KV, `rope_theta=500_000.0`).
- Recorded (30 December 2026, [architecture-benchmark.md](../architecture-benchmark.md)): post-April 3B and 8B candidate shapes live in `SCALE_CANDIDATES` in `src/rai/model_shapes.py` and are invariant-tested in `tests/test_model_shapes.py`:
  - **3B (tied embeddings, `3:1–4:1` GQA):** `3b-deep` (`36×2048`, `16Q/4KV`, `FFN=11008`, `2.81B` body / `3.01B` total, SmolLM3-3B geometry) vs. `3b-balanced` (`28×3072`, `24Q/8KV`, `FFN=8192`, `2.82B` body / `3.11B` total, Llama 3.2 3B geometry); decide after the April gate (`U2`).
  - **8B (untied embeddings, `4:1` GQA):** `8b` (`32×4096`, `32Q/8KV`, `FFN=14336`, `6.98B` body / `7.77B` total, Llama 3.1 / Apertus geometry) vs. `8b-deep` (`36×4096`, `32Q/8KV`, `FFN=12288`, `6.95B` body / `7.73B` total, Qwen3-8B geometry); decide in `U2`.
- **Stability fallback (`U2`):** enable `z_loss` (`1e-4`) at 3B/8B and under FP8; switch from Pre-RMSNorm to Peri-LN (4 RMSNorms/block) or OLMo-2 Post-Norm *only* if unrecovered spikes occur despite QK-norm + z-loss + µP.
- **Long-context (`U2`):** pure RoPE (`θ=500k` → YaRN) up to 32k–64k preserves `Qwen3ForCausalLM` isomorphism; evaluate NoPE every 4th layer (`SmolLM3ForCausalLM`) or 3:1/5:1 SWA (verified via a bounded 3B-token 150M proxy on `rai`'s `exp2` stream + long-context retrieval eval) only if legal/institutional workloads strictly require ≥64k–128k serving and the team approves leaving `Qwen3ForCausalLM`.
