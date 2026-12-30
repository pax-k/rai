# ADR 0005: Dense Llama-style decoder and a 150M–500M–1B ladder

Status: proposed (for 20 January 2027)

## Decision
A standard **dense decoder-only transformer, Llama-style**, grown in three steps:

- **Attention:** grouped-query attention, **8 KV heads at 1B**.
- **Positions:** RoPE, extended later with YaRN.
- **Layers:** RMSNorm pre-norm, QK-norm, SwiGLU.
- **Context:** **4k tokens in the prototype**, 8k or more at scale.
- **Embeddings:** input and output embeddings **tied for 150M, 500M and 1B**; tying for 3B and 8B is
  decided after April.
- **Dense up to about 8B**; mixture-of-experts only later, at larger scale.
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
- When to extend context: a mid-training stage after pretraining, see the [strategy](../strategy.md).
- Shapes for 3B and about 8B, after the April gate.
