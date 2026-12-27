# ADR 0005: Dense Llama-style decoder and a 150M–500M–1B ladder

Status: proposed (for 20 January 2027)

## Decision
A standard **dense decoder-only transformer, Llama-style**, grown in three steps:

- **Attention:** grouped-query attention, **8 KV heads at 1B**.
- **Positions:** RoPE, extended later with YaRN.
- **Layers:** RMSNorm pre-norm, QK-norm, SwiGLU.
- **Context:** **4k tokens in the prototype**, 8k or more at scale.
- **Dense up to about 8B**; mixture-of-experts only later, at larger scale.
- **Size ladder**, each at about 20 tokens per parameter; each run decides the next:

| Step | Parameters | Training tokens | Purpose | Approx. H100-hours |
|---|---|---|---|---|
| 1 | 150M | 3B | Test pipeline, tokenizer (ADR 0002) and mixes (ADR 0006) cheaply | ~2 |
| 2 | 500M | 10B | Confirm the best mix and settings | ~21 |
| 3 | 1B | 20B | The April prototype | ~84 |

Hours are 6 × parameters × tokens at 40% of an H100's 989 TFLOPS, before 20–50% more for restarts and
evaluation; the canonical figures and prices are in [cost-estimates.csv](../inventory/cost-estimates.csv).

## Why
- The settled default: tooling and know-how transfer directly, and if the prototype fails the cause is
  the data or the tokenizer, not a new architecture. Research effort goes to data and evaluation.
- GQA keeps the serving cache small; Neurograf's full multi-head attention is costly to serve.
- RMSNorm, QK-norm and SwiGLU are stable and current practice.
- Neurograf calls its 2,048-token context too short for legal documents, so we start at 4k. The earlier
  decision record proposed an 8k start; the prototype uses 4k to keep runs cheap and extends later.
- MoE gives more quality per FLOP but is hard to train and serve for a small team.
- About 20 tokens per parameter is enough to compare settings; the 1B run needs only about 8B Romanian
  tokens, so it can use the cleanest tier. Evidence and sources: [decision log](../decisions/log.md).

## Reopen if
- A step's results do not justify the next: each run decides whether the ladder continues.
- The April gate fails (ADR 0006); the architecture for an adapted model is then that model's own.

## Open items
- Exact widths, depths and head counts for each step, fixed in `train/` configs.
- When to extend context: a mid-training stage after pretraining, see the [strategy](../strategy.md).
- Shapes for 3B and about 8B, after the April gate.
