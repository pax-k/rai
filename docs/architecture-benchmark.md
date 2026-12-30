# Architecture Benchmark & Scientific Review (1B, 3B, 8B)

Status: reference document (30 December 2026); governs open items in [ADR 0004](adr/0004-training-framework.md), [ADR 0005](adr/0005-architecture-and-size-ladder.md), and roadmap items `X9` and `U2` ([roadmap.md](roadmap.md)).

This document compares Rai's dense transformer architecture and training recipe (`src/rai/model_shapes.py`, `src/rai/train_config.py`, `train/nanotron-qk-norm.patch`) against top-performing open-weight models in the **1B, 3B, and 8B** tiers, maps every component to its scientific literature, and records concrete ablations and post-April scale-up decisions so nothing is skipped.

---

## 1. Where Rai stands

Rai's prototype stack is a **Qwen3-isomorphic dense decoder-only transformer**:

- **Architecture:** Pre-RMSNorm (`eps=1e-6`), GQA with fixed `head_dim=128` and power-of-2 KV heads, per-head **QK-norm** (`RMSNorm` on Q and K before RoPE), SwiGLU (`silu`), bias-free linear projections, RoPE (`theta=500,000`, YaRN extension planned), document-level attention masking (`_use_doc_masking=True`), tied embeddings up to 1B, and a `96,000`-token Romanian-first byte-level BPE vocabulary (`bpe-96k-ro70`).
- **Training recipe:** AdamW (`β₁=0.9`, `β₂=0.95`, `wd=0.1` excluding norms), WSD schedule (linear warmup, 80% stable, 20% linear decay to `0.05×`), bf16 with fp32 gradient accumulation, µP planned from 500M onward.
- **Prototype ladder (`src/rai/model_shapes.py`):**
  - `150m`: `12L × 1024d`, `8Q / 4KV`, `FFN=2816` (`2.75×`), `141.6M` body / `239.9M` total (96k tied)
  - `500m`: `20L × 1536d`, `12Q / 4KV`, `FFN=4096` (`2.67×`), `503.4M` body / `650.8M` total (96k tied)
  - `1b`: `22L × 2048d`, `16Q / 8KV`, `FFN=5376` (`2.62×`), `1,003.6M` body / `1,200.2M` total (96k tied)

**Key verdict:**

1. **Architecture is on the 2025–2026 dense frontier.** Converted checkpoints map 1:1 to Hugging Face `Qwen3ForCausalLM` (`tools/convert_nanotron_model.py`), giving native zero-friction support in `vLLM`, `SGLang`, `llama.cpp`, `Transformers`, `Megatron Core`, and `TorchTitan`. Including QK-norm, WSD, and doc-level masking from day one puts Rai ahead of Llama 3.1/3.2, EuroLLM, and Ministral 3 on training-stability hygiene.
2. **The performance gap to frontier 1B–8B models is data and token budget, not architecture.** Top 1B–8B open models train on 4T–36T tokens (extreme overtraining) or prune and distill from 24B–70B+ teachers. At Rai's planned `20×–125×` token budgets (`20B` at 1B, `60B–300B` at 3B, `160B–1T` at 8B), Romanian data quality, deduplication, annealing mixes, and post-training data dominate architecture micro-tweaks.

---

## 2. Comparison with top open models by size tier

### 1B–1.7B tier

| Model | Layers × Width (`d/L`) | Q / KV (`hd`) | FFN (`ratio`) | Vocab & Tied | Norm & Attention Extras | Training Regime |
|---|---|---|---|---|---|---|
| **Rai 1B** *(planned)* | `22 × 2048` (`93`) | `16 / 8` (`128`) | `5376` (`2.62×`) | `96k`, **Tied** | Pre-RMSNorm + **QK-norm**, RoPE 500k | 20B tokens (from scratch) |
| **Qwen3-1.7B** | `28 × 2048` (`73`) | `16 / 8` (`128`) | `6144` (`3.00×`) | `152k`, **Tied** | Pre-RMSNorm + **QK-norm**, RoPE 1M | ~36T tokens |
| **Llama 3.2 1B** | `16 × 2048` (`128`) | `32 / 8` (`64`) | `8192` (`4.00×`) | `128k`, **Tied** | Pre-RMSNorm, RoPE 500k | Pruned from 8B + distilled (9T) |
| **Gemma 3 1B** | `26 × 1152` (`44`) | `4 / 1` (`256`) | `6912` (`6.00×`) | `262k`, **Tied** | **Peri-LN (4× RMSNorm)** + **QK-norm**, 5:1 Local/Global SWA | 2T tokens + distilled |
| **OLMo 2 1B** | `16 × 2048` (`128`) | `16 / 16` (`128`) | `8192` (`4.00×`) | `100k`, Untied | **Post-RMSNorm** + **QK-norm** + **z-loss** | 4T tokens |
| **EuroLLM-1.7B** | `24 × 2048` (`85`) | `16 / 8` (`128`) | `5632` (`2.75×`) | `128k`, Tied | Pre-RMSNorm, RoPE | 4T tokens (multilingual EU) |

### 3B–4B tier

| Model | Layers × Width (`d/L`) | Q / KV (`hd`) | FFN (`ratio`) | Vocab & Tied | Norm & Attention Extras | Training Regime |
|---|---|---|---|---|---|---|
| **Rai `3b-deep`** *(cand.)* | `36 × 2048` (`57`) | `16 / 4` (`128`) | `11008` (`5.38×`) | `96k`, **Tied** | Pre-RMSNorm + **QK-norm**, RoPE 500k (+ optional z-loss) | 60B–300B tokens |
| **Rai `3b-balanced`** *(cand.)* | `28 × 3072` (`110`) | `24 / 8` (`128`) | `8192` (`2.67×`) | `96k`, **Tied** | Pre-RMSNorm + **QK-norm**, RoPE 500k (+ optional z-loss) | 60B–300B tokens |
| **SmolLM3-3B** | `36 × 2048` (`57`) | `16 / 4` (`128`) | `11008` (`5.38×`) | `128k`, **Tied** | Pre-RMSNorm, **NoPE every 4th layer**, YaRN → 128k | 11.2T tokens (3-stage + mid-train) |
| **Llama 3.2 3B** | `28 × 3072` (`110`) | `24 / 8` (`128`) | `8192` (`2.67×`) | `128k`, **Tied** | Pre-RMSNorm, RoPE 500k | Pruned from 8B + distilled (9T) |
| **Qwen3-4B** | `36 × 2560` (`71`) | `32 / 8` (`128`) | `9728` (`3.80×`) | `152k`, **Tied** | Pre-RMSNorm + **QK-norm**, RoPE 1M | ~36T tokens |
| **Ministral 3 3B** | `26 × 3072` (`118`) | `32 / 8` (`96`) | `9216` (`3.00×`) | `131k`, **Tied** | Pre-RMSNorm, RoPE + temp scaling (256k), +ViT | Cascade-distilled |
| **Gemma 3 4B** | `34 × 2560` (`75`) | `8 / 4` (`256`) | `10240` (`4.00×`) | `262k`, **Tied** | **Peri-LN** + **QK-norm**, 5:1 Local/Global SWA | 4T tokens + distilled |
| **Gemma 4 E2B / E4B** | `35L` / `42L` (deep-thin) | GQA + **KV sharing** | Dense + **PLE** | `262k` + **PLE** | **Peri-LN** + **QK-norm**, 4:1/5:1 SWA + **Dual p-RoPE** | Distilled + edge-optimized |

**3B consensus:** Every top 3B–4B model **ties embeddings** (`tie_word_embeddings=True`), uses `3:1` or `4:1` GQA, and recent from-scratch models lean **deeper and thinner** (`34–36` layers).

### 7B–9B tier

| Model | Layers × Width (`d/L`) | Q / KV (`hd`) | FFN (`ratio`) | Vocab & Tied | Norm & Attention Extras | Training Regime |
|---|---|---|---|---|---|---|
| **Rai `8b`** *(cand.)* | `32 × 4096` (`128`) | `32 / 8` (`128`) | `14336` (`3.50×`) | `96k`, **Untied** | Pre-RMSNorm + **QK-norm** + **z-loss**, RoPE 500k | 160B–1T tokens |
| **Rai `8b-deep`** *(cand.)* | `36 × 4096` (`114`) | `32 / 8` (`128`) | `12288` (`3.00×`) | `96k`, **Untied** | Pre-RMSNorm + **QK-norm** + **z-loss**, RoPE 500k | 160B–1T tokens |
| **Llama 3.1 8B** | `32 × 4096` (`128`) | `32 / 8` (`128`) | `14336` (`3.50×`) | `128k`, **Untied** | Pre-RMSNorm, RoPE 500k | 15T tokens |
| **Qwen3-8B** | `36 × 4096` (`114`) | `32 / 8` (`128`) | `12288` (`3.00×`) | `152k`, **Untied** | Pre-RMSNorm + **QK-norm**, RoPE 1M | ~36T tokens |
| **Ministral 3 8B** | `32 × 4096` (`128`) | `32 / 8` (`128`) | `12288` (`3.00×`) | `131k`, **Untied** | Pre-RMSNorm, RoPE (256k), +ViT | Cascade-distilled |
| **Apertus 8B** | `32 × 4096` (`128`) | `32 / 8` (`128`) | `14336` (`3.50×`) | `131k`, **Untied** | Pre-RMSNorm + **QK-norm**, **xIELU** activation | 15T tokens (AdEMAMix) |
| **OLMo 2/3 7B** | `32 × 4096` (`128`) | `32 / 32` (`128`) | `11008` (`2.69×`) | `100k`, **Untied** | **Post-RMSNorm** + **QK-norm** + **z-loss**; OLMo 3: **3:1 SWA** | 4T–6T tokens |
| **EuroLLM-9B** | `42 × 4096` (`98`) | `32 / 8` (`128`) | `12288` (`3.00×`) | `128k`, **Untied** | Pre-RMSNorm, RoPE | 4T tokens |

**8B consensus:** `d=4096`, `32–36` layers, `32Q / 8KV` (`head_dim=128`), FFN `12288–14336`, **untied embeddings** (`tie_word_embeddings=False`; at 96k vocab, untying costs `393M` params, ~5% of an 8B model).

### 2025–2026 hybrid, MoE, KV-compression & tokenizer-free frontier (tracked, deliberately skipped for now)

Reviewed against the December 2026 open-source landscape (including `g1` architecture proposals and `rai-lab` 125M pilots):

| Direction / Reference Models | Potential Upside | Why `rai` Skips (or Defers) It | Re-open Trigger |
|---|---|---|---|
| **Hybrid 3:1 SWA + GQA** *(Mellum 2.1, Gemma 3, OLMo 3)* | ~70–75% KV reduction @ 8k+; with `bpe-96k-ro70` (~1.34 vs ~2.25 tok/w → -40% tokens, -65% $O(N^2)$ prefill), a 1024-tok SWA window covers ~760 Ro words (+68%). | Breaks 1:1 `Qwen3ForCausalLM` isomorphism; short-window 118M-tok pilots do not test long-range retrieval degradation. | Bounded **3B-token 150M proxy** on `rai`'s `exp2` stream + long-context needle/retrieval eval before `U2`, *only* if ≥64k–128k serving is required. |
| **Hybrid Gated ShortConv + SWA + GQA** *(Liquid AI LFM3-VL-2B)* | Strong latency/quality Pareto for tiny ≤2B edge agents (`rai-lab` 118M-tok pilot: `1.0107` vs `1.0159` bpb, -67% KV). | Custom architecture forfeits plug-and-play `Qwen3ForCausalLM` (`vLLM`/`SGLang`/`llama.cpp`/Megatron/TorchTitan); unproven at 3B–8B. | Separate ≤2B edge-agent research track, not the sovereign 1B→3B→8B backbone. |
| **Hybrid Linear Attention / SSMs** *(Qwen3.5 Gated DeltaNet, Mamba 2/3, Kimi Delta)* | $O(1)$ recurrent state at 128k–1M contexts. | Kernel & AMD ROCm portability risk, weaker int4/GGUF serving, unnecessary at 4k–32k context. | Context requirements ≥128k with mature ROCm + GGUF kernels. |
| **Sparse MoE** *(Mellum 2.1 12B-A2.5B, Inkling 2 Mini 26B-A3B, NemoChonk 95B-A7B)* | Faster batch=1 decode per total param; better quality/FLOP at multi-trillion token budgets. | Larger total VRAM footprint than 3B dense on consumer laptops; router instability & EP complexity; undertrained MoEs lose knowledge density at 20B–300B tokens. | Post-8B scale ([ADR 0005](adr/0005-architecture-and-size-ladder.md)). |
| **KV Compression: CSA2 + YOCO + FP4** *(DeepSeek V4 / V4.1-Flash)* & **LastKV** | 10×–100× KV savings for high-concurrency 128k–256k multi-agent datacenter serving. | CSA2/YOCO add heavy custom kernel complexity; LastKV is unvetted, loses ~4.5% quality, and gives **zero batch=1 speedup**. GQA + `bpe-96k-ro70` already cuts KV by ~40% for free. | High-concurrency ≥128k agent serving at ≥8B scale. |
| **Looped Transformers / MoR** *(Loopie, Nemotron Dory 2.0, Inkling 2 Mini)* | Modest reasoning gain via recurrent weight-tied depth. | Experimental training dynamics, higher sequential decode latency per parameter, poor `vLLM`/`llama.cpp` support. | Mature open recipes + native serving support. |
| **Tokenizer-Free / Byte-Level** *(H-Net)* & **JEPA** | Eliminates tokenizer; clean path to shared multimodal encoders. | `rai-lab` v2 ablation confirmed BPE-64k beats H-Net decisively (`0.994` vs `1.167` bpb) with ~4× shorter sequences; JEPA for generative LLMs is still early research. | Post-prototype Year 2 multimodal research. |
| **Edge-Device Tricks** *(Gemma 4 PLE, xIELU)* | Phone-RAM parameter savings / marginal activation tweaks. | Breaks standard HF/vLLM/GGUF tooling or forfeits fused SwiGLU kernels. | Never for 1B–8B server/desktop targets. |

---

## 3. Scientific grounding of Rai's components

Every element of Rai's stack is grounded in peer-reviewed research (full citations in [decisions/sources.md](decisions/sources.md)):

| Component | Primary Scientific Papers | Status in Rai |
|---|---|---|
| **GQA** | Ainslie et al. (EMNLP 2023) | Adopted (`4` KV heads at 150M/500M, `8` at 1B); enforce `3:1–4:1` ratio at 3B/8B |
| **RoPE (`θ=500k`) + YaRN** | Su et al. (2021); Xiong et al. (2023); Peng et al. (ICLR 2024) | Adopted (`rope_theta=500_000.0` from day one) |
| **SwiGLU** | Shazeer (2020) | Adopted (`hidden_act="silu"`) |
| **Pre-RMSNorm vs. Post-/Peri-LN** | Zhang & Sennrich (NeurIPS 2019); Xiong et al. (ICML 2020); OLMo 2 (2024); Kim et al. (*Peri-LN*, ICML 2025) | Pre-RMSNorm kept for `Qwen3ForCausalLM` isomorphism; Peri-LN/Post-Norm reserved as stability fallback at 3B/8B |
| **Per-head QK-Norm** | Dehghani et al. (ICML 2023, *ViT-22B*); Wortsman et al. (ICML 2024); OLMo 2 (2024); Qwen3 (2025) | Adopted (`qk_norm=True` via `train/nanotron-qk-norm.patch`) |
| **Document-level masking** | Zhao et al. (2024); Llama 3 & SmolLM3 reports | Adopted (`_use_doc_masking=True`) |
| **Tied embeddings (≤3B) & deep-thin scaling** | Press & Wolf (EACL 2017); Liu et al. (*MobileLLM*, ICML 2024) | Tied through 1B (and planned 3B); untied at 8B; deep-thin vs. balanced candidates recorded for 3B |
| **WSD + decay-to-0 / `1-sqrt`** | Hu et al. (*MiniCPM*, 2024); Hägele et al. (NeurIPS 2024) | WSD adopted; decay floor (`0.0` vs `0.05×`) & shape (`1-sqrt` vs `linear`) scheduled in **`X9`** |
| **Embedding weight-decay exclusion** | OLMo 2 (2024); SmolLM3 (2025) | Wired in `train_config.py`; scheduled in **`X9`** |
| **Z-loss regularization** | Chowdhery et al. (*PaLM*, 2022); Wortsman et al. (ICML 2024); OLMo 2 (2024) | Wired in `train_config.py`; enabled for 3B/8B and FP8 (`U2`) |
| **µP transfer** | Yang et al. (ICML 2022) | Fixed `head_dim=128` across ladder preserves transfer; applied from 500M onward |
| **Vocab scaling via equal-body BPB** | Tao et al. (NeurIPS 2024); Purason et al. (2025) | Executed in `X2` (`reports/exp2/bpb.md`), confirmed in `X5` |

---

## 4. Actionable checklist (so nothing is skipped)

### Pre-500M / Prototype recipe ablations — Roadmap **`X9`**
Keep Exp 2/3/4 defaults unchanged so all 150M comparisons remain apple-to-apple, then run **`X9`** (2–3 cheap 150M arms, ~12–18 H100-hours, before `X5` 500M confirmation) using the flags already wired in `train/launch.py` and `src/rai/train_config.py`:

1. **WSD decay floor & shape:** compare baseline `linear` to `0.05×` against `linear` to `0.0` (`--min-decay-lr-ratio 0.0`) and `1-sqrt` to `0.0` (`--lr-decay-style 1-sqrt --min-decay-lr-ratio 0.0`). Adopt if held-out `ro_bpb` improves past paired-bootstrap noise.
2. **Exclude embeddings from weight decay:** compare baseline `[".*norm.*"]` against `--exclude-embed-wd` (`[".*norm.*", ".*token_embedding.*"]`, which also covers tied `lm_head` in nanotron). Adopt if `ro_bpb` is equal or better with lower gradient-norm variance.

### Post-April scale-up (3B & 8B) — Roadmap **`U2`**
1. **3B shape selection (`SCALE_CANDIDATES` in `src/rai/model_shapes.py`):** choose between `3b-deep` (`36 × 2048`, `16Q/4KV`, `FFN=11008`, `2.81B` body / `3.01B` total, SmolLM3-3B geometry) and `3b-balanced` (`28 × 3072`, `24Q/8KV`, `FFN=8192`, `2.82B` body / `3.11B` total, Llama 3.2 3B geometry) by throughput + 500M/1B depth-vs-width evidence. **Keep `tie_word_embeddings=True` at 3B.**
2. **8B shape selection (`SCALE_CANDIDATES` in `src/rai/model_shapes.py`):** choose between `8b` (`32 × 4096`, `32Q/8KV`, `FFN=14336`, `6.98B` body / `7.77B` total, Llama 3.1 / Apertus geometry) and `8b-deep` (`36 × 4096`, `32Q/8KV`, `FFN=12288`, `6.95B` body / `7.73B` total, Qwen3-8B geometry). **Set `tie_word_embeddings=False` at 8B.**
3. **Stability guards at 3B/8B and FP8:** enable `z_loss_enabled=True` (`z_loss_coefficient=1e-4`, `--z-loss`). Monitor residual-stream and grad norms; switch from Pre-RMSNorm to Peri-LN or OLMo-2 Post-Norm *only* if unrecovered spikes occur despite QK-norm + z-loss + µP.
4. **Long-context (≥64k) & Tokenizer–SWA Co-Design gate:** prefer pure RoPE (`θ=500k` → YaRN) up to 32k–64k to preserve **1:1 `Qwen3ForCausalLM` isomorphism** (enforced by `tools/convert_nanotron_model.py`, which refuses `no_rope_layer != None`). With `bpe-96k-ro70` (~1.34 vs ~2.25 tok/w), Romanian sequences are already ~40% shorter (-40% KV, -65% $O(N^2)$ prefill). Consider NoPE every 4th layer (`SmolLM3ForCausalLM`) or 3:1/5:1 Sliding Window Attention *only* after a bounded 3B-token 150M proxy on `rai`'s `exp2` stream + long-context retrieval eval, if legal/institutional workloads strictly require ≥64k–128k serving and the team approves leaving `Qwen3ForCausalLM`.
5. **Serving efficiency tracking (`E10`, `eval/efficiency.py`):** measure `batch=1` and `batch=16` TTFT, TPOT, `tok/s`, `ro_words/s`, and KV VRAM alongside quality scores when choosing between `3b-deep` vs `3b-balanced` and `8b` vs `8b-deep`.
6. **Post-training & synthetic data (`U4`):** prioritize Apache-2.0/MIT teacher synthetic data (Gemma 4, DeepSeek-R1, `gpt-oss-120b`) and mid-training reasoning/long-context stages over architectural novelty.

### Deliberately skipped (do not re-open without new evidence)
- **Hybrid linear attention / SSMs (Gated DeltaNet, Mamba 2/3) & ShortConv (LFM3):** kernel & AMD ROCm portability risk, weaker quantization/serving support, unnecessary for 1B–8B at 4k–32k context.
- **KV compression (CSA2/YOCO, LastKV) & Looped Transformers / MoR:** high complexity or quality loss with zero batch=1 gain (LastKV); GQA + Romanian BPE already solves KV at 4k–32k.
- **Tokenizer-free (H-Net) & JEPA:** empirically behind BPE at prototype compute budgets (`0.994` vs `1.167` bpb) or too early for generative LLMs.
- **Per-Layer Embeddings (Gemma 4 PLE) / custom activations (xIELU):** breaks standard HF/vLLM/GGUF tooling or forfeits fused kernels.
- **MoE below 8B:** training/serving complexity and consumer VRAM footprint unwarranted for a small team ([ADR 0005](adr/0005-architecture-and-size-ladder.md)).
