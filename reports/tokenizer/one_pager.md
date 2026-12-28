# Rai Tokenizer & Experiment 2 Readiness — ML Team One-Pager

**Date:** 2026-12-29 · **Status:** Phase A complete (`433` tests passing, off-GPU stream built) · **Next:** Phase B (150M vocab-choice runs on rented H100s)

---

## TL;DR

- **Tokenizer gate passed:** 5 of 6 byte-level BPE candidates cleared the ≥20% curated Romanian token-reduction bar vs Llama 3, Gemma 3, and EuroLLM-9B with **0 round-trip failures** and **100% diacritic preservation**. Three `ro70` arms (`64k`, `96k`, `128k`) advance to Experiment 2.
- **BPB ruler calibrated on real baselines:** Full strided `ro_bpb` scoring of `neurograf-560m` → `neurograf-1.5b` scales monotonically on all 8 domains (`web` `-9.9%`, `legal_ws_collapsed` `-9.5%`, `wiki` `-2.5%`) and caught a **4.6× layout-space artifact** in raw `legal.jsonl` before we spent GPU hours.
- **Ready for Phase B:** All training, conversion (`--check-parity`), eval, freeze, and private-release tooling is built and audited against `nanotron@a1d47c7`, and the `3.0B`-token held-out-free stream (`7.0 GB`) is already built off-GPU.

---

## 1. Tokenizer Design & Gate Results (`bpe-{64,96,128}k-ro70` vs Baselines)

Byte-level BPE with built-in `NFC` + cedilla→comma-below (`ş→ș`, `ţ→ț`) normalization, Llama-3-style pre-tokenization with **1-digit splitting**, and **128 fixed special tokens** (`0..127`: ChatML, `<think>`, tools, FIM, vision placeholders) + bundled `chat_template.jinja`.

| Dimension | `neurograf-80k` (ref) | `Llama-3` / `Gemma-3` / `EuroLLM` | Rai `bpe-{64,96,128}k-ro70` |
|---|---|---|---|
| **Vocab size** | `80,174` (padded `80,192`) | `128k` / `262k` / `128k` | `64k` / `96k` / `128k` (chosen empirically by Exp 2 + Exp 5) |
| **Diacritic normalizer** | `None` (splits `ş/ţ` vs `ș/ț`) | `None` / NFC | Built-in `NFC` + cedilla → comma-below |
| **Special tokens** | `18` | Model-specific | `128` fixed (`0..127`, ChatML + `<think>` + tools + FIM) |
| **Curated Ro (`wiki+books+legal`)** | `3.482` chars/tok | `2.909` / `3.201` / `3.201` | **`4.036` / `4.187` / `4.280`** (**+20.7% to +32.0%** fewer tokens vs baselines) |
| **Romanian web** | `4.706` chars/tok | `3.012` / `3.423` / `3.446` | **`4.540` / `4.697` / `4.788`** (**+24.1% to +37.1%** fewer tokens vs baselines) |
| **Legal (`legal`)** | `2.934` chars/tok | `3.197` / `3.492` / `3.453` | **`4.648` / `4.804` / `4.886`** (**+37% to +40%** fewer tokens vs Neurograf) |
| **English (`en`)** | `3.719` chars/tok | `4.759` / `4.657` / `4.335` | **`4.340` / `4.500` / `4.597`** (**+14% to +19%** fewer tokens vs Neurograf; `-9.6%` to `-3.5%` vs Llama 3) |

**Takeaway:** Compared to `neurograf-80k`, Rai's `ro70` candidates match or beat Romanian prose compression at `96k–128k` (within ~5% at `64k`), add automatic Romanian diacritic normalization and 128 post-training special tokens, and cut English tokens by **14–19%** and legal tokens by **37–40%**.

---

## 2. Evaluation Calibration: Neurograf `560M → 1.5B` Baseline (`ro_bpb`)

Strided sliding-window BPB (`window=2048, stride=1024` matching Neurograf's context, no OOD `[EOS]` prefix, `bfloat16`, `10,000`-resample paired-doc bootstrap; full report in `reports/baselines/neurograf_bpb.md`):

| Domain | Exp 2 Role | Docs | Kish $N_{\text{eff}}$ | `560m` BPB | `1.5b` BPB | Δ (`1.5b − 560m`) | 95% Paired-Doc CI | Rel Δ |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `web` | **Decision** | 1,526 | 490.7 | 0.7592 | **0.6843** | **-0.0749** | `[-0.0783, -0.0717]` | -9.9% |
| `wiki` | **Decision** | 2,759 | 359.4 | 0.9484 | **0.9246** | **-0.0239** | `[-0.0288, -0.0184]` | -2.5% |
| `legal_ws_collapsed` | **Decision** | 132 | 15.5 | 0.5606 | **0.5073** | **-0.0533** | `[-0.0687, -0.0377]` | -9.5% |
| `legal` (raw) | Diagnostic | 132 | 19.3 | 2.5938 | 1.9708 | -0.6230 | `[-1.0219, -0.3826]` | -24.0% |
| `books` | Reported | 235 | 14.6 | 1.1247 | **1.0403** | **-0.0844** | `[-0.1107, -0.0668]` | -7.5% |
| `en` | Reported | 230 | 100.6 | 1.0978 | **0.9867** | **-0.1110** | `[-0.1143, -0.1077]` | -10.1% |
| `code` | Guardrail | 299 | 54.7 | 1.5033 | **1.3951** | **-0.1082** | `[-0.1848, -0.0521]` | -7.2% |
| `maths` | Guardrail | 195 | 59.0 | 1.2613 | **1.1926** | **-0.0686** | `[-0.0957, -0.0480]` | -5.4% |

**Why we switched the legal decision domain to `legal_ws_collapsed`:** 10+ Wikisource Annex tables in `eval/tokenizer/legal.jsonl` are up to 61% layout spaces (13.9% overall), spiking to **10.3–11.0 bpb** on `neurograf-560m` and inflating raw `legal`'s 95% CI width **20×** (`0.639` vs `0.031` bpb). Deciding on `legal_ws_collapsed` eliminates space-run noise while keeping held-out file hashes untouched.

---

## 3. Pre-GPU Engineering & Methodology Hardening

An adversarial review + verbatim audit of `huggingface/nanotron@a1d47c7` caught and fixed every major failure mode before renting compute:

- **Statistical decision rule (`eval/compare_bpb.py`):** Replaced a sign-blind 1-df seed-spread rule (~50% null false-promotion rate) with **2 seeds on `64k` + 2 seeds on the seed-0 winner (if ≠ `64k`)**, seed-averaged BPB, pre-registered practical margin (`max(0.005, 0.5% rel)`), and **Holm-Bonferroni** across `{web, wiki, legal_ws_collapsed}`. `tokenizer/freeze.py` refuses unratified split domains.
- **Model ladder (`src/rai/model_shapes.py`):** Fixed `head_dim=128`, power-of-2 KV heads (`4 / 4 / 8`), `rope_theta=500_000.0`, non-embedding bodies `141.6M` (`150m`), `503.4M` (`500m`), `1003.6M` (`1b`).
- **Training & parity stack (`train/nanotron-qk-norm.patch`, `train_config.py`, `convert_nanotron_model.py`):**
  - `micro_batch_size=4` + `zero_stage=1` (avoids 128k logits VRAM OOM on 80 GB H100s), `log_attn_probs=false`, `rope_interleaved=false`, `weight_decay_exclude_named_params=[".*norm.*"]` (plus upstream WD bugfix).
  - Fixed 5 upstream `a1d47c7` crashes: `datatrove==0.11.0` `positions_from_eos_token_id` wiring (avoiding both `FileNotFoundError` and an O(N²) `.index` seek stall), local-path `assert "s3"` removal, multi-epoch index wrap, `nemo_dataset/Makefile`, and `weights_only=False`.
  - Converter parses both sharded and unsharded (`model_weight.safetensors`) norm files, ties `lm_head`, saves `bfloat16`, and gates every run on **direct forward-pass logit parity** (`--check-parity`, `< 1e-2` bf16).
- **Off-GPU stream ready:** `outputs/streams/exp2` (`7.0 GB`, `3,000,002,074` ref tokens; exact `40% ro_web / 32% en_edu / 18% code / 10% maths`; `ro_web` 3 passes, others 1 pass; held-out excluded) built locally in 15 min after a 3.4× exact `HeldoutExcluder` speedup.

---

## 4. Known Caveats & Next Steps

| Stage | Scope & Budget | Key Caveats / Gates |
|---|---|---|
| **Phase B — Exp 2 (Next)** | 4–5 × `150m` (`141.6M` body) runs on `3.0B` tokens (~4–5h on 8× H100, ~\$80–\$140); smoke + `--check-parity` gate first | Iso-data screening run: `128k` has ~28% rare tokens (`<1k` occ.) at 3B tokens, so Exp 2 is **provisional** only |
| **Phase C — Provisional Release** | Freeze winner in `tokenizer/frozen/<choice>/` (`PreTrainedTokenizerFast` 4.x/5.x compat), private upload to `rai-llm/rai-tokenizer` | Stays **private** (`status: provisional`); `--public` blocked until `status: final` + all sources `verified: true` |
| **Exp 5 — 500M Confirmation** | Test **top-2** vocabularies from Exp 2 at `500m` (~10B tokens) with S4 `ro_institutional` | **Fix `tokenizer/train.py` before `final` public freeze:** sequential alphabetical loading gave current `ro70` candidates `0% maths` (`16.3% code`, `13.6% en_edu`, `0% wiki/legal`); switch to explicit per-source quotas (~65% Ro web+wiki+legal, 20% En, 10% code, 5% maths/LaTeX) |
