# SFT Dataset Quality & `sft-quality-toolkit` Interoperability Guide

This document defines the technical boundary, shared zero-dependency code, training format
contract, blind G4 decontamination format, and Karina Issue #2 rubric/IAA integration between
[`pax-k/rai`](https://github.com/pax-k/rai) and
[`Romanian-AI-Initiative/sft-quality-toolkit`](https://github.com/Romanian-AI-Initiative/sft-quality-toolkit).

---

## 1. Two-Stage Responsibility Boundary

```mermaid
flowchart LR
    RAW["Human Pilot JSONL"] --> AUDIT["sft-quality-toolkit / posttrain/audit.py (Read-Only Gate)"]
    G4["G4 Private Eval Sets"] --> IDX["posttrain/build_decontam_index.py"]
    IDX -->|"Opaque .blind_index.json"| AUDIT
    IDX -->|"Opaque .blind_index.json"| PREP["rai posttrain/prepare.py (Training Gate)"]
    AUDIT -->|"Accepted JSONL + Audit & IAA JSON"| PREP
    SHARED["Zero-Dep Stdlib Core: rai/text.py + rai/posttrain/quality.py + Golden Vectors"] -.->|"Sync / Vendor"| AUDIT
    SHARED --> PREP
    PREP -->|"train.jsonl + val.jsonl + manifest.json"| TRAIN["posttrain/train.py (TRL SFT/DPO)"]
```

| Responsibility | `sft-quality-toolkit` (G2 / G4 / G6) | `pax-k/rai` (Pretraining + Post-Training) |
| --- | --- | --- |
| Read-only JSONL audit, strict JSON hygiene, bounded reports | **Owner** (never modifies input or echoes raw text/PII) | Also available via `posttrain/audit.py` + `iter_jsonl(strict=True)` |
| NFC & cedilla → comma-below (`ş/ţ` → `ș/ț`) | Read-only flagging (`normalize(s) != s`, `cedilla_count(s) > 0`) | Destructive normalization in `prepare.py` & `data/pipeline.py` |
| Romanian PII (CNP, IBAN MOD-97, RO phone, email) | Read-only flagging (`detect_pii` / `find_pii`, zero raw values in report) | Defense-in-depth masking (`mask_pii`) in `prepare.py` |
| Deduplication | Exact SHA-256 + normalized prompt + stdlib `MinHashLSH` (1k–100k SFT) | Exact prompt dedup + optional `MinHashLSH` in `prepare.py`; `datatrove` MinHash for web pretraining |
| Contamination / Eval overlap | 3-tier overlap (exact, prompt, 13-gram exact + diacritic-folded) + G4 blind index | Exact + folded n-gram & G4 blind index drop gate in `prepare.py` & `steps.py` |
| Review rubric & IAA (Issue #2) | **Owner** (metadata, 1–5 rubric rules, Δ ≥ 2 escalations, κ / α) | Enforces `strict_release` + optional `validate_pilot_rubric` before training |
| Format adapters, tokenizer, chat template, TRL training | Canonical `messages` (+ optional I/O adapter) | All adapters (`sharegpt`, `alpaca`, `qa`, `dpo_strings`), `chat_template.jinja`, `max_seq_len`, TRL SFT/DPO |

---

## 2. Zero-Dependency Sync Manifest (for `sft-quality-toolkit`)

To keep `sft-quality-toolkit` at `dependencies = []` and `requires-python = ">=3.10"` (without
pulling in `rai`'s ML dependencies such as `datatrove`, `transformers`, `pyarrow`, `spacy`), the
following files in `pax-k/rai` are enforced by an automated AST test to use **Python stdlib only**:

| File in `pax-k/rai` | What to reuse / sync |
| --- | --- |
| [`src/rai/text.py`](../src/rai/text.py) | `normalize()`, `cedilla_count()`, `diacritic_stats()`, `diacritic_rate()`, `diacritic_letter_counts()`, `fold_diacritics()`, `ngram_words()`, `word_ngrams()`, `is_valid_cnp()`, `is_valid_iban()`, `find_pii()`, `detect_pii()`, `mask_pii()` |
| [`src/rai/posttrain/quality.py`](../src/rai/posttrain/quality.py) | `MinHashLSH`, `BlindDecontamIndex`, `PilotRubricConfig`, `validate_pilot_record()`, `compute_iaa()`, `audit_sft_jsonl()` |
| [`tests/fixtures/posttrain/ro_text_golden_vectors.json`](../tests/fixtures/posttrain/ro_text_golden_vectors.json) | Shared cross-repo parity test vectors (NFC, precomposed/decomposed/stacked cedillas, PII true & false positives, diacritic folding, word n-grams, accepted & defective pilot fixtures) |

> **Why `rai.text.normalize()` & `cedilla_count()` matter for `audit.py`:**
> `audit.py` v0.1.2 checks `any(c in content for c in "ŞşŢţ")`, which misses decomposed cedillas
> (`s + U+0327`) and stacked combining cedillas (`ş + U+0327`). `cedilla_count()` normalizes to NFC
> first, and `normalize()` fixes stray combining cedillas so repeated normalization is idempotent.

---

## 3. Training Team Specifications (Target Model, Tokenizer, Chat Template)

Answering Mihai's request for training specifications:

* **Canonical SFT format:** JSONL with `messages` list (compatible with TRL, OpenAI, and Karina's Issue #2).
  * `license` (US spelling in public pilot JSONL) is accepted seamlessly by `rai.posttrain.ingest` alongside `licence`; explicit `null` or empty values fail closed and never inherit a fallback source licence.
* **Roles & extended message fields:**
  * Allowed roles: `system`, `user`, `assistant`, `tool`.
  * Optional reasoning field on `assistant` turns: `reasoning_content: str` (rendered inside `<think>...</think>`).
  * Optional tool calling: top-level `tools: list[dict]`, assistant `tool_calls: list[{"name", "arguments"}]` (rendered inside `<tool_call>...</tool_call>`), and tool replies as `{"role": "tool", "content": "..."}` (rendered inside `<tool_response>...</tool_response>`).
  * **Multimodal:** Text-only for the current SFT pilot; no multimodal content-part array schema is required in v1.
* **Chat template:** [`src/rai/chat_template.jinja`](../src/rai/chat_template.jinja) — ChatML (`<|im_start|>role\n...<|im_end|>`), with Romanian tool-use system instruction and assistant-only loss masking (`posttrain/train.py`).
* **Tokenizer normalization alignment:** Frozen Romanian-first BPE candidates (`64k / 96k / 128k`, see [ADR 0002](adr/0002-tokenizer.md)) expect NFC + comma-below (`ș`/`ț`) input matching `rai.text.normalize()`.

---

## 4. G4 Blind Decontamination Index Format (v1)

To check overlap against private G4 benchmarks (e.g., `ro_gsm8k` or unpublished Romanian pilot test
sets) without exposing raw test items to contributors or training pipelines, build an opaque
`.blind_index.json` file with:

```bash
uv run python posttrain/build_decontam_index.py \
  --input eval/private/ro_gsm8k.jsonl \
  --text-keys question answer \
  --n 13 --min-words 6 \
  --out outputs/decontam/ro_gsm8k.blind_index.json
```

Format (`format_version: 1`, `algorithm: "blake2b-128"`):
* `conversation_hashes`: 128-bit BLAKE2b digests of exact ordered conversation turns (Tier 1).
* `prompt_hashes`: 128-bit digests of NFC + comma-below + casefold + whitespace-collapsed prompt turns (Tier 2).
* `exact_ngrams` & `folded_ngrams`: maps of `k -> [hex_digests]` covering `n`-word sequences (default `13`) plus whole-sequence digests for short items with `min_words <= len(words) < n` (default `6`) on both normalized and diacritic-folded text (Tier 3).
* `salt_id`: empty for public community G4 indexes, or a 4-byte fingerprint if G4 uses a private salt for internal CI.
* **Zero raw benchmark text is ever written to the index.**

Consume the index in both the read-only auditor and `rai`'s training gate:

```bash
# Read-only audit (exit 1 on overlap)
uv run python posttrain/audit.py pilot_sft.jsonl \
  --blind-index outputs/decontam/ro_gsm8k.blind_index.json \
  --pilot-rubric --near-dedup

# In a rai posttrain recipe YAML:
# prepare:
#   blind_decontam_paths:
#     - outputs/decontam/ro_gsm8k.blind_index.json
```

---

## 5. Karina Issue #2 Rubric & IAA Rules Implemented

`validate_pilot_record()` and `compute_iaa()` in [`src/rai/posttrain/quality.py`](../src/rai/posttrain/quality.py) implement:

* **Required pilot metadata:** `schema_version`, `id`, `language`, `domain`, `source`, `license` (default allowlist `CC-BY-4.0`, `CC0-1.0`), `author`, `creation_method`, `requires_specialist`, `review_status`, `reviews`. Controlled vocabularies for `domain`, `source`, and `creation_method` are configurable allowlists once G2/G6 freeze them.
* **Review statuses & thresholds:** `pending` (allows `reviews: []`), `needs_revision` (effective min score = 3), `accepted` (all 4 criteria ≥ 4, `specialist_approved: true` when `requires_specialist: true`, zero eliminatory flags), `rejected` (min score ≤ 2 or eliminatory flag in `{factual_error, ai_generated, pii, copyright}`).
* **Reviewer integrity & calibration:** blocks self-review (`reviewer_id == author`), blocks duplicate reviewers, applies Karina's 2-reviewer rule ($\Delta \le 1 \Rightarrow \min$; $\Delta \ge 2 \Rightarrow$ flags `REVIEWER_DISAGREEMENT_NEEDS_TIEBREAKER` until a 3rd tie-breaker resolves it), and defaults to fail-closed on single-reviewer eliminatory flags.
* **IAA report (`compute_iaa`):** exact agreement, within-1 agreement, $\Delta \ge 2$ escalation record IDs, eliminatory disagreement record IDs, Cohen's $\kappa$ (unweighted & quadratic-weighted), and Krippendorff's $\alpha$ (nominal & ordinal across arbitrary $k \ge 2$ raters).
