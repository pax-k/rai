# Post-Training Pipeline (`posttrain/`)

Config-driven SFT and DPO preparation and training pipeline for Rai. Every model ID, dataset path,
endpoint URL, licence, and hyperparameter lives in a YAML recipe under `configs/posttrain/`.

## Stages

```text
External datasets / GitHub SDG tools (sdg_hub, curator, DataDesigner, distilabel, synthetic-data-kit)
   │                                           or built-in `posttrain/generate.py`
   ▼
posttrain/ingest.py  (optional standalone format conversion -> canonical JSONL)
   ▼
posttrain/audit.py   (optional read-only, content-minimizing SFT audit: strict JSON, NFC/cedilla,
                      read-only PII flags, MinHash near-dup, 3-tier & blind G4 overlap, pilot rubric & IAA)
   ▼
posttrain/judge.py   (optional deterministic filter + rubric judge / DPO preference pairing)
   ▼
posttrain/prepare.py (mandatory gate: text.py NFC/comma-below/full mask_pii, licence check,
                      dedup + optional MinHash near-dedup, exact + folded + blind G4 decontam,
                      template & length check, split)
   ▼
posttrain/train.py   (config-driven TRL SFT or DPO, LoRA or full, HF + vLLM compat export)
```

For G4 private evaluation sets, build a shareable raw-text-free blind contamination index with:

```bash
uv run python posttrain/build_decontam_index.py \
  --input eval/private/ro_gsm8k.jsonl --text-keys question answer \
  --out outputs/decontam/ro_gsm8k.blind_index.json
```

See [docs/sft-toolkit-interop.md](../docs/sft-toolkit-interop.md) for interoperability with
`Romanian-AI-Initiative/sft-quality-toolkit`.

Or run all configured stages in one command with `posttrain/pipeline.py`:

```bash
# Offline smoke test (no GPU, no network)
uv run python posttrain/pipeline.py configs/posttrain/smoke.yaml --dry-run

# Full SFT or DPO recipe (install optional posttrain extra first: uv sync --extra posttrain)
uv run --extra posttrain python posttrain/pipeline.py configs/posttrain/<your-recipe>.yaml --strict-release
```

## Bringing in external or synthetic data

1. **Third-party GitHub generators** (`Red-Hat-AI-Innovation-Team/sdg_hub`, `NVIDIA-NeMo/DataDesigner`,
   `bespokelabsai/curator`, `argilla-io/distilabel`, `meta-llama/synthetic-data-kit`,
   `Lexsi-Labs/CuratorKIT`): export to JSONL/Parquet and point a `sources:` entry in your YAML
   recipe at it using `format: qa | messages | sharegpt | alpaca | dpo_strings | canonical` (plus
   optional `column_map:`).
2. **Built-in OpenAI-compatible generator:** configure a `generate:` block in your recipe YAML
   pointing at any local or remote `/v1/chat/completions` server and run `posttrain/generate.py`
   (or `posttrain/pipeline.py`). Resumable by deterministic record ID.
3. **Curated local JSONL:** add directly under `sources:` with `format: canonical` and optional
   `repeat:` multiplier.
