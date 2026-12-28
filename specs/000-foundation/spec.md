# Record 000: Foundation, built before Spec Kit

**Created**: 2026-12-28

**Status**: Delivered (recorded after the fact)

This is a dated record, not a Spec Kit run. The scaffold and the data-pipeline core were built
on 27 December 2026, before Spec Kit was adopted
([ADR 0008](../../docs/adr/0008-development-process.md)). This file states what that work set up, so
later specs can link it the way they link any delivered spec. It has no plan or task list, and it is
not rewritten: a change to anything here gets a new spec, as the constitution's flow-forward rule
requires. Roadmap items: F0 and D0 in [docs/roadmap.md](../../docs/roadmap.md).

## Context

- **Workstream**: Infrastructure, Data
- **Plan reference**: none (precedes the [prototype plan](../../docs/plan/prototype-2027.md) experiments;
  provides the instrument for experiment 1)
- **Decisions it depends on**: ADR 0001 (data pipeline), ADR 0002 (tokenizer definition and special
  tokens), ADR 0003 (evaluation harness), ADR 0006 (mix format)
- **Supersedes**: none

## What it set up

### Project

- uv project `rai`, Python 3.12, src layout, `uv.lock` committed. Runtime: datatrove, tokenizers,
  transformers, huggingface-hub, pyyaml, spacy, trafilatura. Extra `eval`: lm-evaluation-harness (pulls
  torch). Group `dev`: pytest, hypothesis, ruff.
- Shared code in `src/rai/`; scripts in `data/`, `tokenizer/`, `eval/` and `tools/` are thin front-ends
  to it (constitution, Scope).
- `outputs/`, `artifacts/` and `corpora/` are gitignored; runs write there.

### Data pipeline core (`data/pipeline.py`, `src/rai/steps.py`, `src/rai/text.py`)

| Stage | What it does |
|---|---|
| prepare | Reads Hub datasets, Parquet or JSONL per source; standard metadata (source, URL, canonical URL, domain, date, crawl); normaliser (NFC, cedilla to comma-below, case and diacritics kept); CNP masking for valid codes only; GlotLID language filter; diacritic, cedilla and lexical signals |
| dedup | MinHash across all prepared sources together, before quality filtering, keeping cluster IDs |
| filter | Line filter, Gopher and FineWeb-quality heuristics with Romanian stop words, decontamination against evaluation items (inert until items exist), e-mail and IP masking |
| cap | At most 1% of filtered characters per domain, deterministic per document |
| overlap | Cross-source overlap report (`data/overlap.py`), the instrument of experiment 1 |

Configs: `configs/smoke.yaml` (offline, fixtures) and `configs/sample.yaml` (20,000 documents per source).
`configs/full.yaml` (500,000 per source) came later, with spec 001 (`5f87d04`). `data/lexical.py` fits Heaps' law per source.

### Tokenizer definition (`src/rai/tokenization.py`)

Byte-level BPE definition, normaliser shared with the pipeline, 128 special tokens with fixed IDs, ChatML
chat template with tools and reasoning, and `encode_raw` for literal special-token strings in raw text.
The candidates and the gate are spec 001's work.

### Mix, evaluation and costs

- `configs/mix/prototype.yaml` and `src/rai/mix.py`: sources with licences, main and anneal stages,
  validation and token budgets (`data/mix.py`).
- `eval/run.py` and `eval/suites.yaml`: lm-evaluation-harness with fixed settings; English suites ready,
  Romanian tasks `todo`.
- `tools/costs.py`: the only source of H100-hour figures, writing `docs/inventory/cost-estimates.csv`.
- `data/fetch_other.py`: English, code and maths samples for the tokenizer.

### Tests and tooling

- Offline pytest suite on `tests/fixtures/`, with Hypothesis property tests for CNP masking,
  normalisation, line filtering and URLs, mix validation, decontamination and special-token IDs.
- Colab notebooks (`notebooks/smoke.ipynb`, `notebooks/eval_baseline.ipynb`), committed without outputs
  (checked by `tests/test_notebooks.py`).
- Spec Kit 1.5.0 for Claude Code, the constitution and the project's spec template override.

## Commits

| Commit | Change |
|---|---|
| `cb94be7` | Scaffold: pipeline, tokenizer definition, mix, evaluation runner, ADRs 0001–0003, first tests |
| `442541a` | Standard source metadata before mixing sources |
| `5e81add` | Strategy documents ported into `docs/`; `tools/costs.py` and its test |
| `2a17ded` | Shuffled source files in the sample run; HPLT crawl metadata |
| `0c64f45` | Colab notebooks; evaluation extra fixed |
| `4738f8e` | Cedilla, per-diacritic and Heaps signals in prepare |
| `6febd20` | `data/fetch_other.py` |
| `1a4f67d` | Line filter, domain cap and decontamination |
| `b02671d` | Package renamed from `rollm` to `rai` |
| `6860cc1` | Two-round normaliser, Hypothesis property tests, Spec Kit and the constitution (ADR 0008) |

## What it left open

Listed with roadmap IDs in [docs/roadmap.md](../../docs/roadmap.md): no CI or licence file (F2), no
shared run manifest (F1), uncalibrated thresholds (D1), single-machine execution (D3), decontamination
with no evaluation items to read (E7), and nothing under `train/` (phase 5).
