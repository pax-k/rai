# Implementation Plan: Tokenizer candidates and the tokenizer gate report

**Branch**: `main` (spec directory `001-tokenizer-candidates`) | **Date**: 2026-12-27 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/001-tokenizer-candidates/spec.md`

## Summary

Rebuild the six tokenizer candidates (64k/96k/128k × 47.5%/70% Romanian) with the current normaliser,
on a sample whose Romanian part passes a script, language-ID and stop-word filter and from which a
committed held-out set is excluded; then score them against Llama 3, Gemma 3 and EuroLLM-9B per domain
with paired-bootstrap intervals and a pass/fail column for ADR 0002's 20% gate. Shared logic goes in
`src/rai/`; the three scripts in `tokenizer/` stay thin. See [research.md](research.md).

## Technical Context

**Language/Version**: Python ≥3.12 (`pyproject.toml`)

**Primary Dependencies**: `tokenizers` 0.23 (training, `encode_special_tokens`), `transformers`
(baselines), `pyarrow` via datatrove (parquet), `pyyaml`; no new dependencies

**Storage**: files: jsonl for held-out sets, `tokenizer.json` + manifests for candidates, json and
markdown for reports

**Testing**: `pytest` + `hypothesis`, offline on `tests/fixtures/` (new `tests/fixtures/tokenizer/`)

**Target Platform**: one Linux or macOS machine, CPU only

**Project Type**: library (`src/rai/`) with command-line front-ends (`tokenizer/`)

**Performance Goals**: a 2e9-character training run per candidate in a few hours on one machine; the
filter adds a linear pass over the sample

**Constraints**: offline tests; no text is changed by the filter; no secrets written; held-out texts of
restricted licence stay out of git

**Scale/Scope**: six candidates; held-out set of 1–5M characters per domain

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | Status | How |
|---|---|---|
| I. `docs/` first | Pass | Follows ADR 0002 as written; no decision changes. ADR 0002's open items on retraining, the filter and the 70% arm are closed by this work; that edit lands with the results. |
| II. Romanian kept as written | Pass | Filter never edits text and ignores diacritics (FR-004, INV-006); normalisation is `rai.text.normalize` only. |
| III. Tokenizer contract frozen | Pass | `rai.tokenization` unchanged except a new `encode_raw` helper; special-token IDs checked at save and in tests (INV-001). Not frozen yet: freeze is a later spec. |
| IV. Personal data and eval sets | Pass | Legal held-out text is CNP-masked upstream and stays in `artifacts/`; held-out set is decontaminated out of the sample (INV-007). No tokens written. |
| V. Licences recorded | Pass | Every held-out domain records source and licence; build fails without one. |
| VI. Reproducible | Pass | Manifests record settings, input hashes and commit; config in `configs/tokenizer/heldout.yaml`; commands use `uv run`. |
| VII. Fair comparisons | Pass | Same normalised texts for every tokenizer; paired-bootstrap 95% intervals; gate fixed before results. |
| VIII. Tests and property tests | Pass | Property tests for INV-001 to INV-007; fixture end-to-end test inside `uv run pytest`. |

Post-design re-check: unchanged, all pass.

## Project Structure

### Documentation (this feature)

```text
specs/001-tokenizer-candidates/
├── spec.md
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/cli.md
├── checklists/requirements.md
└── tasks.md
```

### Source Code (repository root)

```text
src/rai/
├── tokenization.py        # + encode_raw (R1)
├── tokenizer_sample.py    # new: filter, held-out selection and exclusion, sample building, manifests
└── tokenizer_gate.py      # new: scoring, paired bootstrap, pass/fail, report rendering

tokenizer/
├── heldout.py             # new front-end
├── train.py               # sizes × shares, filter, exclusion, manifest
└── chars_per_token.py     # domains, baselines, gate report

configs/tokenizer/heldout.yaml   # new
eval/tokenizer/                  # committed held-out texts (wiki, books) and manifest; filled by the real run

tests/
├── fixtures/tokenizer/          # ro, foreign, other, heldout fixtures
├── test_tokenizer_sample.py     # new
├── test_tokenizer_scripts.py    # new: end-to-end on fixtures
├── test_properties_encode_raw.py # new: INV-004
└── test_properties_tokenizer_sample.py # new: INV-006, INV-007
```

**Structure Decision**: library logic in `src/rai/` (constitution: scripts stay thin), front-ends in
`tokenizer/`, consistent with `data/` and `eval/`.

## Complexity Tracking

None.
