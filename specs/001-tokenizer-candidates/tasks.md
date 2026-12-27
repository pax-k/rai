---
description: "Tasks for spec 001: tokenizer candidates and the tokenizer gate report"
---

# Tasks: Tokenizer candidates and the tokenizer gate report

**Input**: [spec.md](spec.md), [plan.md](plan.md), [research.md](research.md), [data-model.md](data-model.md), [contracts/cli.md](contracts/cli.md)

**Tests**: required (constitution VIII; spec User Story 4 and SC-005).

## Format: `[ID] [P?] [Story] Description`

## Phase 1: Setup

- [x] T001 [P] Add fixtures in `tests/fixtures/tokenizer/`: `ro.jsonl` (Romanian with and without diacritics, cedilla forms, a literal `<think>`), `foreign.jsonl` (Cyrillic, German, Hungarian, Romanian quoting a short Cyrillic passage), `other.jsonl` (English, code), `wiki.jsonl` and `books.jsonl` (held-out sources)
- [x] T002 [P] Add `configs/tokenizer/heldout.yaml` with the dump IDs and licences from research R3

## Phase 2: Foundational

- [x] T003 Add `encode_raw(tok, text)` to `src/rai/tokenization.py` (research R1)
- [x] T004 Create `src/rai/tokenizer_sample.py` with `iter_docs` (id, text, metadata from parquet/jsonl/txt) and `file_sha256`, `git_commit`

## Phase 3: User Story 2 – curated held-out set (P1)

- [x] T005 [US2] `select_heldout` and `build_heldout` in `src/rai/tokenizer_sample.py`: deterministic selection by `stable_fraction`, min/max chars, normalised texts, licence required, manifest
- [x] T006 [US2] `tokenizer/heldout.py` front-end per contracts/cli.md
- [x] T007 [P] [US2] Tests in `tests/test_tokenizer_sample.py`: deterministic rebuild, min-chars failure, missing licence failure, public/private split

## Phase 4: User Story 1 – filtered sample and candidates (P1)

- [x] T008 [US1] `romanian_reject_reason` and `FilterStats` in `src/rai/tokenizer_sample.py` (research R2)
- [x] T009 [US1] `HeldoutExcluder` (13-gram via `rai.steps.Decontaminator`, exact match for short docs) in `src/rai/tokenizer_sample.py` (research R4)
- [x] T010 [US1] `build_sample`: filtered Romanian part, excluded held-out, character budgets per share, interleaving, counts; fail when `--other` cannot fill its share
- [x] T011 [US1] Rewrite `tokenizer/train.py`: sizes × shares, names per research R6, `manifest.json`, special-token ID check at save
- [x] T012 [P] [US1] Tests in `tests/test_tokenizer_sample.py` for the filter on the fixtures and the exclusion
- [x] T013 [US1] End-to-end fixture test in `tests/test_tokenizer_scripts.py`: two shares × one tiny size, identical vocabularies on rebuild, manifest contents

## Phase 5: User Story 3 – gate report (P1)

- [x] T014 [US3] `src/rai/tokenizer_gate.py`: per-document counts, domain scores, paired bootstrap, curated pooling, pass/fail, markdown
- [x] T015 [US3] Rewrite `tokenizer/chars_per_token.py` per contracts/cli.md (domains, baselines, references, exit 2 on a baseline that will not load)
- [x] T016 [US3] Tests in `tests/test_tokenizer_scripts.py`: report on fixture tokenizers, pass/fail by rule, web marked not gated, exit 2 on missing baseline

## Phase 6: User Story 4 – property tests (P2)

- [x] T017 [P] [US4] Add INV-004 (literal special tokens via `encode_raw`) in `tests/test_properties_encode_raw.py`; INV-006 (filter leaves text unchanged, deterministic, ignores diacritics) and INV-007 (held-out text never in the sample) in `tests/test_properties_tokenizer_sample.py`

## Phase 7: Polish

- [x] T018 Update `README.md` and `eval/README.md` tokenizer commands; run `uv run ruff check` and `uv run pytest` (232 passed). ADR 0002's open items are closed when the real run's results land, not now
- [ ] T019 Real run (quickstart steps 1–6): out of scope for this session; needs downloads and hours of CPU

## Dependencies

T003–T004 → US2 (T005–T007) → US1 (T008–T013) → US3 (T014–T016); T017 after T003, T008, T009; T018 last.
