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

- [x] T018 Update `README.md` and `eval/README.md` tokenizer commands; run `uv run ruff check` and `uv run pytest` (232 passed at the time; 263 after Phase 8). ADR 0002's open items are closed when the real run's results land, not now
- [x] T019 Real run (quickstart steps 1–6), on the full pipeline output (2026-12-28). `configs/full.yaml`: FineWeb-2 and HPLT 2, 500,000 documents each, every stage including the cap: 741,476 documents, 2.53B characters in `outputs/full/capped`. English, code and maths from `data/fetch_other.py --chars en_edu=6.6e8 code=3.3e8 maths=1.65e8 --out corpora/other_full` (660M, 330M, 165M). Held-out set from `configs/tokenizer/heldout-full.yaml`: wiki 2,759 docs / 5.0M chars, legal 132 / 4.1M (Wikisource stand-in, T030), books 235 / 2.0M, web 1,526 / 5.0M, en 230 / 1.0M. Six candidates trained in 41 min, 6.4 GB peak, on the full 2B budget (ro48: 949M Romanian + 1,049M other; ro70: 1,399M + 599M). The Romanian part kept 697,716 documents and dropped 40,426 as held-out (200.5M chars, 8%; mostly web boilerplate sharing 13-word sequences with held-out web text, research R4), 1,889 non-Latin, 1,360 function-word, 85 LID; the other part dropped 687 as held-out. `reports/tokenizer/gate.{md,json}`, for the gate (Llama 3 and Gemma 3 from verified identical copies, T031): every candidate round-trips every document and keeps every diacritic; curated reduction vs Llama 3 / Gemma 3 / EuroLLM-9B: 64k-ro48 27.2 / 19.94 / 19.94% (**fail**); 64k-ro70 27.9 / 20.7 / 20.7%; 96k-ro48 30.0 / 23.0 / 23.0%; 96k-ro70 30.5 / 23.6 / 23.6%; 128k-ro48 31.7 / 24.8 / 24.8%; 128k-ro70 32.0 / 25.2 / 25.2% (all **pass**). Wikipedia alone is the hardest domain (15–21% vs EuroLLM-9B); on English the 70% arms lose 2.0–3.7 points of reduction against EuroLLM-9B relative to the 48% arms. Neurograf's 80k (T036) is 3.48 chars per token on the curated set, far behind on legal text (2.93): its vocabulary has no whitespace-run tokens, and the legal annexes are space-aligned tables (35,187 runs of 2+ spaces, 570k characters). The report's whitespace-collapsed check (reported, not gated) removes that layout effect: on the curated set the candidates then range from 5.5% more tokens than Neurograf (64k-ro48) to 1.8% fewer (128k-ro70), with 96k about level, so our lead over Neurograf is English and layout, not Romanian prose. Against the baselines the collapsed curated reductions move by under 0.5 points (64k-ro70: 20.6% vs Gemma 3, 20.2% vs EuroLLM-9B; 64k-ro48: 19.5%, 19.1%); the gate verdicts are unchanged. The local candidates moved to `artifacts/tokenizers_local_sample/`.
  Earlier, on the local sample (2026-12-27; its reports are superseded, `reports/tokenizer/gate.{md,json}` now holds the full run, and the candidates are in `artifacts/tokenizers_local_sample/`): steps 1–4 done, step 5 partial. Held-out set built with `configs/tokenizer/heldout-sample.yaml` (wiki 2,759 docs / 5.0M chars, books 237 / 2.1M, web 570 / 2.1M, en 230 / 1.0M; legal disabled, T030). Six candidates trained in 201 s, 1.9 GB peak, on one common budget of 136.7M characters (ro48: 64.9M Romanian + 71.7M other; ro70: 95.6M + 41.0M); the Romanian part kept 27,114 documents and dropped 1,805 as held-out (6.1M chars, mostly web boilerplate sharing 13-word sequences with held-out web text, research R4), 102 non-Latin, 66 function-word, 2 LID. Every candidate round-trips every held-out document and keeps every diacritic. The gate itself is not run: the baselines need `hf auth login` (T031) and legal is missing (T030); `reports/tokenizer/gate-interim.{md,json}` scored the candidates against the old `bpe-64k` and was marked not for the gate. Against EuroLLM-9B alone (`reports/tokenizer/gate-eurollm.{md,json}`, also not for the gate, both deleted on 2026-12-28 as superseded by the full run: Llama 3 and Gemma 3 return 403 until their licences are accepted), curated (wiki + books) reduction, 95% interval: 64k-ro48 16.7% [15.8, 17.5], 64k-ro70 17.6% [16.7, 18.5], 96k-ro48 19.98% [19.2, 20.7], 96k-ro70 20.8% [19.9, 21.6], 128k-ro48 21.9% [21.2, 22.6], 128k-ro70 22.6% [21.7, 23.3]; Wikipedia alone is 14–20%, books 22–28%; on English the 70% arms lose 3.5–5.7 points against the 48% arms. Full gate on all three baselines (`reports/tokenizer/gate.{md,json}`, not marked "not for the gate"; only the missing legal domain fails every candidate), curated reduction vs Llama 3 / Gemma 3 / EuroLLM-9B: 64k-ro48 25.0 / 17.2 / 16.7%; 64k-ro70 25.9 / 18.1 / 17.6%; 96k-ro48 28.0 / 20.4 / 19.98%; 96k-ro70 28.7 / 21.2 / 20.8%; 128k-ro48 29.7 / 22.4 / 21.9%; 128k-ro70 30.3 / 23.0 / 22.6%. EuroLLM-9B is the binding baseline. On wiki and books alone, 96k-ro70 and both 128k candidates clear 20% against all three (96k-ro70's EuroLLM interval reaches 19.9%); every candidate round-trips every document and keeps every diacritic

## Dependencies

T003–T004 → US2 (T005–T007) → US1 (T008–T013) → US3 (T014–T016); T017 after T003, T008, T009; T018 last.

## Phase 8: Convergence

Findings of `/speckit-analyze` and `/speckit-converge` (2026-12-27; 12 reviewers, every finding confirmed by
an adversarial verifier). Every task here is done in code, tests and this spec's documents unless marked open.

- [x] T020 Held-out config could not select legal or English text: add `where`/`exclude` on metadata and a per-domain `fraction`; point `en` at `corpora/other/en_edu/heldout.jsonl` (`fraction: 1.0`); Wikisource `20231201.ro` for books
- [x] T021 Held-out build: selection independent of file order; CNP masking; url/title kept; `verified` per domain; duplicate IDs and unmatched globs fail; every domain checked before any is written, directories moved into place; one manifest (with `created` and the commit) in both directories
- [x] T022 Candidate manifests record the held-out manifest hash and file hashes, licences per source, characters per source file, documents and characters dropped per reason for both parts, and the budget used
- [x] T023 One character budget for every share (`common_budget`), so the arms differ only in their Romanian share; documents that would overshoot a part are skipped; files are filtered once into a cache
- [x] T024 Filter: the first function-word list kept Italian, Spanish and English prose; words are now compared without diacritics and the list holds only words other languages do not use (threshold 0.01 after T035); fullwidth Latin counts as Latin; `--min-words-for-stop`; fixtures for each language
- [x] T025 `train.py` errors: `--ro-share` without `--other`, neither or both of `--heldout`/`--no-heldout`, two candidates with one name, missing files
- [x] T026 Gate: fail with no baselines or an incomplete curated set; the `curated` pseudo-domain is not double-counted; round trips and diacritics checked on every domain; markdown table of counts, bytes per token and checks; report embeds commit, input hashes, and held-out and candidate manifests; `--max-docs`, another gate or other baselines mark it "not for the gate"; empty domains and candidates without `manifest.json` exit 1; candidate globs expanded in Python
- [x] T027 Tests for T020–T026, property tests on candidates `train.py` builds (`tests/test_properties_candidates.py`), INV-006 on the sample and INV-007 on both parts
- [x] T028 Spec (FR-003 5% rule, INV-002 rounds, INV-007 short texts, FR-008 Neurograf), research R2–R7, data model, CLI contract, quickstart, README commands and `docs/decisions/sources.md` updated; `uv run ruff check` and `uv run pytest` (263 passed)
- [x] T032 Second review (8 agents, 26 of 27 findings confirmed): held-out exclusion requires every domain the manifest lists and one build; an empty sample or a non-positive budget is an error; fallback IDs are relative to the repository root and 0 is an ID; every glob must match; both held-out directories are swapped in together with the old set restored on failure, and must differ; a unique sample cache per run; config errors print `error:`
- [x] T033 Gate: a name in two roles or a domain named `curated` is an error; candidates need `tokenizer.json`; markdown header and the no-candidate case fixed; the CLI test no longer compares a candidate with itself
- [x] T034 Tests that could not fail: INV-005 checked on the candidates' pre-tokeniser, INV-004 on candidates, the 13-word window and the short-text negative case, round-trip and diacritic failure reasons; mutation-checked (digit grouping and a disabled 13-gram window now fail); 278 passed
- [ ] T029 [drafted; team decision on 20 January] ADR 0002's Gate bullet now states the point-estimate rule, the round-trip and diacritic conditions, the three-domain requirement and the Wikisource legal stand-in, with a decision-log entry; the team confirms or changes it. What the choice changes, on the full-run report: gating on the point estimate passes five candidates (64k-ro48 fails at 19.94%); gating on the interval's lower bound fails both 64k candidates (64k-ro70: 18.6% vs Gemma 3, 18.8% vs EuroLLM-9B) and passes all four at 96k and 128k (lowest lower bound 20.9%, 96k-ro48 vs Gemma 3). Only 64k-ro70 changes verdict, and experiment 2 picks the vocabulary in either case
- [x] T030 Legal domain: Romanian Wikisource's legislation stands in (user decision, 2026-12-27), provisional until the institutional crawl exists. Held-out domains select by a regex on a field (`match` / `exclude_match`, `re.search`); legal = 132 titles matched by the `legislation` pattern in `configs/tokenizer/heldout-full.yaml` (constitutions, laws and their annexes, decrees, EU treaties, the Chamber's rules), books = the rest of Wikisource, disjoint by construction. Left out on reading: folk tales (Legenda…), literary pieces, political declarations and proclamations, the Acts of Union and abdication; the Ottoman capitulations are kept. Legal is committed in `eval/tokenizer/` (public Wikisource text)
- [x] T031 Baselines: Llama 3 and Gemma 3 access was still pending (403), so they load from ungated copies with `--baseline NAME=SOURCE` (`NousResearch/Meta-Llama-3-8B`, `axolotl-mirrors/gemma-3-4b-pt`); the CLI checks every tokenizer file of a copy against the hashes the Hub publishes for the official repo (also for gated repos), and both are identical, so the report is for the gate. EuroLLM-9B loads directly
- [x] T037 Closed without a rerun (user decision, 2026-12-28): `reports/tokenizer/gate.json` records, under `baseline_sources`, that every tokenizer file of `NousResearch/Meta-Llama-3-8B` @ 315b200 matches `meta-llama/Meta-Llama-3-8B` @ 8cde5ca and every file of `axolotl-mirrors/gemma-3-4b-pt` @ 8b15dff matches `google/gemma-3-4b-pt` @ cc012e0, by the sha256 the Hub publishes for the official repos; a rerun on the official repos would score identical files. If a copy changes or disappears, the check fails and the gate refuses to run
- [ ] T035 [open: a person confirms the labels] SC-006: 200 documents of the local sample labelled (two AI agents each, not people), plus 150 low-scoring ones; 0 of 181 kept documents are non-Romanian; `--min-stop-share` lowered to 0.01 (research R2); IDs and labels in `reports/tokenizer/sc006_labels.json`. A third check (Claude, 2026-12-28, on the first 220 characters of each of the 350 documents) agrees with every label: 0 non-Romanian among the 180 documents the filter keeps from the random 200; among the 150 low-scoring ones, the 3 non-Romanian documents and 1 mixed one fall below the 0.01 threshold, and 6 mixed spam pages (Romanian with English, Italian, Russian or Punjabi parts) sit above it and are kept. Still an AI check: a person confirms with `outputs/sample/sc006_review.tsv` (local, gitignored: labels, filter outcome and the first 600 characters of each document, with a blank `person_verdict` column)
- [x] T036 Neurograf reference: `tokenizer/neurograf_to_json.py` reads `tokenizer.pkl` (Neurograf/Neurograf-160M-Base @ 5102ddf) with a restricted unpickler after an opcode check (only `tiktoken.core.Encoding`, NEWOBJ and BUILD), converts the ranks to `artifacts/references/neurograf-80k/tokenizer.json`; 0 mismatches against a rank-based BPE on every wiki, books and legal document (2,759 + 235 + 132); tests in `tests/test_neurograf_convert.py` (merge order mutation-checked). A second session found it identical to `Neurograf/Neurograf-6B-Instruct`'s own `tokenizer.json` (vocabulary, all 190,362 merges, special tokens, encodings)
