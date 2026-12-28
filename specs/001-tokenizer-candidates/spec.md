# Feature Specification: Tokenizer candidates and the tokenizer gate report

**Feature Branch**: `main` (no git extension; the spec directory is the record)

**Created**: 2026-12-27

**Status**: Complete (28 December 2026)

**Input**: User description: "Tokenizer candidates: retrain 64k/96k/128k with the two-round normaliser, add a
script/language filter to the training sample, a 70% Romanian arm, and a curated held-out set with a
chars-per-token gate report vs Llama 3, Gemma 3, EuroLLM-9B. Workstream: Tokenizer. Depends on ADR 0002."

## Context *(mandatory)*

- **Workstream**: Tokenizer
- **Plan reference**: [docs/plan/prototype-2027.md](../../docs/plan/prototype-2027.md), experiment 2, first
  half (the CPU-only part: training candidates and scoring characters per token). The 150M bits-per-byte
  half is a later spec that depends on the `train/` configs spec.
- **Decisions it depends on**: ADR 0002 (byte-level BPE, normaliser, 128 special tokens, 64k/96k/128k,
  45–50% Romanian sample, the 20% gate on the curated set, open items on retraining, the script and
  language filter and the 70% arm); ADR 0001 (normalisation, CNP masking, decontamination); ADR 0006
  (the April gate's tokenizer condition); ADR 0007 (what stays private).
- **Supersedes**: none. The candidates in `artifacts/tokenizers/` made before 27 December 2026 are
  replaced, not edited: they used the earlier one-round normaliser.

## Experiment *(include if this work runs an experiment or a training run)*

- **Experiment**: 2, tokenizer sweep: training and characters-per-token scoring only
- **Question / hypothesis**: Byte-level BPE trained on a filtered sample that is 45–50% Romanian gives at
  least 20% fewer tokens than each of Llama 3, Gemma 3 and EuroLLM-9B's tokenizer on curated Romanian
  text at every candidate size. A 70% Romanian sample improves Romanian compression and loses some on
  English, by an amount we measure.
- **Decision it informs**: which candidates go on to the 150M runs, and whether the April gate's
  tokenizer condition can be met. The vocabulary size itself is decided later, on bits per byte
  (ADR 0002).
- **Arms**: vocabulary 64k, 96k and 128k × Romanian share 0.475 (default) and 0.70: six candidates.
  Everything else is held equal: the same filtered sample sources, normaliser, pre-tokeniser, special
  tokens, minimum frequency and character budget.
- **Metric**: characters per token and bytes per token per domain (Wikipedia, legal text, books; web
  reported separately; English reported for the share comparison); token reduction against each
  baseline, with a 95% paired-bootstrap interval over documents, per domain; round-trip failures;
  diacritics kept.
- **Pass / fail rule**: fixed now. The 20% bar is quoted from ADR 0002 and ADR 0006; the round-trip and
  diacritic conditions below are added by this spec (research R5) until ADR 0002 records them (tasks
  T029). A candidate passes the gate if, on
  the curated set (Wikipedia, legal text and books together), it needs at least 20% fewer tokens than
  **each** of Llama 3, Gemma 3 and EuroLLM-9B. Web text is not gated. Neurograf's 80k tokenizer is
  reported as a reference, not a target. Any round-trip failure or lost diacritic fails a candidate
  outright.
- **Budget**: CPU only; 0 H100-hours.
- **Run manifest**: next to each candidate: config, seed, the sample's sources and their data version,
  the character counts per source and per share, the filter settings and their drop counts, and the
  commit.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Retrain the candidates on a clean, filtered sample (Priority: P1)

A tokenizer contributor runs one command and gets six candidates (three sizes, two Romanian shares),
each trained with the current normaliser on a sample from which non-Romanian text in the Romanian part
has been removed, each with a manifest that lets anyone rebuild it.

**Why this priority**: every later step (the gate report, the 150M runs, the freeze) needs candidates
built with the current normaliser; the existing ones are stale.

**Independent Test**: on `tests/fixtures/`, train tiny candidates offline and check their special-token
IDs, normaliser behaviour, manifest contents and the filter's drop counts.

**Acceptance Scenarios**:

1. **Given** the Romanian sample and the English, code and maths files, **When** the contributor trains
   with sizes 64k, 96k and 128k and shares 0.475 and 0.70, **Then** six candidates are written, each
   under a name that gives its size and share, each with a manifest.
2. **Given** a Romanian sample that contains Cyrillic, German and Hungarian documents, **When** the
   sample is built, **Then** those documents are left out of the Romanian part, and the manifest gives
   how many documents and characters were dropped, and why.
3. **Given** a candidate, **When** its special tokens are read, **Then** the 128 special tokens hold IDs
   0–127 in the pinned order.
4. **Given** text with cedilla ş/ţ, decomposed diacritics or stacked marks, **When** a candidate encodes
   and decodes it, **Then** the result equals the text normalised by `rai.text.normalize`.

---

### User Story 2 - A curated held-out set for the gate (Priority: P1)

The team has a fixed held-out set of Romanian Wikipedia, legal text and books (plus web and English, for
reporting), which no candidate was trained on, so the gate is measured on text the tokenizer never saw.

**Why this priority**: the April gate is defined on this set; without it the gate cannot be measured.

**Independent Test**: build the set from fixture sources and check that no held-out document appears in
the training sample, and that each domain meets its minimum size.

**Acceptance Scenarios**:

1. **Given** the sources for each domain, **When** the held-out set is built, **Then** each domain holds
   at least its minimum number of characters, and a manifest lists each document's source, ID and
   licence.
2. **Given** the held-out set and the training sample, **When** the sample is built, **Then** no
   held-out document, and no near-duplicate of one, is in the sample.
3. **Given** the held-out set is rebuilt from the same sources and seed, **Then** it contains the same
   documents.

---

### User Story 3 - The tokenizer gate report (Priority: P1)

A reviewer, or the team at the gate, reads one report that says for each candidate whether it passes
the 20% gate against each baseline, per domain, with intervals, and how the 70% arm trades Romanian
against English.

**Why this priority**: this is the tokenizer condition of the April gate, and the input for choosing
which candidates go to the 150M runs.

**Independent Test**: run the report on the fixture held-out set with tiny candidates and a stub
baseline, and check its tables, pass/fail column and intervals.

**Acceptance Scenarios**:

1. **Given** six candidates, the three baselines and the Neurograf reference, **When** the report runs,
   **Then** it gives characters per token, bytes per token and token reduction against each baseline per
   domain, with a 95% paired-bootstrap interval over documents.
2. **Given** the results, **When** the report is written, **Then** each candidate is marked pass or fail
   by the rule above, curated set and web text are shown apart, and web is labelled "not gated".
3. **Given** a baseline that needs a Hugging Face login and none is available, **When** the report runs,
   **Then** it stops with a message naming the baseline and how to log in, rather than skipping it.

---

### User Story 4 - Property tests for the tokenizer's rules (Priority: P2)

The rules that must hold for every input are checked with Hypothesis on every candidate built from the
fixtures, so a change that breaks one fails `uv run pytest`.

**Why this priority**: the special-token IDs and the normaliser cannot be changed after the freeze; a
broken rule found later costs every checkpoint.

**Independent Test**: `uv run pytest tests/test_properties_tokenizer.py tests/test_properties_candidates.py
tests/test_properties_encode_raw.py tests/test_properties_tokenizer_sample.py`, offline.

**Acceptance Scenarios**:

1. **Given** any Unicode text, **When** a candidate encodes and decodes it, **Then** the invariants
   below hold.

### Edge Cases

- Romanian text: cedilla forms, decomposed diacritics, stacked marks, diacritic-free documents,
  documents mixing Romanian with a quoted Cyrillic passage (kept while other scripts are at most 5% of
  the letters; a longer Cyrillic passage drops the document, so Cyrillic does not enter the vocabulary).
- Romance and Germanic text that shares short words with Romanian (Italian, Spanish, Portuguese,
  French, English): dropped by the function-word check.
- Literal special-token strings in raw text (a page containing `<think>`): in the training sample they
  must be learned as ordinary text, not as the special token.
- Digits: long numbers, CNP-shaped numbers (already masked upstream), dates.
- Scale: a source that runs out before its share of the character budget; empty files; a Romanian share
  that cannot be met because the other files are too small (the run stops and says so).
- A baseline tokenizer that normalises differently: all texts are normalised once before scoring, as now.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: Training MUST build candidates for every combination of the requested sizes and Romanian
  shares in one run, with 64k/96k/128k and 0.475/0.70 as the experiment's set.
- **FR-002**: Training MUST use the tokenizer from `rai.tokenization` unchanged: its normaliser,
  pre-tokeniser, special tokens and chat template.
- **FR-003**: The Romanian part of the sample MUST pass a script and language filter that drops
  documents in which more than 5% of the letters are in a non-Latin script, or that are in a language
  other than Romanian; its thresholds are settings, recorded in the manifest, with document and
  character drop counts per reason.
- **FR-004**: The filter MUST NOT drop a document for missing diacritics, and MUST NOT change any text
  (constitution II).
- **FR-005**: Each candidate MUST be written with a manifest (config, seed, sources and data versions,
  characters per source, filter settings and drop counts, commit) and its name MUST give its size and
  share.
- **FR-006**: A curated held-out set MUST be built for Wikipedia, legal text and books, plus web and
  English for reporting, each with a minimum size, a document manifest and recorded licences.
- **FR-007**: The training sample MUST exclude every held-out document and its near-duplicates, using
  the decontamination of ADR 0001.
- **FR-008**: The gate report MUST score each candidate, the three baselines and the Neurograf reference
  (once its tokenizer is available as `tokenizer.json`; research R7) per domain; give token reduction against each baseline with 95% paired-bootstrap intervals over
  documents; mark pass or fail by the rule in this spec; and show web text apart, as not gated.
- **FR-009**: The gate report MUST be written both as a table a reviewer can read and as machine-readable
  results, with the manifest of the held-out set and candidates it used.
- **FR-010**: The books domain MUST come from Romanian Wikisource only: public-domain works, with
  Wikisource's transcriptions under CC BY-SA. No licensed or private books are used. (Clarified
  2026-12-27.)
- **FR-011**: The old candidates in `artifacts/tokenizers/` MUST NOT be scored or compared once the new
  ones exist; the report names the candidates it scored.

### Invariants *(include if a rule must hold for every input)*

- **INV-001**: For every candidate, the 128 special tokens have IDs 0–127 in the order of
  `rai.tokenization.special_tokens()`.
- **INV-002**: For every text, decoding a candidate's encoding (with `encode_raw`) gives
  `rai.text.normalize(text)`, for texts in which no letter carries more than `NORMALIZE_ROUNDS` (2)
  cedilla marks, and for every text already passed through `rai.text.normalize`.
- **INV-003**: For every text, the candidate never lowercases it and never removes, folds or adds a
  diacritic: the count of each Romanian diacritic after the round trip equals its count in the
  normalised text.
- **INV-004**: For every text that contains a literal special-token string, encoding it as ordinary text
  never yields a special-token ID.
- **INV-005**: For every run of digits, each digit is its own token.
- **INV-006**: For every document, the script and language filter keeps or drops it without changing
  its text, and a document kept once is kept again (the filter is deterministic).
- **INV-007**: For every held-out document of at least 6 words, no training-sample document contains
  its word sequence (13-word sequences for longer texts, ADR 0001); a shorter held-out document is
  excluded only where a sample document equals it.

### Data and licences *(include if the work adds or changes a source)*

- **Romanian Wikipedia** (held-out): Hub dump id to be fixed in the plan; CC BY-SA 4.0; `verified: false`
  until checked; no personal-data handling beyond CNP masking.
- **Romanian legal text** (held-out): the institutional source already in `configs/mix/prototype.yaml`;
  public-sector reuse, checked per publisher; CNP-masked upstream. Until it is crawled, Romanian
  Wikisource's legislation stands in (tasks T030; legislation is not protected by copyright, Law 8/1996
  art. 9).
- **Romanian books** (held-out): Romanian Wikisource (ro.wikisource.org) dump, id to be fixed in the
  plan; public-domain works, transcriptions under CC BY-SA 4.0 (attribution kept in the manifest);
  `verified: false` until checked; no personal data expected.
- **Romanian web** (held-out, reported only): our pipeline output; per-source licences (ADR 0001).
- **English** (held-out, reported only): from the files `data/fetch_other.py` fetches; licences as
  recorded there.

### Key Entities *(include if the work defines data)*

- **Candidate**: a trained tokenizer, identified by size and Romanian share, with its manifest.
- **Sample manifest**: sources, data versions, characters per source, filter thresholds, drop counts by
  reason, seed, commit.
- **Held-out set**: documents per domain, each with source, document ID, licence and character count.
- **Gate result**: per candidate, baseline and domain: characters per token, bytes per token, token
  reduction, its interval, round-trip failures, diacritics kept, pass or fail.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: All six candidates are rebuilt from the repository and the same data versions with
  identical vocabularies.
- **SC-002**: The gate report gives a pass or fail for every candidate against each of the three
  baselines on the curated set, each comparison with a 95% interval.
- **SC-003**: Zero round-trip failures and 100% of diacritics kept for every candidate on the held-out
  set.
- **SC-004**: Zero held-out documents found in any training sample.
- **SC-005**: The fixture version of the whole flow (filter, sample, train, report) runs offline inside
  `uv run pytest`, and the property tests run there too.
- **SC-006**: The share of non-Romanian documents in the Romanian part of the sample, measured on a
  manually checked sample of 200 documents, falls below 2%.

## Assumptions

- The training sample comes from the capped pipeline output (`outputs/sample/capped/`) and the files
  `data/fetch_other.py` fetches, as `tokenizer/train.py` already assumes.
- The character budget, minimum frequency and seed stay as in the current script unless the plan
  justifies a change; training is CPU-only and fits on one machine.
- The held-out set's manifests are committed. The Wikipedia and Wikisource texts may be committed too,
  since CC BY-SA allows it with attribution (so is the Wikisource legal stand-in); institutional legal and web texts stay in `artifacts/`, outside the
  repository and the Hub (ADR 0007).
- Minimum size per domain: 1M characters, enough for stable bootstrap intervals over documents; the plan
  may raise it.
- Baselines are scored by their Hugging Face tokenizers, which needs a login for gated models; no token
  is written to any file.
- Out of scope: the 150M bits-per-byte runs, the choice of vocabulary, the freeze and release, a Unigram
  arm, the affix diagnostic, and how pretraining data is tokenized (beyond INV-004 for the sample).

## Constitution notes

- None. The spec follows ADR 0002 as written; the 70% arm and the filter are ADR 0002's own open items.
