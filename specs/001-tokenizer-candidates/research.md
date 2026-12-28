# Research: Tokenizer candidates and the tokenizer gate report

Date: 2026-12-27. Checked against `tokenizers` 0.23.3, `datatrove` 0.11.0 in `uv.lock`. Revised the same
day after `/speckit-analyze` and `/speckit-converge` (tasks.md, Phase 8).

## R1. Literal special-token strings (INV-004)

- **Finding** (run locally): a trained tokenizer encodes the literal text `<think>` in raw input as the
  special token's ID, even with `add_special_tokens=False`. Setting `Tokenizer.encode_special_tokens =
  True` encodes it as ordinary bytes and decodes back to the same text. The flag is **not** saved in
  `tokenizer.json`. Training learns `<think>` as ordinary text whether or not the flag is set.
- **Decision**: every place that encodes raw text (the gate report now; pretraining tokenization later)
  goes through one helper, `rai.tokenization.encode_raw`, which sets the flag for that call only. The
  flag is never saved, because chat templates need the special tokens matched.
- **Alternatives**: escaping the strings in the text (changes the text, breaks constitution II);
  removing them (same).

## R2. Script and language filter for the Romanian part of the sample (FR-003, FR-004)

- **Decision**: a pure function `rai.tokenizer_sample.romanian_reject_reason(text, metadata)` with three
  checks, in order, each a setting recorded in the candidate manifest:
  1. `non_latin`: more than `max_non_latin` (0.05) of the letters are not Latin script. Fullwidth and
     other compatibility Latin letters count as Latin. Romanian needs no other script, so a Cyrillic line
     inside a Romanian document drops it; a two-letter quote does not.
  2. `lid`: when the document carries datatrove's `language`/`language_score` metadata (GlotLID, from the
     prepare stage), the language is not `ron` or the score is below `min_lid_score` (0.80, stricter than
     the pipeline's 0.65, which lets mixed documents through).
  3. `stop_words`: on documents of at least `min_words_for_stop` (20) words, the share of words in
     `RO_FILTER_WORDS` is below `min_stop_share` (0.01). The list holds Romanian function words whose
     diacritic-free forms other languages do not use (din, pe, care, pentru, sunt, fost, sau, lui, ale,
     unei, unui, acest, aceasta, după, între, într, iar, prin), and words are compared with diacritics
     stripped on both sides, so a diacritic-free Romanian text scores exactly as the same text with
     diacritics (FR-004). și, să, că and în are left out: stripped, they are the Italian, Spanish and
     English si, sa, ca, in. On the fixtures, Romanian prose scores 0.068–0.18 (with or without
     diacritics) and German, Hungarian, Italian, Spanish, Portuguese, French and English score 0.0.
  Diacritics never decide a drop, and the text is never changed.
- **Rationale**: the sample is built from pipeline output that already passed GlotLID at 0.65, so the
  model is not rerun; the stricter score, the script share and the function-word share are cheap,
  deterministic and offline. The review found the first word list (with si, sa, in, mai, este) kept
  Italian, Spanish and English prose, and a property test found that a diacritic-free text could fail
  where its diacritic form passed; both are fixed and tested.
- **Threshold, from labelled real data** (SC-006, tasks T035; labelled by two independent AI agents per
  document, not by people; they disagreed on 1 of 350): on 200 random documents of the local sample
  (29,089 documents, all GlotLID `ron`), 199 are Romanian and 1 English. A threshold of 0.04 kept no
  non-Romanian document but dropped 19 Romanian ones (diacritic-free, recipes, lists, ads) and 7% of the
  sample. A further 150 documents below 0.02 were labelled: below 0.01, 65 of 69 are Romanian, the rest
  two English documents (0.0084, 0.0086), one Boyash and one mixed; between 0.01 and 0.02, 6 of 81 are
  mixed Romanian/English boilerplate. The threshold is 0.01: it drops 69 documents (0.24%), both English
  ones among them, and on the 200-document sample keeps 181 documents, none non-Romanian. SC-006 asks for a manually checked sample; on the user's
  instruction Claude checked the full texts in place of a person (2026-12-28: GlotLID line by line on
  all 350, the doubtful kept documents read in full) and found 0 of 181 kept documents non-Romanian,
  so SC-006 is met (tasks T035; the IDs and labels are in `reports/tokenizer/sc006_labels.json`, the
  texts in the sample).
  The function-word check is a backstop; GlotLID at 0.80 and the script share do most of the work.
- **Alternatives**: rerunning GlotLID per paragraph (slower, and needs the model download in tests);
  lingua (new dependency).

## R3. Held-out sources and selection (FR-006, FR-010)

- **Sources** (`configs/tokenizer/heldout.yaml`):
  - Wikipedia: `wikimedia/wikipedia`, config `20231101.ro` (two parquet files, 467 MB), CC BY-SA 4.0.
  - Books: `wikimedia/wikisource`, config `20231201.ro` (one parquet file, 81 MB, 12,921 works),
    public-domain works, transcriptions CC BY-SA 4.0 (clarified in the spec). Romanian Wikisource also
    holds legislation (e.g. *Constituția României (2003)*), which is the legal domain for now and is
    excluded from books (`exclude_match` on the title, the same pattern as legal's `match`).
  - Legal, for now (tasks T030): Romanian Wikisource's legislation, 132 pages selected by a regex on the
    title (`match`, `re.search`; the pattern is in `configs/tokenizer/heldout-full.yaml`), `fraction: 1.0`,
    4.1M characters, committed. Provisional: the institutional source replaces it when crawled, selected
    from the pipeline output by `where: {source: institutional}` (the pipeline merges sources into
    rank-named files, so a file glob cannot select it), and the gate is rerun. The stand-in is older and
    more formal than current legislation, and its annexes are space-aligned tables.
  - Web: pipeline output with `exclude: {source: institutional}`.
  - English: `corpora/other/en_edu/heldout.jsonl`, the split `data/fetch_other.py` already holds out of
    `train.parquet` (about 1.0M characters), with `fraction: 1.0`.
  Attribution: url and title are kept in each record. `verified: false` per domain until the licences
  are checked; Romanian Wikipedia and Wikisource are added to `docs/decisions/sources.md`.
- **Selection**: a document is a candidate when `stable_fraction(f"{domain}:{doc_id}") < fraction`
  (default 0.02; per-domain override). Candidates are taken in order of that hash, not file order, up to
  `max_chars` (5M); building fails below `min_chars` (1M), on a missing licence, on a duplicate ID, or
  when a glob matches nothing, and then writes nothing (every domain is checked before any is written,
  and each directory is moved into place). Texts are normalised, then CNP-masked (masking is a no-op on
  pipeline text, already masked). Fallback IDs use the relative path, so equal file names in two
  directories do not collide.
- **Commit and manifest**: Wikipedia and Wikisource held-out texts go to `eval/tokenizer/` (committed);
  legal, web and English to `artifacts/heldout/`. One manifest describing every domain (created, commit,
  settings, per-domain source, licence, verified, files with SHA-256, counts, CNPs masked, skipped
  domains) is written to both directories; the per-document record is each `<domain>.jsonl`.

## R4. Keeping held-out text out of the sample (FR-007, INV-007)

- **Decision**: reuse `rai.steps.Decontaminator` (ADR 0001), fed with the held-out texts, on every
  document entering the sample, Romanian and other: a held-out text of 13 words or more matches on any
  shared 13-word sequence, one of 6–12 words as a whole word sequence anywhere, and one under 6 words only
  when the document's words equal it. Words are normalised and case-folded. Drops are counted as
  `heldout` (documents and characters) in the manifest.
- **Limits**: a diacritic-free copy of a held-out text is not matched (the n-gram key keeps diacritics).
  Web held-out text and the training input are the same pipeline output, so excluding the held-out web
  documents also drops other documents that share a 13-word sequence with them (boilerplate). Both are
  accepted for now and recorded here; the counts are in each candidate manifest.

## R5. Gate statistics (FR-008)

- **Decision**: per domain and pair (candidate, baseline): reduction = 1 − tokens(candidate) /
  tokens(baseline), summed over documents. 95% interval by paired bootstrap over documents (1,000
  resamples, seed 0): the same resampled documents for both tokenizers. The curated set pools Wikipedia,
  legal text and books, token-weighted and not stratified.
- **Pass** when, against each of the three baselines, the point reduction on the curated set is at least
  0.20, all three curated domains are present, and the candidate round-trips every document and keeps
  every diacritic on every domain (curated or not). The lower bound is reported, not gated. A report
  with `--max-docs`, another `--gate` or other baselines is marked "not for the gate"; with no baselines
  or an incomplete curated set, every candidate fails with that reason.
- **In ADR 0002, confirmed 28 December 2026** (tasks T029): the round-trip and diacritic conditions and the point-estimate
  rule, this spec's reading, are now written into ADR 0002's gate for the team review on 20 January.
- **Dependencies**: none new; the bootstrap is a few lines of standard-library code (`random.Random(0)`).

## R6. Candidate names, budget and reproducibility (FR-001, FR-005, SC-001)

- **Names**: `artifacts/tokenizers/bpe-{size}k-ro{share×100:.0f}`, e.g. `bpe-64k-ro48`, `bpe-64k-ro70`;
  `ro100` when there is no `--other`. Two requested candidates with the same name are an error.
- **Budget**: the files are read, filtered and checked against the held-out set once, into a cache;
  every candidate draws from it. All shares use one character budget: `--max-chars`, lowered to the
  largest budget every share can fill (`common_budget`), so the arms differ only in their Romanian share.
  A document that would overshoot a part's budget is skipped.
- **Reproducibility**: BPE training in `tokenizers` is deterministic for a fixed input order, and the
  sample order is fixed (sorted files, interleaving), so the manifest records `seed: null` and the input
  hashes, licences, held-out manifest hash, filter settings and counts, characters per source file, and
  the commit; a fixture test trains twice and compares vocabularies.
- **Old candidates**: `bpe-64k`, `bpe-96k`, `bpe-128k` had no `manifest.json`, and the gate report
  refuses candidates without one (FR-011). They were deleted on 28 December 2026.

## R7. Neurograf reference (FR-008)

- Neurograf's 80k tokenizer is published with its models, e.g. `Neurograf/Neurograf-160M-Base`, as
  `tokenizer.pkl` (nanochat format) only. Unpickling a downloaded file runs code, so it is not loaded
  here. `tokenizer/neurograf_to_json.py` checks the opcodes first (protocol 4, one `STACK_GLOBAL` for
  `tiktoken.core.Encoding`, `NEWOBJ` on an empty tuple, one literal state dict, `BUILD`), then unpickles
  with a `find_class` that returns a recording stub for that one class and refuses every other, and
  converts the ranks and `pat_str` to a byte-level BPE `tokenizer.json` (merges ordered by rank, as
  transformers' `TikTokenConverter` does). It encodes every wiki, books and legal document as a rank-based BPE
  does, and matches the `tokenizer.json` that `Neurograf/Neurograf-6B-Instruct` publishes, a second
  source that needs no pickle. The report carries it with `--reference neurograf-80k=artifacts/references/neurograf-80k`.
  Its vocabulary has no whitespace-run tokens, so the legal annexes' space-aligned tables cost it one
  token per space; the gate report's whitespace-collapsed check (runs of 2+ spaces, tabs or no-break
  spaces collapsed to one, curated domains only, reported and not gated) separates that layout effect
  from Romanian: collapsed, the candidates range from 5.5% more tokens than Neurograf (64k-ro48) to 1.8%
  fewer (128k-ro70).
