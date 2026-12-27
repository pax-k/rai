# Research: Tokenizer candidates and the tokenizer gate report

Date: 2026-12-27. Checked against `tokenizers` 0.23.3, `datatrove` 0.11.0 in `uv.lock`.

## R1. Literal special-token strings (INV-004)

- **Finding** (run locally): a trained tokenizer encodes the literal text `<think>` in raw input as the
  special token's ID, even with `add_special_tokens=False`. Setting `Tokenizer.encode_special_tokens =
  True` encodes it as ordinary bytes and decodes back to the same text. The flag is **not** saved in
  `tokenizer.json`. Training learns `<think>` as ordinary text whether or not the flag is set.
- **Decision**: every place that encodes raw text (the gate report now; pretraining tokenization later)
  sets `encode_special_tokens = True` through one helper, `rai.tokenization.encode_raw`. The flag is
  never saved, because chat templates need the special tokens matched.
- **Alternatives**: escaping the strings in the text (changes the text, breaks constitution II);
  removing them (same).

## R2. Script and language filter for the Romanian part of the sample (FR-003, FR-004)

- **Decision**: a pure function `rai.tokenizer_sample.romanian_reject_reason(text, metadata)` with three
  checks, in order, each a setting:
  1. `non_latin`: the share of letters that are not Latin script is above `max_non_latin` (default 0.05;
     Romanian has none, so Cyrillic or Greek passages above 5% of letters drop the document).
  2. `lid`: when the document carries datatrove's `language`/`language_score` metadata (GlotLID, from the
     prepare stage), the language is not `ron` or the score is below `min_lid_score` (default 0.80,
     stricter than the pipeline's 0.65, which lets mixed documents through).
  3. `stop_words`: the share of words that are Romanian function words (`rai.steps.RO_STOP_WORDS`, plus
     diacritic-free forms) is below `min_stop_share` (default 0.08) on documents of at least 20 words (fixture Romanian prose: 0.26–0.34; German and Hungarian: 0.0).
     This catches German and Hungarian in Latin script without a model and runs offline.
  Diacritics are not looked at, and the text is never changed.
- **Rationale**: the sample is built from pipeline output that already passed GlotLID at 0.65, so the
  model is not rerun; the stricter score, the script share and the stop-word share are cheap and
  deterministic. Thresholds are checked on 200 hand-labelled documents (SC-006) before the real run.
- **Alternatives**: rerunning GlotLID per paragraph (slower, and needs the model download in tests);
  lingua (new dependency).

## R3. Held-out sources and IDs (FR-006, FR-010)

- **Decision**:
  - Wikipedia: `wikimedia/wikipedia`, config `20231101.ro`, CC BY-SA 4.0.
  - Books: `wikimedia/wikisource`, config `20231201.ro`, public-domain works, transcriptions CC BY-SA 4.0
    (clarified in the spec).
  - Legal: the institutional source in `configs/mix/prototype.yaml` (pipeline output, CNP-masked).
  - Web: pipeline output (`outputs/sample/capped/`); English: the files `data/fetch_other.py` fetches.
  The dump IDs are recorded in `configs/tokenizer/heldout.yaml`; the builder reads local files, so the
  download is a separate, documented step (`huggingface-cli download ... --include "20231101.ro/*"`).
- **Selection**: a document is held out when `stable_fraction(f"{domain}:{doc_id}") < fraction`, until the
  domain reaches `min_chars` (default 1M characters) and at most `max_chars`. Deterministic, so a rebuild
  from the same files gives the same set. Texts are normalised with `rai.text.normalize` before writing.
- **Commit**: Wikipedia and Wikisource held-out texts and all manifests go in `eval/tokenizer/`; legal,
  web and English texts stay in `artifacts/heldout/` (ADR 0007).

## R4. Keeping held-out text out of the sample (FR-007, INV-007)

- **Decision**: reuse `rai.steps.Decontaminator` (ADR 0001), fed with the held-out texts, on every
  document entering the sample, Romanian and other: a held-out text of 13 words or more matches on any
  shared 13-word sequence, one of 6–12 words as a whole word sequence anywhere, and one under 6 words only
  when the document's words equal it. Drops are counted as `heldout` in the manifest. (A property test
  found that matching 6–12-word texts only exactly let them through inside longer documents.)

## R5. Gate statistics (FR-008)

- **Decision**: per domain and pair (candidate, baseline): reduction = 1 − tokens(candidate) /
  tokens(baseline), summed over documents. 95% interval by paired bootstrap over documents (1,000
  resamples, seed 0): the same resampled documents for both tokenizers. The curated set pools Wikipedia,
  legal text and books. **Pass** when the point reduction is at least 0.20 against each of the three
  baselines on the curated set, and the candidate has zero round-trip failures and keeps every
  diacritic. The lower bound is reported next to it, not gated (ADR 0002 sets the bar on the point value).
- **Dependencies**: none new; the bootstrap is a few lines of standard-library code (`random.Random(0)`).

## R6. Candidate names and reproducibility (FR-005, SC-001)

- **Decision**: `artifacts/tokenizers/bpe-{size}k-ro{share×100:.0f}`, for example `bpe-64k-ro48` and
  `bpe-64k-ro70`. BPE training in `tokenizers` is deterministic for a fixed input order, and the sample
  order is fixed (sorted files, interleaving), so the manifest records `seed: null` and the input hashes;
  a fixture test trains twice and compares vocabularies.
- **Old candidates**: `bpe-64k`, `bpe-96k`, `bpe-128k` stay on disk but do not match the new names, so
  nothing scores them by accident (FR-011).
