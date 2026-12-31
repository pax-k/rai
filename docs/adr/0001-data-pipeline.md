# ADR 0001: Data pipeline on datatrove

Status: proposed (for 20 January 2027)

## Decision
Build the pipeline in Python on **datatrove**, the library behind FineWeb-2:

1. **Prepare**, per source: read → provenance with the URL in canonical form and its domain → NFC + cedilla ş/ţ → comma-below ș/ț → **mask CNPs** (personal
   numeric codes, matched only if date, county and checksum are valid, so case and phone numbers are
   kept) → language ID with **GlotLID** (`ron_Latn`) → signals as metadata: diacritic rate, in total
   and for each of ă, â, î, ș, ț apart; the cedilla count taken before normalising (legacy
   encodings); and lexical signals: words and distinct words, `degenerate_vocab` (distinct over total
   words below 0.15 at 500+ words), and `punct_rate` (punctuation over non-whitespace characters) with
   `punct_dominated` above 0.3 at 200+ visible characters. Signals, not cuts. Per-source Heaps fits
   come from `data/lexical.py` (log distinct words on log words, blocks of 100+ words, weighted by
   words), with residual spread compared only within 1,000–4,000-word blocks.
2. **Deduplicate** with MinHash (14 buckets × 8 hashes, 5-grams) **across all sources together,
   before quality filtering**. Keep cluster ids and sizes for overlap measurement and rehydration.
3. **Filter**: a **line filter** first, then FineWeb-2-style heuristics (Gopher repetition, FineWeb
   quality, Gopher quality with Romanian stop words), then **decontamination** against the evaluation
   sets, then PII masking. **No C4 bad-word list.** Diacritic rate is a signal, never a hard cut.
   - The line filter drops lines under 8 visible characters, lines that are mostly not letters (over
     50%: digit tables, symbol runs), lines that are mostly URLs or e-mail addresses, and short lines
     (up to 120 characters) with a navigation, cookie or share phrase. It counts what it removed
     (`lines_removed`, `chars_removed`); documents under 200 characters after cleaning are removed.
   - Decontamination removes any document that shares a 13-word sequence with an evaluation item, or
     contains an item of 6–12 words whole (most multiple-choice questions are shorter than 13 words);
     items under 6 words are counted as unchecked. It reads exported items (`decontamination.paths`,
     e.g. `eval/decontam/*.jsonl`, with `text_keys` such as question, choices and answer) and is
     skipped until they exist.
4. **Cap each domain** at 1% of all filtered characters (`filtered/` → `capped/`, stage `cap`):
   over-cap domains keep a deterministic sample chosen by a hash of the document id, so every task
   applies the same cap. Sources listed in `domain_cap.exempt_sources` (curated institutional portals,
   whose size is wanted) are not capped. The tokenizer sample and the training mix read `capped/`.
5. **Report** cross-source overlap (experiment 1).

The pipeline covers Romanian only. The non-Romanian share (English educational text, code and maths,
about 60% of the prototype mix) comes from curated datasets and is set in `configs/mix/`, with each
source's licence recorded.

Extraction: trafilatura for web pages, docling for PDFs, with a diacritic-survival check on a gold set.

Stages: `uv run python data/pipeline.py configs/sample.yaml --stages prepare dedup filter cap overlap`.

Report per source: `uv run python data/lexical.py outputs/sample` prints each source's Heaps fit, its
residual spread and the word mass flagged as degenerate or punctuation-dominated.

## Why
- datatrove is FineWeb-2's own recipe, runs on CPU, and the same pipeline runs locally or on Slurm.
- Deduplicating across sources first is the only way to measure how much unique Romanian text exists.
- The C4 bad-word list removes medical and legal text; about a fifth of Romanian text mass is
  nearly diacritic-free, so cutting on diacritics would discard too much before experiment 4 decides.
- Heaps fits are per source because sources differ in K as well as slope, and one pooled fit flattens
  them ([Neurograf, Sections 2.3 and 2.6](https://arxiv.org/abs/2610.13134)). A source-level fit also
  hides degenerate blocks: distinct over total words below 0.15 at 500+ words is 31.9% of
  administrative PDF mass and 12.3% of justice text, against 2.3% of HPLT
  ([Neurograf, Section 2.7](https://arxiv.org/abs/2610.13134)).
- Line rules follow [RoBaseLM](https://doi.org/10.3390/ai7020061) (lines over 50% digits or symbols) and Neurograf's medium tier
  ([Appendix A.2](https://arxiv.org/abs/2610.13134)). RoBaseLM drops fragments under 40 characters; we
  use 8, as Neurograf does, because 40 also drops dialogue and headings. Neurograf's verb-form rule is
  left out: its authors note it drops short verbless sentences (Appendix A.2). Its heavy tier's rule
  that a line hold all five diacritics discards much valid prose (Appendix A.3).
- [FuLG](https://doi.org/10.48550/arXiv.2407.13657) did not decontaminate against evaluation sets, and Romanian exam questions are widely
  mirrored online; a scored item seen in training inflates the result. 13 words is the usual window.
- Per-domain caps, URL canonicalisation and paragraph-level deduplication come from [RoBaseLM](https://doi.org/10.3390/ai7020061): a few large
  sites otherwise dominate a web corpus.
- Institutional PDFs are the large institutional source: administrative PDFs are 8.70% of Neurograf's
  corpus by words ([Neurograf, Table 2](https://arxiv.org/abs/2610.13134)), so docling extraction with
  the diacritic check is a priority in data collection.
- PDF extraction loses diacritics in part: 17.2% of jurisprudence mass is degraded but only 4.2% fully
  stripped ([Neurograf, Section 2.5](https://arxiv.org/abs/2610.13134)), and its fidelity index splits
  into two lobes near 0.02 and 0.065, two extraction or production populations (Section 2.7). Hence the
  per-letter diacritic rates and the docling diacritic-survival check.

## Reopen if
- GlotLID precision is below 95% on 500 short diacritic-free documents.
- docling loses diacritics on the gold set.
- Unique tokens after dedup fall far outside 69B–242B.

## Open items
- Tune the language threshold and the FineWeb and Gopher quality thresholds for Romanian on the gold
  set; Gopher's were made for English and [FuLG](https://doi.org/10.48550/arXiv.2407.13657) left them as they were.
- Only CulturaX is gated (accept its terms on the Hub). FuLG is verified as `faur-ai/fulg` (ODC-BY,
  about 150B tokens).
- Done (`D2`): exact-substring removal for legal boilerplate (`src/rai/steps.py`).
- A quality score per document, for the top tier used in annealing. Either reuse the public
  [FineWeb2-Edu-Ro](https://doi.org/10.18653/v1/2026.loreslm-1.13) classifier (RoBERT-base; educational value, topic, format and level) after checking its
  licence, or re-annotate with an Apache-2.0 model such as GPT-OSS-120B, since its labels come from
  Gemma-3-12B (see the decision log). Choose the threshold by the volume it keeps (ADR 0006).
- Rebalance topics with the classifier's topic labels: after filtering, science, maths and technology
  are scarce and finance and gastronomy over-represented ([FineWeb2-Edu-Ro](https://doi.org/10.18653/v1/2026.loreslm-1.13)).
- Done (`D2`): paragraph-level deduplication (exact hashes of paragraphs) before document-level MinHash (`src/rai/steps.py`, [RoBaseLM](https://doi.org/10.3390/ai7020061)).
- Measure what the line filter removes from Wikipedia and legal text on the gold set before the
  prototype mix is frozen.
- Partial (`D6`): other identifiers in court text (IBANs with checksum, Romanian ID card series) — `mask_pii` and property tests are implemented in `src/rai/text.py`; institutional gold-set evidence pending `S2`.
- Our line rules are milder than Neurograf's medium tier, which drops any line containing a URL or
  bare domain and matches its boilerplate keywords at any length; we drop only mostly-URL lines and
  boilerplate lines up to 120 characters. Its other rules (prices, SKU-like tokens, lines without a
  common Romanian verb form) are not adopted; test them only against the gold set
  ([Neurograf, Appendix A.2](https://arxiv.org/abs/2610.13134)).
- Partial (`E7` — code done, full enablement pending `E4`/`E5`): decontamination hardening before freezing the 1B mix — per-field extraction (`question`, `solution`, `answer`) in `eval/export_decontam.py`, diacritic-folded secondary matching channel in `src/rai/steps.py`, and synthetic tests covering exact, normalised and approximate matches are implemented; populating all `decontamination.paths` in the 1B pipeline config waits on `E4`/`E5` dataset exports.
- Diacritic restoration (`D5` → `X4`): run restoration before tokenization (never inside the
  tokenizer) on `nearly_diacritic_free` documents (~21–27% of web mass). Benchmark fast
  character/subword taggers (UPB, UTCN, RoBERT, optional two-stage detect-then-restore per
  [info16030242](https://doi.org/10.3390/info16030242)) against
  [ByT5](https://doi.org/10.3390/app12052636) as an accuracy upper bound on `DER`, `WDER`, `CER`,
  throughput (`chars/sec`), and non-diacritic edit rate (property invariant: existing diacritics and
  non-diacritic letters are never modified). Do not run raw ByT5 over multi-billion-token web
  corpora (too slow and rewrites typos/code/URLs). Reuse rule-based error-injection synthesis
  ([MEID](https://www.mdpi.com/2076-3417/16/24/12394)) on licence-clean Rai text if training a
  custom tagger; never duplicate diacriticised + stripped copies of the same document
  ([info15070419](https://www.mdpi.com/2078-2489/15/7/419)) — test `keep`, `drop`, `restore 100%`,
  and optional `restore 85–90%` (natural stripped web slice) in `X4`.
