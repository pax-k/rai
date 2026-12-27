# ADR 0001: Data pipeline on datatrove

Status: proposed (for 20 January 2027)

## Decision
Build the pipeline in Python on **datatrove**, the library behind FineWeb-2:

1. **Prepare**, per source: read → NFC + cedilla ş/ţ → comma-below ș/ț → **mask CNPs** (personal
   numeric codes, matched only if date, county and checksum are valid, so case and phone numbers are
   kept) → language ID with **GlotLID** (`ron_Latn`) → signals as metadata: diacritic rate, in total
   and for each of ă, â, î, ș, ț apart; the cedilla count taken before normalising (legacy
   encodings); and the Heaps'-law surplus, log10 of distinct words over k·words^β (repetitive
   documents fall well below 0). k and β start from Neurograf's 1.67 and 0.82, to be refitted on our
   corpus.
2. **Deduplicate** with MinHash (14 buckets × 8 hashes, 5-grams) **across all sources together,
   before quality filtering**. Keep cluster ids and sizes for overlap measurement and rehydration.
3. **Filter** with FineWeb-2-style heuristics (Gopher repetition, FineWeb quality, Gopher quality
   with Romanian stop words), then mask PII. **No C4 bad-word list.** Diacritic rate is a
   signal, never a hard cut.
4. **Report** cross-source overlap (experiment 1).

The pipeline covers Romanian only. The non-Romanian share (English educational text, code and maths,
about 60% of the prototype mix) comes from curated datasets and is set in `configs/mix/`, with each
source's licence recorded.

Extraction: trafilatura for web pages, docling for PDFs, with a diacritic-survival check on a gold set.

## Why
- datatrove is FineWeb-2's own recipe, runs on CPU, and the same pipeline runs locally or on Slurm.
- Deduplicating across sources first is the only way to measure how much unique Romanian text exists.
- The C4 bad-word list removes medical and legal text; about a fifth of Romanian text mass is
  nearly diacritic-free, so cutting on diacritics would discard too much before experiment 4 decides.

## Reopen if
- GlotLID precision is below 95% on 500 short diacritic-free documents.
- docling loses diacritics on the gold set.
- Unique tokens after dedup fall far outside 69B–242B.

## Open items
- Tune the language threshold and FineWeb quality thresholds for Romanian on the gold set.
- Only CulturaX is gated (accept its terms on the Hub). FuLG is verified as `faur-ai/fulg` (ODC-BY,
  about 150B tokens).
- Exact-substring removal for legal boilerplate.
- A quality score per document, for the top tier used in annealing.
- Other identifiers in court text (IBANs, ID card series) if the gold set shows them.
