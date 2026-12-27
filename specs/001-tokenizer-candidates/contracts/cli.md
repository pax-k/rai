# CLI contracts

All commands run with `uv run python`, offline except where a Hugging Face baseline is downloaded.

## `tokenizer/heldout.py CONFIG [--out-public DIR] [--out-private DIR]`

Builds the held-out set from `configs/tokenizer/heldout.yaml`:

```yaml
fraction: 0.02          # share of each source's documents considered
min_chars: 1000000
max_chars: 5000000
domains:
  wiki:  {source: wikimedia/wikipedia 20231101.ro, licence: CC BY-SA 4.0, files: [...], commit: true}
  books: {source: wikimedia/wikisource 20231201.ro, licence: CC BY-SA 4.0 (public-domain works), files: [...], commit: true}
  legal: {source: institutional, licence: public-sector reuse, files: [...], commit: false}
  web:   {source: pipeline, licence: per source (ADR 0001), files: [...], commit: false}
  en:    {source: fetch_other, licence: ODC-By 1.0, files: [...], commit: false}
```

Committed domains go to `--out-public` (default `eval/tokenizer`), others to `--out-private` (default
`artifacts/heldout`); each gets `manifest.json`. Exit 1 if a domain is below `min_chars`.

## `tokenizer/train.py`

```
--ro GLOB...            Romanian files (filtered)
--other GLOB...         English, code, maths (not filtered by language)
--ro-share F...         default 0.475; the experiment uses 0.475 0.7
--vocab-size N...       default 64000; the experiment uses 64000 96000 128000
--heldout DIR...        held-out directories whose texts are excluded from the sample
--max-non-latin F       default 0.05
--min-lid-score F       default 0.80
--min-stop-share F      default 0.08
--max-chars, --min-frequency, --out    as before
```

Writes one candidate per (size, share). Exit 1 if `--other` cannot fill its share of `--max-chars`.

## `tokenizer/chars_per_token.py`

```
--domain NAME=GLOB...   repeated; `wiki`, `legal`, `books` form the curated set
--texts GLOB...         kept: one domain named `all`
--tokenizer NAME...     candidates (local dirs)
--baseline NAME...      default: meta-llama/Meta-Llama-3-8B google/gemma-3-4b-pt utter-project/EuroLLM-9B
--reference NAME...     reported, not gated (Neurograf)
--gate F                default 0.20
--resamples N           default 1000
--json PATH, --markdown PATH
```

Prints the markdown report. Exit 2 if a baseline cannot be loaded (names it and says to run
`hf auth login`); exit 0 otherwise, whether or not candidates pass.
