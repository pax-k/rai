# CLI contracts

All commands run with `uv run python`, offline except where a Hugging Face baseline is downloaded.
Errors print `error: ...` and exit 1 unless stated otherwise.

## `tokenizer/heldout.py CONFIG [--out-public DIR] [--out-private DIR]`

Builds the held-out set from `configs/tokenizer/heldout.yaml`:

```yaml
fraction: 0.02          # default share of each source's documents considered (stable hash of domain:id)
min_chars: 1000000
max_chars: 5000000
domains:
  wiki:  {source: wikimedia/wikipedia 20231101.ro, licence: CC BY-SA 4.0, verified: false, files: [...], commit: true}
  books: {source: wikimedia/wikisource 20231201.ro, licence: CC BY-SA 4.0 (public-domain works), verified: false, files: [...], commit: true}
  legal: {source: institutional, licence: ..., files: [capped/*.parquet], where: {source: institutional}, commit: false}
  web:   {source: pipeline, licence: ..., files: [capped/*.parquet], exclude: {source: institutional}, commit: false}
  en:    {source: fetch_other en_edu, licence: ODC-By 1.0, files: [corpora/other/en_edu/heldout.jsonl], fraction: 1.0, commit: false}
```

Per domain: `fraction`, `min_chars`, `max_chars` override the defaults; `where` / `exclude` match
`metadata` keys; `enabled: false` (with `reason`) skips a domain and records it. Committed domains go to
`--out-public` (default `eval/tokenizer`), others to `--out-private` (default `artifacts/heldout`); both
get the same `manifest.json`; both are written to temporary directories and swapped in together.
`max_chars` is a soft limit (the last document is taken whole). Exit 1, writing nothing, on an
unreadable config, a domain without source, licence or files, a glob that matches nothing, a duplicate
ID, a domain below `min_chars`, or equal public and private directories.

## `tokenizer/train.py`

```
--ro GLOB...            Romanian files (filtered)
--other GLOB...         English, code, maths (not filtered by language)
--ro-share F...         default 0.475 with --other; an error without --other (then Romanian only, ro100)
--vocab-size N...       default 64000; the experiment uses 64000 96000 128000
--heldout DIR...        held-out directories (each with manifest.json) excluded from the sample
--no-heldout            smoke runs only; exactly one of --heldout / --no-heldout is required
--max-non-latin F       default 0.05
--min-lid-score F       default 0.80
--min-stop-share F      default 0.01
--min-words-for-stop N  default 20
--max-chars F           default 1e9; lowered to the largest budget every share can fill
--min-frequency, --out, --quiet
```

Writes one candidate per (size, share). Exit 1 on: `--ro-share` without `--other`, `--max-chars` not
positive, two candidates with the same name, a glob that matches nothing, a held-out directory without
`manifest.json`, held-out directories from different builds or missing a domain their manifest lists,
an empty sample, or a share more than one point off (cannot happen after the budget is lowered, unless
documents are very long).

## `tokenizer/chars_per_token.py`

```
--domain NAME=GLOB...   repeated; `wiki`, `legal`, `books` form the curated set
--texts GLOB...         kept: one domain named `all`
--tokenizer DIR|GLOB... candidates; each must hold manifest.json (quote globs)
--baseline NAME...      default: meta-llama/Meta-Llama-3-8B google/gemma-3-4b-pt utter-project/EuroLLM-9B;
                        NAME=SOURCE loads SOURCE (an ungated copy or a local dir) and reports it as NAME,
                        checked against NAME's published file hashes; a copy whose tokenizer
                        files differ (or cannot be checked) marks the report "not for the gate"
--reference NAME...     reported, not gated (Neurograf, once converted; research R7)
--gate F                default 0.20
--resamples N           default 1000
--max-docs N            per domain; marks the report "not for the gate"
--json PATH, --markdown PATH
```

Prints the markdown report and embeds the commit, input file hashes, held-out and candidate manifests,
and each baseline's and reference's source, Hub revision and `tokenizer.json` SHA-256 in the JSON. Exit 1 on any glob that matches nothing, a domain with no documents or named
`curated`, a candidate without `manifest.json` or `tokenizer.json`, or a name given in two roles; exit 2
if a tokenizer cannot be loaded (names it and says to run `hf auth login`, the usual cause for a
baseline); exit 0 otherwise, whether or not candidates pass.
