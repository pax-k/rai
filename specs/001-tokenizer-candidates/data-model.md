# Data model: Tokenizer candidates and the tokenizer gate report

## Held-out document (`eval/tokenizer/<domain>.jsonl`, `artifacts/heldout/<domain>.jsonl`)

This file is the per-document manifest of the held-out set.

| field | type | rule |
|---|---|---|
| `id` | str | source document ID (or `<relative path>:<index>`), unique per domain; duplicates fail the build |
| `domain` | str | one of `wiki`, `legal`, `books`, `web`, `en` |
| `source` | str | dataset ID or source name |
| `licence` | str | non-empty |
| `url`, `title` | str | when the source has them (attribution for CC BY-SA) |
| `text` | str | `rai.text.normalize`, then `rai.text.mask_cnp` |

## Held-out manifest (`manifest.json`, the same file in both directories)

`{"created", "commit", "fraction", "min_chars", "max_chars", "domains": {domain: {"source", "licence",
"verified", "committed", "fraction", "where", "exclude", "files": {path: sha256}, "docs", "chars",
"cnp_masked", "path"}}, "skipped": {domain: reason}}`. Building fails (and writes nothing) if a domain has
no licence, no matching files, a duplicate ID or fewer than `min_chars` characters.

## Candidate (`artifacts/tokenizers/bpe-<size>k-ro<share>/`)

`tokenizer.json`, the transformers files, `chat_template.jinja`, and `manifest.json`.

## Candidate manifest (`manifest.json`)

| key | content |
|---|---|
| `name`, `vocab_size`, `vocab_size_requested`, `ro_share`, `min_frequency` | training settings |
| `max_chars`, `budget_chars` | requested budget, and the common budget actually used for every share |
| `seed` | `null`: training is deterministic for a fixed input order |
| `commit` | `git rev-parse HEAD`, with `-dirty` when the tree has changes |
| `sources` | `{"ro": {path: {sha256, licence, verified, dataset}}, "other": {...}}`, licence from the manifest beside each file |
| `chars`, `chars_by_source` | characters used per part and per source file |
| `skipped_overshoot` | documents skipped because they would overshoot a part's budget |
| `filter` | `{"settings": {max_non_latin, min_lid_score, min_stop_share, min_words_for_stop}, "ro": part, "other": part}`, a part being `{docs, chars, by_source, dropped_docs, dropped_chars}` with reasons `heldout`, `non_latin`, `lid`, `stop_words` |
| `heldout` | `{"dirs": {dir: {manifest, manifest_sha256, files: {path: sha256}}}}`, or `{"disabled": true}` for `--no-heldout` |
| `special_tokens` | 128, IDs 0–127 checked before saving |

State: built → scored (appears in a gate report) → chosen (later spec) → frozen (later spec).

## Gate result (`reports/tokenizer/gate.json`, `gate.md`)

`{"gate", "curated_domains", "tokenizers": {name: {"role", "domains": {domain_or_curated: {"docs",
"chars", "tokens", "chars_per_token", "bytes_per_token", "roundtrip_failures", "diacritics_kept"}},
"vs": {baseline: {domain_or_curated: {"reduction", "lo", "hi"}}}, "pass", "fail_reasons"}},
"not_for_gate": [...], "commit", "inputs": {"domains", "files": {domain: {path: sha256}}, "max_docs",
"resamples"}, "manifests": {"heldout": {path: manifest}, "candidates": {dir: manifest +
tokenizer_sha256}}}`. `vs` and `pass` are on candidates only.
