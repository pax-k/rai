# Data model: Tokenizer candidates and the tokenizer gate report

## Held-out document (`eval/tokenizer/<domain>.jsonl`, `artifacts/heldout/<domain>.jsonl`)

| field | type | rule |
|---|---|---|
| `id` | str | source document ID, unique per domain |
| `domain` | str | one of `wiki`, `legal`, `books`, `web`, `en` |
| `source` | str | dataset ID or source name |
| `licence` | str | non-empty |
| `text` | str | normalised with `rai.text.normalize` |

## Held-out manifest (`<dir>/manifest.json`)

`{"created", "commit", "fraction", "min_chars", "max_chars", "domains": {domain: {"source", "licence",
"files", "docs", "chars", "path", "committed": bool}}}`. Building fails if a domain is under `min_chars`.

## Candidate (`artifacts/tokenizers/bpe-<size>k-ro<share>/`)

`tokenizer.json`, the transformers files, `chat_template.jinja`, and `manifest.json`.

## Candidate manifest (`manifest.json`)

| key | content |
|---|---|
| `name`, `vocab_size`, `ro_share`, `min_frequency`, `max_chars` | training settings |
| `seed` | `null`: training is deterministic for a fixed input order |
| `commit` | `git rev-parse HEAD`, with `-dirty` when the tree has changes |
| `sources` | `{"ro": [files], "other": [files]}` with a SHA-256 of each file |
| `chars` | `{"ro": n, "other": n}` actually used |
| `filter` | thresholds and `{"kept", "non_latin", "lid", "stop_words"}` counts for the Romanian part |
| `heldout` | path of the held-out manifest and `{"dropped": n}` |
| `special_tokens` | 128, IDs 0–127 checked at save |

State: built → scored (appears in a gate report) → chosen (later spec) → frozen (later spec).

## Gate result (`reports/tokenizer/gate.json`, `gate.md`)

Per candidate: `{"domains": {domain: {"docs", "chars", "tokens", "chars_per_token", "bytes_per_token",
"roundtrip_failures", "diacritics_kept"}}, "vs": {baseline: {domain_or_curated: {"reduction", "lo",
"hi"}}}, "pass": bool, "fail_reasons": [...]}`; plus the baselines' own domain rows and the held-out
manifest it used.
