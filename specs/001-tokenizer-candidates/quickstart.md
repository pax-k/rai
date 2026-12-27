# Quickstart: validate spec 001

## Offline, on fixtures (every commit)

```bash
uv run pytest tests/test_tokenizer_sample.py tests/test_tokenizer_scripts.py tests/test_properties_encode_raw.py tests/test_properties_tokenizer_sample.py
```

Expected: the filter drops the Cyrillic, German and Hungarian fixtures and keeps diacritic-free Romanian;
two fixture trainings give identical vocabularies; no held-out text reaches the sample; the gate report
on fixture tokenizers marks pass and fail as the rule says; a literal `<think>` is encoded as text.

## Real run (CPU, one machine)

1. Download Wikipedia and Wikisource (Romanian configs, see [research R3](research.md)) and fill the
   file lists in `configs/tokenizer/heldout.yaml`.
2. `uv run python tokenizer/heldout.py configs/tokenizer/heldout.yaml`: check each domain's `chars` in
   the manifests is at least 1M.
3. Hand-label 200 documents of the Romanian sample, run the filter on them, and confirm fewer than 2%
   non-Romanian documents are kept (SC-006); adjust thresholds in the command line if not.
4. Train:
   ```bash
   uv run python tokenizer/train.py --ro "outputs/sample/capped/**/*.parquet" --other "corpora/other/*.parquet" --vocab-size 64000 96000 128000 --ro-share 0.475 0.7 --heldout eval/tokenizer artifacts/heldout --max-chars 2e9
   ```
5. Score (needs `hf auth login` for the gated baselines):
   ```bash
   uv run python tokenizer/chars_per_token.py --domain "wiki=eval/tokenizer/wiki.jsonl" "books=eval/tokenizer/books.jsonl" "legal=artifacts/heldout/legal.jsonl" "web=artifacts/heldout/web.jsonl" "en=artifacts/heldout/en.jsonl" --tokenizer artifacts/tokenizers/bpe-*-ro* --json reports/tokenizer/gate.json --markdown reports/tokenizer/gate.md
   ```
6. Expected: every candidate has zero round-trip failures and 100% diacritics kept; each shows pass or
   fail against the three baselines on the curated set with intervals.
