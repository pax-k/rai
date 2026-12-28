# Quickstart: validate spec 001

## Offline, on fixtures (every commit)

```bash
uv run pytest tests/test_tokenizer_sample.py tests/test_tokenizer_scripts.py tests/test_tokenizer.py tests/test_properties_tokenizer.py tests/test_properties_candidates.py tests/test_properties_encode_raw.py tests/test_properties_tokenizer_sample.py
```

Expected: the filter drops Cyrillic, German, Hungarian, Italian, Spanish, Portuguese, French and English
fixtures and keeps Romanian with and without diacritics; held-out building is deterministic, selects by
metadata and writes nothing on failure; two fixture trainings give identical vocabularies; no held-out
text reaches the sample; the gate report marks pass and fail by the rule and embeds its manifests; a
literal `<think>` is encoded as text.

## Real run (CPU, one machine)

1. Download Wikipedia and Wikisource (Romanian configs, see [research R3](research.md)); the commands are
   at the top of `configs/tokenizer/heldout.yaml`. Then the training data: `uv run python data/pipeline.py configs/full.yaml` (about 2.5 hours here) and
   `uv run python data/fetch_other.py --chars en_edu=6.6e8 code=3.3e8 maths=1.65e8 --out corpora/other_full`.
2. `uv run python tokenizer/heldout.py configs/tokenizer/heldout-full.yaml` (for the local sample, which has no
   capped stage or institutional source, `configs/tokenizer/heldout-sample.yaml`, and `--ro "outputs/sample/filtered/*.parquet"` in step 4): check each domain's `chars` in the
   manifest is at least 1M. Legal is Wikisource's legislation until the institutional source is processed (T030). A domain
   whose source is not available fails the build; set `enabled: false` with a reason in a copy of the config.
3. Label 200 documents of the Romanian part of the sample, run the filter on them, and confirm fewer than
   2% non-Romanian documents are kept (SC-006); adjust thresholds with the `--max-non-latin`,
   `--min-lid-score`, `--min-stop-share` and `--min-words-for-stop` flags if not.
4. Train:
   ```bash
   uv run python tokenizer/train.py --ro "outputs/full/capped/*.parquet" --other "corpora/other_full/*/train.parquet" --vocab-size 64000 96000 128000 --ro-share 0.475 0.7 --heldout eval/tokenizer artifacts/heldout --max-chars 2e9
   ```
   The budget is lowered to what every share can fill; the manifests record it.
5. Score (EuroLLM-9B loads directly; Llama 3 and Gemma 3 load from verified identical copies checked file by file against the official repos' published hashes, T031 and T037):
   ```bash
   uv run python tokenizer/chars_per_token.py --domain "wiki=eval/tokenizer/wiki.jsonl" "books=eval/tokenizer/books.jsonl" "legal=eval/tokenizer/legal.jsonl" "web=artifacts/heldout/web.jsonl" "en=artifacts/heldout/en.jsonl" --tokenizer "artifacts/tokenizers/bpe-*-ro*" --baseline meta-llama/Meta-Llama-3-8B=NousResearch/Meta-Llama-3-8B google/gemma-3-4b-pt=axolotl-mirrors/gemma-3-4b-pt utter-project/EuroLLM-9B --reference neurograf-80k=artifacts/references/neurograf-80k --json reports/tokenizer/gate.json --markdown reports/tokenizer/gate.md
   ```
6. Expected: every candidate has zero round-trip failures and 100% diacritics kept; each shows pass or
   fail against the three baselines on the curated set with intervals, and the report is not marked
   "not for the gate".
