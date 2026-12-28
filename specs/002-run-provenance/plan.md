# Implementation Plan: Run provenance

**Branch**: `main` | **Date**: 2026-12-28 | **Spec**: [spec.md](spec.md)

## Summary

One module, `src/rai/manifest.py`, builds a run record (git state, environment, config, seed, argv,
time) and writes manifests atomically. The pipeline writes one manifest per stage, chained by
`upstream`; the tokenizer scripts, `data/fetch_other.py` and `eval/run.py` add the record as `run`.

## Technical Context

**Language/Version**: Python 3.11+ (as `pyproject.toml`)
**Primary Dependencies**: standard library (`hashlib`, `subprocess`, `importlib.metadata`, `platform`),
PyYAML (already used), `huggingface_hub` (already a dependency) for Hub revisions
**Storage**: JSON files next to outputs
**Testing**: pytest and Hypothesis, offline; a temporary git repository for `git_state`
**Constraints**: offline-capable (FR-006); no new dependency

## Constitution Check

- VI (reproducible runs): this spec implements it for the pipeline, tokenizer and evaluation. Pass.
- VIII (property tests): INV-001 to INV-004 become `tests/test_properties_manifest.py`. Pass.
- No ADR changes needed.

## Design decisions

- **`run` nested, `commit` kept**: spec 001's manifests have `commit` at the top level and the gate
  reads them; the new record goes under `run` so no reader breaks. The pipeline's stage manifests use
  the same `run` key for one shape everywhere.
- **Upstream by reference**: stages link the previous stage's manifest by path and sha256 instead of
  rehashing gigabytes of Parquet. `prepare` hashes local inputs; Hub sources record the resolved
  revision via `HfApi().dataset_info`, with a 10-second timeout and `null` on failure.
- **Stage order**: `prepare → dedup → filter → cap → overlap`; each names the previous one.
- **Atomic write**: write to `<name>.tmp` and `os.replace`, so a crashed run never leaves half a file.
- **Packages**: `RECORDED_PACKAGES` constant; `importlib.metadata.version`, `null` when absent.

## Project Structure

```text
src/rai/manifest.py                 # new
src/rai/tokenizer_sample.py         # imports file_sha256, git_commit from rai.manifest; adds run to held-out manifest
data/pipeline.py                    # stage manifests
data/fetch_other.py                 # run field
tokenizer/train.py                  # run field
tokenizer/chars_per_token.py        # run field in the report
eval/run.py                         # manifest.json per model
tests/test_manifest.py              # unit tests
tests/test_properties_manifest.py   # INV-001..INV-004
```
