# Tasks: Run provenance

**Input**: [spec.md](spec.md), [plan.md](plan.md)

- [x] T001 `src/rai/manifest.py`: `file_sha256`, `git_commit`, `git_state`, `environment`, `RECORDED_PACKAGES`, `config_record`, `upstream_record`, `hub_dataset_revision`, `run_record`, `write_manifest`, `rel_path` (FR-001, FR-006, FR-007)
- [x] T002 `rai.tokenizer_sample` imports `file_sha256` and `git_commit` from `rai.manifest` (FR-002)
- [x] T003 [P] Unit tests `tests/test_manifest.py`: clean, dirty and non-git trees; missing `uv.lock`; missing package; upstream missing; atomic replace with `previous`
- [x] T004 [P] Property tests `tests/test_properties_manifest.py`: INV-001 to INV-004
- [x] T005 `data/pipeline.py`: `manifests/<stage>.json` after each stage, inputs for `prepare`, `upstream` chain (FR-003); test on `configs/smoke.yaml`
- [x] T006 [P] `tokenizer/train.py`, `tokenizer/heldout.py` (via `build_heldout`), `tokenizer/chars_per_token.py`, `data/fetch_other.py`: `run` field (FR-004)
- [x] T007 [P] `eval/run.py`: manifest per model before running tasks, also on `--dry-run` (FR-005); test
- [x] T008 `uv run ruff check`, `uv run pytest`; roadmap (F1 row links this spec); 330 tests pass; smoke pipeline writes five chained stage manifests offline
