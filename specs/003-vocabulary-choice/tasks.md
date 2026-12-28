# Tasks: Vocabulary choice (experiment 2) and provisional tokenizer release

**Input**: [spec.md](spec.md), [plan.md](plan.md)

## Phase A: code (CPU, offline)

- [x] T001 Spec, `.specify/feature.json`, `uv add pyarrow`, `.gitignore` (`wandb/`, `train/.nanotron/`, `train/.venv/`), `eval/README.md` legal path fix
- [x] T002 `encode_raw_batch` and its property test (FR-001, INV-001)
- [x] T003 `src/rai/model_shapes.py` (fixed `head_dim=128`, power-of-2 KV heads `4/4/8`, `rope_theta=500_000.0`, 141.6M/503.4M/1003.6M) and tests (M1, FR-002)
- [x] T004 `HeldoutExcluder` short-ngram prefilter, `configs/mix/exp2.yaml`, `src/rai/stream.py` (`expand_each`, `out.tmp` cleanup, metadata drop, sibling manifests), `data/build_stream.py`, tests (S7, FR-003)
- [x] T005 `src/rai/shards.py` (`tokens.ds` only, no `.index`), `train/tokenize.py` (with `--max-docs`, `--overwrite`), tests (M2, FR-004)
- [x] T006 Verified `train/nanotron-qk-norm.patch` against `a1d47c7` (done), exact-pinned `train/requirements.txt` (`torch==2.8.0+cu126`, base `datatrove==0.11.0`, `einops`, `pybind11`, done), two-stage `train/setup_gpu.sh` (done); `src/rai/train_config.py` (`mbs=4`, `zero_stage=1`, `rope_interleaved=False`, `log_attn_probs=False`, `weight_decay_exclude_named_params=[".*norm.*"]`, `train_steps<1` guard, `checkpoint_interval`), `train/launch.py` (shape/LR `run_dir`, non-empty refusal, `WANDB_DIR`, exit-code propagation, train-env provenance), tests (M1, M3, FR-005)
- [x] T007 `tools/convert_nanotron_model.py` (both sharded `model_<leaf>_pp-rank-...` and unsharded `model_<leaf>.safetensors`, tied `lm_head`, `bfloat16` save, `dtype`/`rope_parameters`, direct forward-pass `--check-parity`), tests (M4, FR-006)
- [x] T008 E1 + `--limit` forwarding in `eval/run.py`; strided `src/rai/bpb.py` (no `[EOS]` prefix, `stride=2048`, 10k resamples), `eval/bpb.py` (7 domains + `legal_ws_collapsed`, Hub IDs), `eval/compare_bpb.py` (canonical IDs, seed-averaged, practical margin + Holm correction), `rai_bpb` runner, tests (E1, E2, FR-007, FR-008, INV-002, INV-003)
- [x] T009 Move `check_special_ids` to `rai.tokenization`; `tokenizer/freeze.py` (canonical IDs, split-ratification gate, `TokenizersBackend` 4.x compatibility fix), `tests/test_frozen_tokenizer.py` (T3, FR-009)
- [x] T010 `configs/release/hub.yaml`, `src/rai/cards.py`, `tools/publish.py` (`--public` requires `final` + all sources `verified: true`), `LICENSE` + `eval/tokenizer/LICENSE` + `NOTICE` (CC BY-SA 4.0 carve-out & attribution), tests (R2–R4, FR-010)
- [x] T011 `uv run ruff check`, `uv run pytest`, CPU end-to-end dry run (`--max-steps 10`)

## Phase B: experiment 2 (off-GPU B1 + GPU host B2–B5)

- [ ] T012 Off-GPU CPU stream (`outputs/streams/exp2`, 7.0 GB, done) + local `bpe-64k-ro70` / `smoke` verification (done); rsync stream to GPU host and run parallel Rust `train/tokenize.py` for `bpe-{64,96,128}k-ro70` + `smoke` (B1)
- [ ] T013 GPU host setup (`train/setup_gpu.sh`, rsync shards/eval inputs); smoke run, conversion with `--check-parity`, `eval/bpb.py --limit 50` in `train/.venv` (B2)
- [ ] T014 Three arms at seed 0, converted with `--check-parity` and scored in `train/.venv` (B3)
- [ ] T015 Seed 1 on `bpe-64k-ro70` and on seed-0 winner (if different); `reports/exp2/bpb.{json,md}` (B4)
- [ ] T016 Teardown: `rsync` reports, `outputs/eval/`, run manifests/configs/logs and offline `wandb/` logs back to Mac before terminating GPU host (B5)

## Phase C: freeze and release

- [ ] T017 Provisional freeze, `FROZEN_SHA256` pinned, commit `reports/exp2/bpb.*` + `tokenizer/frozen/<choice>/` + `tests/test_frozen_tokenizer.py` together (C1)
- [ ] T018 Card and private upload, or dry run while `org` is null (C2)
- [ ] T019 Roadmap, README, ADR 0002/0004/0005 open items (including SP deviation, marginal compute note, and Exp 5 top-2 vocab commitment), decision log (C3)
