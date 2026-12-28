# Implementation Plan: Vocabulary choice (experiment 2) and provisional tokenizer release

**Branch**: `main` | **Date**: 2026-12-28 | **Spec**: [spec.md](spec.md)

## Summary

Phase A builds milestone A's code on CPU with offline tests: batch raw encoding, model shapes, a
provisional mix stream (with fast mathematically identical `HeldoutExcluder`), tokenized shards, a
nanotron config generator and launcher with a verified QK-norm patch, a nanotron-to-Transformers
converter with direct forward-pass logit parity, strided `ro_bpb`, the seed-averaged Holm-corrected
decision script, the freeze tool, the tokenizer card and the publish tool. B1 builds the stream and
shards off-GPU on CPU before renting H100s; B2–B5 run experiment 2 on an 8× H100 host and rsync all
reports/manifests/logs back before teardown. Phase C freezes the choice as provisional and uploads it
privately.

## Technical Context

**Language/Version**: Python 3.12 (repo), Python 3.11 (`train/.venv`, nanotron)
**Primary Dependencies**: tokenizers, pyarrow (new direct dependency), numpy, torch, safetensors and
transformers (`eval` extra); nanotron `a1d47c7` plus `train/nanotron-qk-norm.patch`, matched
`torch`/`flash-attn` wheels, base `datatrove==0.11.0`, exact-pinned deps and W&B in `train/.venv` only
**Storage**: parquet streams, raw `.ds` token files (no `.index`), JSON manifests
**Testing**: pytest and Hypothesis, offline; a tiny BPE trained in-test
**Constraints**: nanotron cannot share the repo environment (`numpy<2` metadata); `uv.lock` pins Linux
`torch==2.16.0` (CUDA 13), so on CUDA 12.6–12.9 hosts GPU conversion, parity and `eval/bpb.py` run in
`train/.venv`

## Constitution Check

- V (licences): `publish.py --public` gates on `verified: true` for all sources; `LICENSE`/`NOTICE`
  carve out CC BY-SA 4.0 `eval/tokenizer/*.jsonl` with attribution, URI and modification notice. Pass.
- VI (reproducible runs): every new script writes a spec 002 manifest chained by `upstream`, and
  `train/launch.py` records `nanotron_commit`, patch/requirements sha256 and `train/.venv` freeze. Pass.
- VIII (property tests): INV-001 to INV-003 are Hypothesis tests. Pass.
- ADR deviations recorded in `spec.md` (SP for Exp 2, `train/.venv` isolation); ADR 0002/0004/0005 open
  items closed in C3.

## Design decisions

- **One stream, many tokenizations (off-GPU stream build)**: the stream (`outputs/streams/exp2`, 7.0 GB
  parquet) fixes the exact document set and builds on CPU before H100 billing starts, then rsyncs to
  the GPU host where `train/tokenize.py` runs in parallel Rust (~2–3 min, avoiding uploading 29 GB of
  raw `.ds` shards). Shards write `tokens.ds` only (never `tokens.ds.index`, which triggers O(N²)
  backward seeks in `datatrove==0.11.0`); nanotron computes document positions via
  `positions_from_eos_token_id=eos_token_id` in `TokenizedBytes` (sequential sampler at `a1d47c7`;
  `Nanoset` is commented out, and if re-enabled its global shuffling means arms share exact doc set
  rather than chunk order or cooldown prefix).
- **Deficit scheduler**: deterministic interleaving that keeps realised shares on target at every prefix.
- **QK-norm & upstream fixes by verified patch**: generated against cloned `a1d47c7`, adding
  Qwen3-style per-head `LlamaRMSNorm` before RoPE on both packed (`4D q / 5D kv`) and restored unpacked
  paths (with explicit shape assertions, tp=1 only, unit init), fixing `get_custom_weight_decay` so
  `weight_decay_exclude_named_params: [".*norm.*"]` excludes all norms, and fixing 5 upstream crashes
  (`datatrove==0.11.0` `positions_from_eos_token_id` kwargs, multi-epoch wrap, local-path S3 assert,
  `nemo_dataset` `Makefile` python/pybind11, and PyTorch ≥ 2.6 `torch.load(weights_only=False)`).
- **Memory & checkpoint safety**: `micro_batch_size: 4` (`grad_acc = 128 // (n_gpus * 4)`) avoids 128k
  logits/CE VRAM OOM on 80 GB H100s; `log_attn_probs: false` avoids upstream's default attention-prob
  overhead; `zero_stage: 1` saves ~3.3 GiB VRAM/GPU with ~1× total checkpoint disk;
  `checkpoint_interval = max(1, lr_decay_starting_step // 4)` provides crash recovery while keeping the
  80% stable checkpoint.
- **WSD by linear decay & SP**: `lr_decay_starting_step` at 80% and linear decay to 5% emulate WSD;
  Exp 2 runs Standard Parameterization at fixed 150M width, deferring µP to 500M–8B.
- **Direct forward-pass logit parity**: replaces `--check-loss` with direct logit comparison
  (`max abs diff < 1e-2` bf16 / `< 1e-3` fp32) between nanotron (`train/.venv`) and converted HF
  `Qwen3ForCausalLM` on a fixed probe batch.
- **Strided BPB & seed-averaged Holm decision**: `doc_bits` drops the OOD `[EOS]` prefix and uses
  `stride = 2048` (scoring second half on windows `>= 1`); `eval/bpb.py` also scores `code`, `maths`
  and `legal_ws_collapsed` as guardrails; B4 runs 2 seeds on `64k` and the seed-0 winner (if different),
  uses seed-averaged BPB, a pre-registered practical margin (`0.005` bpb or `0.5%` relative) and
  Holm-corrected paired-doc bootstrap (`10,000` resamples). Exp 5 at 500M commits to testing top-2 vocabs.
- **Provisional freeze & compatibility**: `FROZEN.json` carries `status`; `freeze.py` refuses
  `needs_team_ratification: true` unless overridden and removes Transformers 5.x `TokenizersBackend`
  lock-in; `publish.py --public` requires `status == "final"` and `verified: true` on all sources.

## Project Structure

```text
src/rai/tokenization.py        # encode_raw_batch, check_special_ids
src/rai/tokenizer_sample.py    # HeldoutExcluder short-ngram prefilter
src/rai/model_shapes.py        # Shape, SHAPES, non_embedding_params
src/rai/stream.py              # build_stream, StreamError
src/rai/shards.py              # write_shards (tokens.ds only, no .index)
src/rai/train_config.py        # nanotron_config (mbs=4, zero1, rope_interleaved/log_attn_probs=False, norm WD excl.)
src/rai/bpb.py                 # strided doc_bits (no [EOS] prefix), score_domains, bpb_diff (10k)
src/rai/cards.py               # tokenizer_card
configs/mix/exp2.yaml
configs/release/hub.yaml
data/build_stream.py
train/tokenize.py  train/launch.py  train/setup_gpu.sh  train/requirements.txt  train/nanotron-qk-norm.patch
tools/convert_nanotron_model.py  tools/publish.py
eval/bpb.py  eval/compare_bpb.py  eval/run.py (E1, rai_bpb runner + --limit)  eval/suites.yaml
tokenizer/freeze.py
LICENSE  NOTICE  eval/tokenizer/LICENSE
tests/test_model_shapes.py  tests/test_stream.py  tests/test_shards.py  tests/test_train_config.py
tests/test_convert_nanotron_model.py  tests/test_bpb.py  tests/test_frozen_tokenizer.py  tests/test_publish.py
```
