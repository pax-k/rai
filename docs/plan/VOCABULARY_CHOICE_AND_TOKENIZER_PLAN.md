# Vocabulary choice (experiment 2) and provisional tokenizer release

## Context

The tokenizer passed its compression gate (five of six candidates; `reports/tokenizer/gate.md`), but the vocabulary is not chosen or frozen. ADR 0002 picks it by training: equal-body 150M models on `bpe-64k-ro70`, `bpe-96k-ro70` and `bpe-128k-ro70`, judged by bits per byte per domain, with the tie-break "smallest vocabulary within noise of the best". This plan builds the missing code, runs that experiment on rented cloud H100s, freezes the winner as **provisional** and releases it to a **private** Hub repo. It goes public only after the 500M confirmation (experiment 5), which gets its own plan later and commits to testing **at least the top-2 vocabularies** at 500M (because 141.6M / 3B starves 128k rare tokens). Experiments 3–5, S4 and D5 are not part of this plan.

The end state:
- milestone A code exists: roadmap items M1, M2, M3, M4, E1, E2 and a provisional S7;
- four or five 150M runs are trained and scored (3 arms at seed 0, plus seed 1 on `bpe-64k-ro70` and on the seed-0 winner if different);
- `reports/exp2/bpb.{json,md}` names the provisional vocabulary;
- `tokenizer/frozen/<name>/` is committed, with a test pinning its hash;
- the tokenizer card and publish tool exist, and the upload is private.

## Fixed facts the steps rely on (verified this session)

- **Candidates.** `artifacts/tokenizers/bpe-{64,96,128}k-ro70/` each hold `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` and `manifest.json`.
  - Total vocabulary is 64000 / 96000 / 128000, including the 128 special tokens.
  - `<|end_of_text|>` has ID 1 (`EOS` in `src/rai/tokenization.py`).
  - Canonical candidate ID across `gate.json` (`Path(k).name`), `compare_bpb.py` and `freeze.py` is the directory basename: `bpe-64k-ro70`, `bpe-96k-ro70`, `bpe-128k-ro70`.
  - `artifacts/` and `outputs/` are gitignored.
- **Held-out sets.** Public: `eval/tokenizer/{wiki,legal,books}.jsonl` plus `manifest.json`. Private: `artifacts/heldout/{web,en}.jsonl` plus `manifest.json`. Non-Romanian held-out guardrails: `corpora/other_150m/{code,maths}/heldout.jsonl`.
  - Texts are already normalised.
  - `rai.tokenizer_sample.heldout_texts(dirs)` returns `(texts, record)`.
  - `rai.tokenizer_sample.HeldoutExcluder(texts)` is a callable `text -> bool`.
  - `rai.tokenizer_sample.iter_docs(patterns)` yields `Doc` with `id`, `text` and `metadata`.
- **Romanian training text.** `outputs/full/capped/000_0000{0..3}.parquet` (datatrove parquet; `text`, `id`, `metadata`; 741,476 docs, ~0.518B net 64k tokens after held-out exclusion, ~2.32 passes for 1.2B target).
- **Non-Romanian training text.** `corpora/other_150m/{en_edu,code,maths}/train.parquet` (a `text` column only), plus sibling `heldout.jsonl` and `manifest.json` recording dataset, revision and licence.
  - Sizes: 4.60B, 2.05B and 1.03B characters (< 1 pass each for Exp 2).
- **Provenance.** `rai.manifest` provides `run_record(config=, seed=, argv=)`, `config_record(path)`, `upstream_record(path)`, `files_record(paths)`, `file_sha256`, `git_state()` and `write_manifest(path, dict)`. Every new script writes its manifest with these.
- **Bootstrap.** `rai.tokenizer_gate.reduction` shows the paired-bootstrap pattern to copy (`random.Random(seed)`, 2.5/97.5 percentiles); `bpb_diff` upgrades this to `10,000` resamples with decoupled deterministic per-domain/pair RNG seeds.
- **Test conventions.** Scripts are loaded with `importlib.util.spec_from_file_location`; Hypothesis is configured with `@settings(max_examples=N, deadline=None)` inline; there is no conftest. A tiny tokenizer is trained in-test as in `tests/test_tokenizer.py` (`BpeTrainer` with `vocab_size=600` on `tests/fixtures/src_a/docs.jsonl` and `src_b`).
- **nanotron** (pin `a1d47c7ef0f2442a25871e9d5aa4105313d1c37a`, 2026-10-08):
  - Models: `LlamaConfig` and `Qwen2Config`. Neither has QK-norm. There is no WSD decay style.
  - LR schedule: `lr_decay_starting_step`, `lr_decay_steps`, `lr_decay_style` (`linear`, `cosine`, `1-sqrt`) and `min_decay_lr`.
  - Data: at `a1d47c7`, `run_train.py` uses `TokenizedBytes` (`TokenizedBytesFolderDataset` + `BlendableDataset` + sequential `MegatronPretrainingSampler`, reading `*.ds` non-recursively; `Nanoset` is commented out, though if `Nanoset` is ever re-enabled its global chunk shuffling means arms share the exact document *set*, not chunk order or WSD cooldown prefix). If `tokenizer_name` is set in the config, the `.metadata` file is ignored; otherwise it is read.
  - `token_size_in_bytes` is 2 (uint16) or 4 (uint32). Samples are non-overlapping chunks of `sequence_length+1` tokens.
  - Document masking uses the tokenizer's `eos_token_id` when `_use_doc_masking: true`. `train/nanotron-qk-norm.patch` fixes `datatrove==0.11.0` API skew so `DatatroveFolderDataset` receives `data_folder=`, `filename_pattern="*.ds"`, and `positions_from_eos_token_id=eos_token_id` (O(seq_len) vectorized `_get_positions_from_tokens`); **never write `tokens.ds.index`**, because `datatrove==0.11.0`'s `_get_pos_from_index_file` re-scans from byte 0 on backward seeks (O(N²)).
  - `run_train.py` asserts `len(AutoTokenizer.from_pretrained(tokenizer_name_or_path)) == model_config.vocab_size`.
  - Launch: `CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --nproc_per_node=N run_train.py --config-file X`.
  - Checkpoints: sharded parameters (`token_embedding`, `qkv_proj`, `o_proj`, `gate_up_proj`, `down_proj`) save as `<checkpoints_path>/<step>/model/<dotted param path as dirs>/model_<leaf>_pp-rank-0-of-1_tp-rank-0-of-1.safetensors`; **unsharded parameters** (`input_layernorm`, `post_attention_layernorm`, `final_layer_norm`, `q_norm`, `k_norm`) save as **`model_<leaf>.safetensors`** (no `_pp-rank-..._tp-rank-...` suffix), each storing tensor key `"data"`.
  - Parameter names: `model.token_position_embeddings.pp_block.token_embedding.weight`, and per layer `model.decoder.{i}.pp_block.{input_layernorm,post_attention_layernorm}.weight`, `...attn.qkv_proj.weight` (rows q, then k, then v), `...attn.{q_norm,k_norm}.weight`, `...attn.o_proj.weight`, `...mlp.gate_up_proj.weight` (rows gate, then up) and `...mlp.down_proj.weight`; plus `model.final_layer_norm.pp_block.weight`. When `tie_word_embeddings: true`, `model.lm_head.pp_block.weight` is tied to `token_embedding` and is **not written on disk**.
  - W&B: `general.project` and `general.run`.
  - **Environment isolation & CUDA mismatch:** nanotron lives in its own Python 3.11 environment, `train/.venv`, never in the repo's `uv.lock` (nanotron's metadata pins `numpy<2` while `uv.lock` pins `numpy==2.5.5` for `datatrove==0.11.0`). In addition, `uv.lock` locks Linux `torch==2.16.0` on **CUDA 13 (`cu13`)**, which fails CUDA init on CUDA 12.6–12.9 host drivers. Therefore, on CUDA 12.x hosts, **GPU conversion, logit parity, and `eval/bpb.py` run inside `train/.venv`** (which carries CUDA-12.6-matched `torch`, `transformers`, `safetensors` and `tokenizers`); using the repo `.venv` on GPU requires a CUDA 13+ (r580+) driver.

## Approach

Phase A is CPU code with offline tests and runs on this Mac. B1 (stream + shards) also runs off-GPU on CPU before renting H100s to avoid idle GPU billing. B2–B5 run on the GPU host and pull all outputs back before teardown. Phase C freezes and releases. Each step leaves `uv run pytest` green.

### Phase A: code (CPU, offline-tested)

#### A0. Spec and dependencies
- Create `specs/003-vocabulary-choice/` with `spec.md`, `plan.md` and `tasks.md`, using `.specify/templates/overrides/spec-template.md`.
  - It merges roadmap items M1, M2, M3, M4, E1, E2, S7 (provisional), X2, T3 (provisional) and R2–R4 (tokenizer only), and says so.
  - Fill the Experiment section from this plan: arms, metric, rule (step B4), Standard Parameterization (SP) deviation from ADR 0004/0005, and a budget of ~40–50 H100-hours at ADR 0004's 12% MFU (4–5 runs at ~10 each, output layer included; ~20–30 H100-hours at 20–30% MFU).
- Set `.specify/feature.json` to `{"feature_directory": "specs/003-vocabulary-choice"}`.
- `uv add pyarrow` (new code imports it directly).
- Add `wandb` only to `train/requirements.txt` (step A5), not to `pyproject.toml`.

#### A1. Batch raw encoding
- Add `encode_raw_batch(tok: Tokenizer, texts: list[str]) -> list[list[int]]` to `src/rai/tokenization.py`.
  - Same flag handling as `encode_raw`: set `encode_special_tokens=True`, call `tok.encode_batch(texts, add_special_tokens=False)`, restore the flag in `finally` (not thread-safe on a shared `Tokenizer`; safe single-threaded or across processes).
  - Used by A3 and A4.
- Test in `tests/test_properties_encode_raw.py`: for Hypothesis lists of texts (including a literal `<think>`), `encode_raw_batch` equals `[encode_raw(t) for t in texts]`.

#### A2. Model shapes (M1)
- Create `src/rai/model_shapes.py` with:
  - `@dataclass(frozen=True) class Shape: name, depth, width, n_heads, n_kv_heads, head_dim, intermediate, context=4096, rope_theta=500_000.0, rms_norm_eps=1e-6`;
  - `SHAPES: dict[str, Shape]`;
  - `non_embedding_params(s: Shape) -> int`, computed as `depth*(width*H*hd + 2*width*KV*hd + H*hd*width + 3*width*intermediate + 2*width + 2*hd) + width`, which counts QK-norm and the final norm.
- Shapes follow ADR 0005 (GQA, SwiGLU, QK-norm, tied embeddings, 4k context, 8 KV heads at 1B, `rope_theta=500_000.0` for clean YaRN extension later). Rounding widths to multiples of 512 (trading off literal `width = 128 × depth`, which forced prime `KV=7` at 500M, odd `H=9/KV=3` at 150M, and `head_dim=96` at 1B) keeps fixed `head_dim=128`, power-of-2 KV heads for TP=2/4/8, and monotonic depth/width/heads:

| name | depth | width | heads | kv | head_dim | intermediate | non-emb params |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tiny` (smoke only) | 2 | 256 | 4 | 2 | 64 | 768 | 1.6M |
| `150m` | 12 | 1024 | 8 | 4 | 128 | 2816 | 141.6M |
| `500m` | 20 | 1536 | 12 | 4 | 128 | 4096 | 503.4M |
| `1b` | 22 | 2048 | 16 | 8 | 128 | 5376 | 1003.6M |

- `tests/test_model_shapes.py` checks the table values (141.6M, 503.4M, 1003.6M to 0.1M; `tiny` is 1.6M), fixed `head_dim == 128`, power-of-2 `n_kv_heads`, `width % 512 == 0`, `intermediate % 256 == 0`, `n_heads % n_kv_heads == 0` and `n_heads * head_dim == width` on the non-tiny ladder.
- Note: Exp 2 uses Standard Parameterization (SP) at fixed `150m` width; µP transfer (ADR 0004/0005) applies to the 500M–1B–8B scaling plan.

#### A3. Provisional mix stream (S7)
- Create `configs/mix/exp2.yaml` (stream-builder schema, separate from `rai.mix.validate`, with licence references noted):
  - `reference_tokenizer: artifacts/tokenizers/bpe-64k-ro70`
  - `total_reference_tokens: 3.0e9`
  - `seed: 0`
  - `max_passes: 4`
  - `shuffle_buffer_docs: 50000`
  - `heldout: [eval/tokenizer, artifacts/heldout]`
  - sources, with shares by reference tokens:
    - `ro_web: {paths: ["outputs/full/capped/*.parquet"], share: 0.40}` (the main stage's `ro_web` + `ro_institutional`; the institutional source does not exist yet);
    - `en_edu: {paths: ["corpora/other_150m/en_edu/train.parquet"], share: 0.32}`;
    - `code: {paths: ["corpora/other_150m/code/train.parquet"], share: 0.18}`;
    - `maths: {paths: ["corpora/other_150m/maths/train.parquet"], share: 0.10}`.
- Optimize `HeldoutExcluder` / `Decontaminator` in `src/rai/tokenizer_sample.py` with a 100% mathematically equivalent prefilter for short n-gram lengths (`< 13`, 44 stubs in `wiki.jsonl`) so pass-0 contamination scans only the 13-gram table unless a short-stub word matches, eliminating 6 of 7 full-document passes with zero output change.
- Create `src/rai/stream.py` with `build_stream(cfg: dict, out: Path) -> dict`, which returns the manifest.
  - **Per-source iterator.** Docs come from `iter_docs(paths)` in file order, using `rai.io.expand_each` so unmatched glob patterns fail loudly. Pass p (0-based) runs the docs through a shuffle buffer of `shuffle_buffer_docs`, seeded with `random.Random(f"{seed}:{source}:{p}")`. Drop unused `doc.metadata` before buffering to keep RSS low.
  - **Held-out exclusion.** A doc is dropped if `HeldoutExcluder(heldout_texts(cfg["heldout"])[0])(text)` is true. Pass 0 runs exclusion (parallelizable across CPU workers while preserving deterministic order) and stores per-position reference-token counts in `array("q")` with `_DROPPED = -1`; later passes reuse the position array. Note: boilerplate 13-grams in `web.jsonl` drop ~7.9% of `ro_web` chars (~2.32 passes needed for 1.2B target, well within `max_passes: 4`).
  - **Counting.** Reference tokens are counted with `encode_raw_batch` on the reference tokenizer, in batches of 1,000 docs, plus 1 for the EOS each doc gets in A4.
  - **Interleaving.** A deficit scheduler picks the next doc: among sources still below target, the one with the largest `share*emitted_total - emitted[source]`; ties go to config order. A source stops once its target `share*total` is reached.
  - **Exhaustion & cleanup.** If a source needs more than `max_passes` passes, raise `StreamError(f"{source}: {have} of {target} reference tokens after {max_passes} passes")`. Always remove `out.tmp/` on any exception.
  - **Output.** `out/stream-{k:05d}.parquet` with columns `id, source, pass, text`, 100,000 rows per file, in emission order, written to `out.tmp/` and renamed when complete.
  - **Manifest.** `out/manifest.json` holds:
    - `run_record(config=config_record(cfg_path), seed=seed)`;
    - per source: `docs`, `chars`, `reference_tokens`, `passes_used`, `heldout_dropped`, plus sibling `manifest.json` provenance (`dataset`, `dataset_revision`, `licence`) where present (e.g. `corpora/other_150m/*`);
    - `heldout` (the record from `heldout_texts`);
    - `files_record` of the input paths;
    - the reference tokenizer's `tokenizer.json` sha256.
- Create `data/build_stream.py`: `uv run python data/build_stream.py configs/mix/exp2.yaml --out outputs/streams/exp2`.
  - Exit 1 with `error: ...` on `StreamError` or `HeldoutError`.
  - Refuse an existing `--out` unless `--overwrite` is given.
- `tests/test_stream.py`, on fixtures with a tiny trained tokenizer:
  - realised shares are within 1% of config;
  - a fixture doc equal to a held-out text never appears;
  - two builds give byte-identical parquet files;
  - a source too small for `max_passes` raises `StreamError` naming it and removes `out.tmp/`;
  - pass counts and sibling manifest provenance are recorded.

#### A4. Tokenized shards (M2)
- Create `src/rai/shards.py` with `write_shards(stream_dir: Path, tokenizer_dir: Path, out: Path, max_docs: int | None = None) -> dict`.
  - Load `Tokenizer.from_file(tokenizer_dir/"tokenizer.json")`.
  - Read stream files in name order and rows in order (stopping after `max_docs` if set). Encode in batches of 1,000 with `encode_raw_batch` and append `EOS` ID 1 after each doc.
  - Write one file, `out/tokens.ds`: little-endian `<u2` if the vocabulary is ≤ 65536, else `<u4`. **Do NOT write `tokens.ds.index`**: `datatrove==0.11.0`'s `_get_pos_from_index_file` does O(N²) full-file rescans on backward seeks; nanotron uses `positions_from_eos_token_id=eos_token_id` instead.
  - Write `out/manifest.json` with:
    - `tokenizer_dir`, `tokenizer_sha256`, `vocab_size`, `token_size_in_bytes`, `eos_token_id`;
    - `tokens`, `docs`, `max_docs`;
    - `stream: upstream_record(stream_dir/"manifest.json")`;
    - `run_record(...)`.
  - Write to `out.tmp/`, clean up on error, rename when complete.
- Create `train/tokenize.py`: `uv run python train/tokenize.py --stream outputs/streams/exp2 --tokenizer artifacts/tokenizers/bpe-64k-ro70 --out outputs/shards/exp2/bpe-64k-ro70 [--max-docs N] [--overwrite]`. Refuses an existing `--out` unless `--overwrite` is given.
- `tests/test_shards.py`:
  - reading `tokens.ds` back with numpy and splitting on EOS gives exactly `encode_raw` of each stream text;
  - the dtype is 2 bytes for a 600-token tokenizer;
  - a monkeypatched vocab size of 70000 gives 4 bytes;
  - a text containing `<think>` round-trips as text: its IDs contain no special ID 0–127 except the trailing EOS;
  - `--max-docs` caps docs and records `max_docs` in the manifest; no `tokens.ds.index` file is written.

#### A5. nanotron environment, QK-norm patch, config generator and launcher (M1, M3)
- **`train/nanotron-qk-norm.patch`**, generated and verified directly against a clone of nanotron at `a1d47c7ef0f2442a25871e9d5aa4105313d1c37a`:
  - Adds `qk_norm: bool = False` on `Qwen2Config` (`src/nanotron/config/models_config.py`).
  - Adds `q_norm` and `k_norm` (`LlamaRMSNorm(head_dim, eps=config.rms_norm_eps)`, asserting `tp_pg.size() == 1`) in `Qwen2Attention` before `rotary_emb` on **both** packed (`q` 4D `(B, S, H, hd)`, `kv` 5D `(B, S, 2, KV, hd)`) and restored unpacked (`3D`) forward paths with explicit shape assertions; fixes upstream `rope_seq_len_scaling_factor` attr typo; adds `LlamaRMSNorm` to `SpectralMupParametrizator` / `LearningRateForSpectralMup` alongside `StandardParametrizator` (unit init `1.0`).
  - Fixes `get_custom_weight_decay_for_named_parameters` `UnboundLocalError`/stale-`tied_name` bug in `src/nanotron/helpers.py` so `weight_decay_exclude_named_params: [".*norm.*"]` cleanly excludes all layer norms plus `q_norm`/`k_norm`.
  - Fixes 5 upstream crashes at `a1d47c7`: `datatrove==0.11.0` `DatatroveFolderDataset` kwargs (`data_folder=`, `filename_pattern="*.ds"`, `positions_from_eos_token_id=eos_token_id`), multi-epoch `item % len(self)` wrap in `TokenizedBytesFolderDataset.__getitem__`, local-path `assert "s3" in dataset.folder_path` in `BlendableDataset.get_consumption_stats()`, `nemo_dataset/helpers.cpp` `Makefile`/`dataset_utils.py` (`PYTHON=sys.executable` + `sysconfig`), and `weights_only=False` on all 5 `torch.load` resume calls for PyTorch ≥ 2.6.
- **`train/requirements.txt`** (train env only): 21 exact-pinned direct dependencies verified for Python 3.11 + CUDA 12.6 (`torch==2.8.0+cu126`, `numpy==2.4.6`, `numba==0.68.1`, `transformers==5.27.1`, `tokenizers==0.23.3`, `safetensors==0.8.0`, base `datatrove==0.11.0` without `[io,processing]`, `einops==0.8.2`, `pybind11==3.1.0`, `setuptools`/`wheel`/`ninja`/`psutil`, `datasets`, `dacite`, `pyyaml`, `packaging`, `tqdm`, `torchtyping`, `wandb`).
- **`train/setup_gpu.sh`** (bash, `set -euo pipefail`):
  1. Idempotently clone nanotron into `train/.nanotron`, reset/check out `a1d47c7`, and apply `git -C train/.nanotron apply ../nanotron-qk-norm.patch`.
  2. `uv venv train/.venv --python 3.11`.
  3. **Two-stage install:** Stage 1 installs `train/requirements.txt` (with CUDA 12.6 PyTorch index). Stage 2 installs the ABI-matched prebuilt `flash-attn==2.8.3` (`cu12torch2.8`) wheel (falling back to `--no-build-isolation` source build if needed).
  4. `uv pip install --python train/.venv --no-deps -e train/.nanotron` (`--no-deps` sidesteps nanotron's stale `numpy<2` metadata) and precompiles `nemo_dataset` helpers via `make`.
  5. Full import & `Qwen2Config(qk_norm=True)` verification in `train/.venv/bin/python`.
- `.gitignore` includes `wandb/`, `train/.nanotron/`, and `train/.venv/`.
- **`src/rai/train_config.py`**, with `nanotron_config(shape: Shape, shard_dir: Path, tokenizer_dir: Path, run_dir: Path, seed: int, n_gpus: int, lr: float = 1e-3, max_steps: int | None = None) -> dict`. Reads `shard_dir/manifest.json` and emits the nanotron YAML dict:
  - model: `Qwen2Config` fields from `shape`:
    - `hidden_act: silu`, `tie_word_embeddings: true`, `attention_bias: false`, **`rope_interleaved: false`**, **`log_attn_probs: false`** (upstream defaults `log_attn_probs` to `True`, wasting VRAM and logging per-head attention probs);
    - `qk_norm: true`, `_use_doc_masking: true`, `_use_qkv_packed: true`, `_attn_implementation: flash_attention_2`;
    - `vocab_size`, `eos_token_id: 1`, `bos_token_id: 0` from the manifest;
    - `max_position_embeddings: shape.context`, `rope_theta: shape.rope_theta`.
  - `model.init_method: {std: 0.02, scaling_method: NUM_LAYERS}` (Standard Parameterization for Exp 2; recorded deviation from ADR 0004/0005), `dtype: bfloat16`, `make_vocab_size_divisible_by: 1`.
  - tokens:
    - `sequence_length: 4096`, `micro_batch_size: 4`, `global_batch = 128` sequences (mbs=4 avoids ~66–86 GiB peak logits/CE VRAM OOM on 128k at mbs=8);
    - `batch_accumulation_per_replica = 128 // (n_gpus * 4)`; raise `ValueError` unless `n_gpus * 4` divides `128`;
    - `train_steps = max_steps if max_steps is not None else tokens // (128 * 4097)`; **raise `ValueError` if `train_steps < 1`**.
  - optimizer: AdamW with `adam_beta1 0.9`, `adam_beta2 0.95`, `adam_eps 1e-8`, `weight_decay 0.1`, **`weight_decay_exclude_named_params: [".*norm.*"]`** (upstream defaults to `[]` and uses start-anchored `re.match`; `".*norm.*"` excludes `input_layernorm`, `post_attention_layernorm`, `final_layer_norm`, `q_norm`, `k_norm` and zero non-norm weights), `clip_grad 1.0`, **`zero_stage: 1`** (sharded optimizer states save ~3.3 GiB VRAM/GPU with ~1× total checkpoint disk), `accumulate_grad_in_fp32 true`.
  - LR schedule (WSD): `learning_rate=lr`, `lr_warmup_style linear`, `lr_warmup_steps = min(1000, round(0.05*train_steps))`, `lr_decay_style linear`, `lr_decay_starting_step = round(0.8*train_steps)`, `lr_decay_steps = train_steps - lr_decay_starting_step`, `min_decay_lr = 0.05*lr`.
  - data: one stage named `stable`, with `dataset_folder: [shard_dir]`, `tokenizer_name: tokenizer_dir`, `vocab_size`, `token_size_in_bytes` from the manifest, `shuffle_files: false`, `skip_in_stream: false`, `return_positions: true` and `seed`.
  - checkpoints: `checkpoints_path: run_dir/checkpoints`, **`checkpoint_interval: max(1, lr_decay_starting_step // 4)`** (provides crash recovery through the stable phase and lands on `lr_decay_starting_step`), `save_final_state: true`.
  - parallelism: `dp=n_gpus`, `tp=1`, `pp=1`, `context_parallel_size=1`, `expert_parallel_size=1`.
  - general: `project: rai-exp2`, `run: run_dir.name`, `seed`.
  - `tokenizer.tokenizer_name_or_path: tokenizer_dir`.
- **`train/launch.py`**: `uv run python train/launch.py --shape 150m --shards outputs/shards/exp2/bpe-64k-ro70 --seed 0 --gpus 8 [--lr 1e-3] [--max-steps N] [--run-name NAME] [--overwrite] [--allow-dirty] [--dry-run]`.
  - Run dir: `outputs/runs/exp2/<shape>-<tokenizer_name>-s<seed>/` (appending `-lr<lr>` when `lr != 1e-3`, or `outputs/runs/exp2/<run_name>/` when `--run-name` is passed). **Refuses a non-empty `run_dir` unless `--overwrite` is given** (prevents B2 smoke / B3 128k and divergence-rerun collisions).
  - Writes `config.yaml` there.
  - Refuses a dirty tree (`git_state()["dirty"]`) unless `--allow-dirty`, which is recorded.
  - Writes `manifest.json` with `run_record(seed=)`, `shape`, `upstream_record(shard manifest)`, `tokenizer_sha256`, `config_record(config.yaml)`, `hardware` (output of `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader`, null if absent), `tracker: {wandb_project, wandb_run, mode}`, AND **train-env provenance**: `nanotron_commit` (from `git -C train/.nanotron rev-parse HEAD` if present, else pinned commit), `nanotron_patch_sha256` (`train/nanotron-qk-norm.patch`), `train_requirements_sha256` (`train/requirements.txt`), and `train_venv_freeze` (sorted output of `uv pip freeze --python train/.venv` if present, else null).
  - Sets `WANDB_DIR=<run_dir>` in the child environment; W&B mode is `online` if `WANDB_API_KEY` is set, else sets `WANDB_MODE=offline` and records `offline`.
  - Runs `CUDA_DEVICE_MAX_CONNECTIONS=1 train/.venv/bin/torchrun --nproc_per_node=<gpus> train/.nanotron/run_train.py --config-file <run_dir>/config.yaml`, streaming stdout/stderr to both console and `<run_dir>/train.log` in Python (or `pipefail`) and **propagating `torchrun`'s exit code** (never `tee`'s).
  - `--max-steps` overrides `train_steps` and scales the schedule from it (smoke/dry-run only).
  - `--dry-run` writes config and manifest without launching.
- `tests/test_train_config.py`:
  - `token_size_in_bytes` is 2 for a 64000-vocab manifest and 4 for 96000;
  - `micro_batch_size` is 4, `zero_stage` is 1, `rope_interleaved` is `False`, `log_attn_probs` is `False`, `weight_decay_exclude_named_params == [".*norm.*"]`, `checkpoint_interval == lr_decay_starting_step // 4`;
  - `train_steps` equals `tokens // 524416`, and `tokens < 524416` without `max_steps` raises `ValueError`;
  - the decay starts at 80%;
  - `n_gpus=3` raises `ValueError`;
  - the 150M config's model fields equal `SHAPES["150m"]`;
  - `launch.py --dry-run` on a fake shard dir writes `config.yaml` and a manifest with `shards` upstream sha256 plus `nanotron_patch_sha256` / `train_requirements_sha256`, includes shape/LR in `run_dir`, and refuses a non-empty `run_dir` without `--overwrite`.

#### A6. Checkpoint conversion and forward-pass logit parity (M4)
- Create `tools/convert_nanotron_model.py`, self-contained like `tools/convert_neurograf_model.py` and runnable in either `train/.venv` (recommended on CUDA 12.x GPU hosts) or the repo env (CPU / CUDA 13+): `train/.venv/bin/python tools/convert_nanotron_model.py --checkpoint outputs/runs/exp2/<run>/checkpoints/<step> --config outputs/runs/exp2/<run>/config.yaml --out artifacts/models/exp2/<run> [--check-parity]`.
  - `load_nanotron_state(ckpt) -> dict[str, Tensor]`: walks `ckpt/model/**.safetensors` (each file stores tensor key `"data"`). Parses **both** sharded files (`model_<leaf>_pp-rank-0-of-1_tp-rank-0-of-1.safetensors`: `token_embedding`, `qkv_proj`, `o_proj`, `gate_up_proj`, `down_proj`) **and** unsharded files (`model_<leaf>.safetensors`: `input_layernorm`, `post_attention_layernorm`, `final_layer_norm`, `q_norm`, `k_norm`), joining relative dir parts plus `<leaf>` with `.`. Raises on any `tp-rank-*-of-N` with N > 1.
  - `to_hf(state, mcfg) -> dict`:
    - split `qkv_proj` rows into `[H*hd, KV*hd, KV*hd]` → `q_proj`, `k_proj`, `v_proj`;
    - split `gate_up_proj` rows in half → `gate_proj`, `up_proj`;
    - `attn.q_norm` → `self_attn.q_norm`, `attn.k_norm` → `self_attn.k_norm`;
    - norms, `o_proj` and `down_proj` map one-to-one;
    - embedding → `model.embed_tokens.weight`; final norm → `model.norm.weight`;
    - when `tie_word_embeddings: true`, nanotron does not write `model.lm_head.pp_block.weight` on disk (if present, verify equality with `token_embedding.weight`); always populate `hf_state["lm_head.weight"] = hf_state["model.embed_tokens.weight"]` before loading (`Qwen3ForCausalLM.load_state_dict(strict=True)` requires `lm_head.weight` even with `tie_word_embeddings=True`);
    - raise on any unmapped nanotron key.
  - Build a `transformers.Qwen3Config` with: `hidden_size`, `intermediate_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `rms_norm_eps`, `rope_parameters={"rope_type": "default", "rope_theta": ...}`, `max_position_embeddings=4096`, `vocab_size`, `tie_word_embeddings=True`, `attention_bias=False`, `hidden_act="silu"`, `bos_token_id=0`, `eos_token_id=1`, `dtype="bfloat16"`.
  - Cast/assign weights to `bfloat16` (`model.load_state_dict(hf_state, strict=True, assign=True)` followed by `model.tie_weights()` and `model.to(torch.bfloat16)` so `save_pretrained` writes bf16 safetensors rather than 2× fp32), call `save_pretrained(out)`, and copy the tokenizer files from the run's tokenizer dir.
  - Write `out/manifest.json`: `run_record`, checkpoint path and per-file sha256, parity metrics (when run), and `upstream_record(run manifest)`.
- **`--check-parity` (replaces `--check-loss`).** Runs direct forward-pass logit parity between nanotron (loaded inside `train/.venv`) and the converted HF `Qwen3ForCausalLM` on a fixed deterministic 2–4 sequence probe batch (no `Nanoset` chunk-index mismatch, no smoke-shard EOF crash, no 200-step loss drift, and no cross-doc label ambiguity).
  - Asserts `max_abs_diff < 1e-2` in `bfloat16` (`< 1e-3` in `float32`) across all logits; exits 1 on failure and records `max_abs_diff`, `mean_abs_diff` and `dtype` in `out/manifest.json`.
  - Directly verifies QK-norm placement/shapes, RoPE convention (`rope_interleaved: false`), GQA projection splits, and tied embeddings.
- `tests/test_convert_nanotron_model.py`, CPU:
  - build a random tiny `Qwen3ForCausalLM` in bf16;
  - write its weights in nanotron layout (both with and without `model.lm_head.pp_block.weight`) using an inverse mapping defined in the test;
  - convert;
  - assert saved safetensors dtype is `bfloat16`, logits are equal (`max abs diff < 1e-5` in fp32 / `< 1e-2` in bf16), and an extra unknown file raises.

#### A7. Eval provenance (E1) and `ro_bpb` (E2)
- E1 in `eval/run.py`:
  - `command()` always appends `--log_samples`;
  - `eval_manifest` records `model_revision`: for a local dir, `{path, files: files_record(config.json, *.safetensors)}`; for a Hub id, `HfApi().model_info(id).sha`, with null plus the error on failure, mirroring `rai.manifest.hub_dataset_revision`.
  - Forward `--limit` (integer or fraction `< 1`) to `rai_bpb` tasks so quick checks don't score all 4,882+ heldout docs and `for_report: false` stays consistent.
  - Keep output paths consistent between `eval/run.py` (`outputs/eval/<mangled_model>/ro_bpb`) and `eval/bpb.py` / `compare_bpb.py`.
  - Update `tests/test_eval.py` for these changes.
  - Byte-normalised multiple-choice scoring is left to E4: no multiple-choice task is judged at 150M.
- Create `src/rai/bpb.py`:
  - `doc_bits(model, ids: list[int], window: int = 4096, stride: int = 2048) -> float`: feeds `ids` directly with **no `[EOS]` prefix** (matches document-masked training where documents start at `pos=0` without a preceding `EOS`). Window 0 feeds `ids[0:window]` and sums cross-entropy (`reduction="sum"`, fp32 logits) predicting `ids[1:min(len(ids), window)]`. Each subsequent window `j >= 1` starts at `start = j * stride`, feeds `ids[start:start + window]`, and scores only the newly covered suffix `ids[prev_end:end]` (the second half when `stride = window // 2`, giving ≥ 2048 tokens of context and eliminating cold-start resets on long `legal`/`books` documents). Returns total bits (`/ ln 2`). Every token in `ids[1:]` is predicted once. (Documents with `< 2` tokens contribute 0 bits.)
  - `score_domains(model, tok, domains: dict[str, list[tuple[id, text]]]) -> dict` returns, per domain, `docs: [{id, bits, bytes}]` (`bytes = len(text.encode())`), Kish effective sample size `n_eff`, and `bpb = Σbits / Σbytes`.
  - `bpb_diff(a: list[(bits, bytes)], b: list[(bits, bytes)], resamples: int = 10_000, seed: int = 0) -> {diff, lo, hi, p_value}`: point estimate `bpb(a) - bpb(b)`, 95% paired bootstrap over documents (`10,000` resamples, decoupled deterministic RNG seed per `(domain, arm_a, arm_b)`), plus two-sided bootstrap p-value for Holm correction. Raise `ValueError` on unequal/empty inputs or mismatched IDs.
- Create `eval/bpb.py`: `train/.venv/bin/python eval/bpb.py --model artifacts/models/exp2/<run> --out outputs/eval/<run>/ro_bpb` (use `train/.venv` on CUDA 12.x hosts so torch runs on GPU rather than falling back to CPU; `uv run --extra eval` works on CPU or CUDA 13+).
  - Domains:
    - Decision domains: `web` (`artifacts/heldout/web.jsonl`), `wiki` (`eval/tokenizer/wiki.jsonl`), **`legal_ws_collapsed`** (whitespace-collapsed `eval/tokenizer/legal.jsonl`, because raw `legal.jsonl` has 14% Wikisource layout-space padding — up to 61% spaces in Annex tables — that inflates `neurograf-560m` BPB 4.6× from `0.5606` to `2.5938`).
    - Reported domains & non-regression guardrails: raw `legal` (`eval/tokenizer/legal.jsonl`, diagnostic), `books` (`eval/tokenizer/books.jsonl`), `en` (`artifacts/heldout/en.jsonl`), `code` (`corpora/other_150m/code/heldout.jsonl`), `maths` (`corpora/other_150m/maths/heldout.jsonl`).
    - Each required domain exits 2 if missing.
  - Supports both local model directories and Hub model IDs: loads local `tokenizer.json` with `encode_raw` when present, otherwise `AutoTokenizer.from_pretrained(model)` without adding special tokens; local `model/manifest.json` is recorded as upstream when present (Hub `sha` otherwise).
  - Runs bf16 on CUDA if available (exit with a warning/error if `--require-cuda` is set and CUDA is unavailable), else CPU.
  - Writes `scores.json` and `manifest.json` (`run_record`, `heldout_texts` record, model manifest upstream or Hub revision, `for_report`).
  - `--limit N` (or `--max-docs N`; accepts int or fraction `< 1`) caps docs per domain and marks `for_report: false`.
- `eval/suites.yaml`: set `ro_bpb` to `status: ready, runner: rai_bpb`. In `eval/run.py`, a task with `runner: rai_bpb` runs `[sys.executable, "eval/bpb.py", "--model", model, "--out", str(out_dir)]` (forwarding `--limit` when passed) instead of lm-eval.
- Create `eval/compare_bpb.py` (experiment 2 decision; rule in step B4):
  - Uses canonical candidate IDs (`bpe-64k-ro70`, `bpe-96k-ro70`, `bpe-128k-ro70`): e.g. `uv run python eval/compare_bpb.py --arm bpe-64k-ro70=outputs/eval/150m-bpe-64k-ro70-s0/ro_bpb --arm bpe-64k-ro70=outputs/eval/150m-bpe-64k-ro70-s1/ro_bpb --arm bpe-96k-ro70=... --arm bpe-128k-ro70=... --out reports/exp2/bpb` (repeatable `--arm <candidate>=<dir>` collects multiple seeds per candidate).
  - Computes seed-averaged BPB, Holm-corrected paired-doc bootstrap CIs (`10,000` resamples, decoupled per-domain/pair seeds), pre-registered practical equivalence margin, and writes `bpb.json` and `bpb.md`.
- `tests/test_bpb.py`:
  - property test: for a fake model returning fixed logits, `doc_bits` with `window=8, stride=4` equals a direct full-sequence computation (no `[EOS]` prefix) for any length 2–40, i.e. strided windowing neither drops nor double-counts tokens;
  - bits per byte is unchanged when two tokenizers split the same text differently but assign the same total bits;
  - `bpb_diff` of an arm with itself gives `diff == lo == hi == 0`;
  - mismatched document IDs raise;
  - `compare_bpb` decision cases: clear winner (exceeds practical margin + Holm CI excludes 0), within practical margin (smallest wins even if CI excludes 0), within Holm CI (smallest wins), seed-averaged improvement (never inverted by sign-blind spread), and split by domain (`needs_team_ratification: true`).

#### A8. Freeze tool (T3, provisional)
- Move `check_special_ids` from `tokenizer/train.py` into `src/rai/tokenization.py` (raising `ValueError` instead of `SystemExit`) and update `tokenizer/train.py` to import it.
- Create `tokenizer/freeze.py`: `uv run python tokenizer/freeze.py --candidate artifacts/tokenizers/<name> --status provisional --exp2 reports/exp2/bpb.json --gate reports/tokenizer/gate.json [--allow-split] [--replace]`.
  - Uses canonical candidate ID (`Path(candidate).name`, e.g. `bpe-64k-ro70`): refuses unless it equals `bpb.json["choice"]["candidate"]` and `gate.json["tokenizers"]` (matched by `Path(k).name`) lists the candidate as pass.
  - **Refuses if `bpb.json["needs_team_ratification"]` is `true` unless `--allow-split` (alias `--ratified`) is explicitly passed**, recording the override in `FROZEN.json`.
  - Before writing, verifies:
    - every special token holds its ID 0–127 via `rai.tokenization.check_special_ids`;
    - `tokenizer_config.json`, `chat_template.jinja` and `AutoTokenizer.from_pretrained` parity (`len == vocab_size`, `bos=0`, `eos=1`, `pad=2`);
    - **Transformers 4.x compatibility:** candidate `tokenizer_config.json` files saved by `transformers==5.27.1` emit `"tokenizer_class": "TokenizersBackend"`, which fails on Transformers 4.x and older vLLM/SGLang. Normalize `"tokenizer_class"` to `"PreTrainedTokenizerFast"` (or verify/rewrite incompatible v5-only keys cleanly) and verify `AutoTokenizer.from_pretrained` still round-trips identically before hashing/freezing.
  - Copies `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` and `manifest.json` to `tokenizer/frozen/<name>/`.
  - Writes `FROZEN.json`: `name`, `status` (`provisional`|`final`), `tokenizer_json_sha256`, `vocab_size`, `special_tokens` (`{token: id}` for all 128), `ratified_override` (bool), the sha256 of the gate and exp2 reports, `run_record()`.
  - If `tokenizer/frozen/` already holds a different name, refuse unless `--replace` is given; the 500M plan uses that.
- `tests/test_frozen_tokenizer.py`: skipped with a reason while `tokenizer/frozen/` is empty. Once frozen, it asserts:
  - the `tokenizer.json` sha256 equals the literal `FROZEN_SHA256`, written into the test in step C1;
  - vocab size;
  - `token_to_id(t) == i` for `special_tokens()`;
  - `encode_raw(tok, "<think>")` does not contain 11;
  - `tokenizer_config.json` does not lock in `TokenizersBackend`.

#### A9. Card, publish tool and licence (R1 subset, R2, R3, R4; F2 licence only)
- Create `configs/release/hub.yaml`:
  - `org: null`, `tokenizer_repo: rai-tokenizer`;
  - a comment saying `org` is an ADR 0007 open item and the publish tool refuses uploads while it is null.
- Create `src/rai/cards.py`, with `tokenizer_card(frozen_dir: Path, gate: dict, exp2: dict) -> str`. It renders `README.md`:
  - YAML front matter: `license: apache-2.0`, `language: [ro, en]`, `library_name: transformers`, `tags: [tokenizer]`;
  - a status banner: provisional (the vocabulary may change after the 500M confirmation, experiment 5, which tests at least the top-2 vocabularies) or final;
  - design facts from ADR 0002 (normaliser, pre-tokeniser, the 128 special tokens table, the ChatML template);
  - the candidate's curated reduction against each baseline, plus web and en, from `gate.json`;
  - the experiment 2 bpb table (seed-averaged + per-seed, Holm CIs, `legal_ws_collapsed` and non-Ro guardrails) and decision from `bpb.json`;
  - provenance: commit, `FROZEN.json` hashes, held-out manifest hash;
  - a loading snippet: `AutoTokenizer.from_pretrained("<org>/<repo>")`.
- Create `tools/publish.py`: `uv run python tools/publish.py tokenizer [--dry-run] [--public]`.
  - Stages the frozen files and `README.md` into `outputs/release/tokenizer/`.
  - Prints each file with its sha256.
  - Refusals, each `error:` with exit 1:
    - the tokenizer sha256 does not match `FROZEN.json`;
    - dirty tree;
    - `--public` while `status != "final"`;
    - `--public` while any training source in the frozen tokenizer's `manifest.json` lacks `verified: true` (Constitution Principle V / ADR 0007; private provisional upload in C2 remains allowed);
    - not a dry run and `org` is null;
    - not a dry run and `HF_TOKEN` is unset.
  - Otherwise `HfApi().create_repo(f"{org}/{repo}", repo_type="model", private=not public, exist_ok=True)` and `upload_folder(...)` with commit message `tokenizer <status> <sha256[:12]>`.
  - Writes `outputs/release/tokenizer/manifest.json` with the Hub commit OID.
- Add `LICENSE`: the Apache 2.0 text from https://www.apache.org/licenses/LICENSE-2.0.txt, with an explicit scope notice excluding `eval/tokenizer/{wiki,legal,books}.jsonl` (licensed separately under CC BY-SA 4.0; also add `eval/tokenizer/LICENSE` referencing CC BY-SA 4.0).
- Add `NOTICE`: explicitly state the CC BY-SA 4.0 terms for `eval/tokenizer/{wiki,legal,books}.jsonl` — attribution to Romanian Wikipedia and Romanian Wikisource contributors, licence URI (`https://creativecommons.org/licenses/by-sa/4.0/`), and modification statement (NFC/cedilla normalisation, CNP masking, subsetting) alongside the manifest reference.
- In `pyproject.toml`, add `license = "Apache-2.0"` and `license-files = ["LICENSE", "NOTICE"]`.
- `tests/test_publish.py`: the dry run on a fixture frozen dir lists files; `--public` with `provisional` fails; `--public` with `final` but any source `verified: false` fails; a non-dry run with `org: null` fails before any network call (monkeypatch `HfApi` to raise if called).

### Phase B: experiment 2 (off-GPU data prep + GPU host runs)

#### B1. Stream (off-GPU on CPU) and shards (parallel Rust on GPU host)
Build the stream on CPU (this Mac or a cheap CPU machine) **before** renting H100s — avoids 6–10 wasted H100-hours while `HeldoutExcluder` runs:
- On CPU (Mac): `uv run python data/build_stream.py configs/mix/exp2.yaml --out outputs/streams/exp2` (7.0 GB parquet across 33 files).
  - On `StreamError`, follow the first contingency under Assumptions.
  - Optionally verify locally with `bpe-64k-ro70` (5.6 GB, confirms ~3.0e9 tokens within 1% and stream sha256) and `outputs/shards/smoke` without writing 96k/128k `.ds` shards to the Mac SSD (which would take ~29 GB).
- After GPU host setup, tokenize all three candidates in parallel Rust on the 64-core GPU host (~2–3 min, avoids uploading 29 GB of raw `.ds` shards over WAN):
  - For each of `bpe-{64,96,128}k-ro70`: `uv run python train/tokenize.py --stream outputs/streams/exp2 --tokenizer artifacts/tokenizers/<c> --out outputs/shards/exp2/<c>`.
  - Build the smoke shard: `uv run python train/tokenize.py --stream outputs/streams/exp2 --tokenizer artifacts/tokenizers/bpe-128k-ro70 --out outputs/shards/smoke --max-docs 130000` (~112.3M tokens = 214 full steps > 200 with zero wrap-around, 428 MB; using 128k also exercises uint32 4-byte tokens).
- **Done when:** the three shard manifests carry the same `stream.sha256`, the 64k shard holds ~3.0e9 tokens (within 1%), and no `tokens.ds.index` files exist.

#### GPU host setup (Vast.ai / SSH, single-session or two-stage \$50-budgeted)
Prerequisites, supplied by the user:
- an on-demand, verified SSH host with `N_GPUS ∈ {1, 2, 4, 8, 16, 32}` NVIDIA H100 80GB (8× or 4× H100 SXM recommended; avoid Blackwell/RTX 5090 on `cu126` and 24 GB GPUs), CUDA ≥ 12.6 driver, **≥ 250 GB** free disk on `/workspace`, and ≥ 32–64 CPU cores;
- `HF_TOKEN` set on the host (for fast datacenter pulls/pushes with the private `rai-llm/rai-runs` bucket via `tools/sync_hub.py`);
- `WANDB_API_KEY` optional (if unset, `train/launch.py` logs offline into each run directory).

On the host (inside `tmux new -s exp2`):
1. Clone the repo into `/workspace/rai` at commit `>= eb1b048`.
2. `uv sync` and `bash train/setup_gpu.sh` (on CUDA 12.x hosts, GPU conversion, parity and `eval/bpb.py` run in `train/.venv`).
3. Stage the ~7.1 GB of inputs (`outputs/streams/exp2/`, `artifacts/tokenizers/bpe-{64,96,128}k-ro70/`, `artifacts/heldout/`, and `corpora/other_150m/{code,maths}/heldout.jsonl`) once from Mac into the private `rai-llm/rai-runs` bucket (or `rsync -aP -e "ssh -p $VAST_PORT"` directly), then pull on the GPU host. (Raw corpora are not needed on the GPU host because the stream is already built.)

**Two-stage budgeted execution (e.g. \$50 + \$50 on Vast.ai):**
Because every 150M arm is independent and global batch size is fixed at `128`, Phase B can be split cleanly across two Vast.ai sessions with zero wasted work:
- **Stage 1 (~\$40–\$50):** setup + tokenize + B2 smoke gate + `bpe-64k-ro70` seed 0 + `bpe-96k-ro70` seed 0 → per-arm backup to `rai-llm/rai-runs` → **destroy** the instance cleanly before starting a 3rd arm.
- **Stage 2 (~\$40–\$60):** fresh instance (pulling the same staged inputs from `rai-llm/rai-runs` in <15 s) → tokenize `128k` (and `64k` / `best_s0` for seed 1) → `bpe-128k-ro70` seed 0 + `bpe-64k-ro70` seed 1 (+ `best_s0` seed 1 if `best_s0 != bpe-64k-ro70`) → per-arm backup → pull all `outputs/eval/` to Mac → run `eval/compare_bpb.py` → **destroy** the instance.
Use `bash train/run_exp2_arm.sh <candidate> <seed>` to run each arm end-to-end (train → convert `--check-parity` → CUDA `eval/bpb.py` → automatic `tools/sync_hub.py push` to `rai-llm/rai-runs`).

#### B2. Smoke run (gates B3)
- `uv run python train/launch.py --shape tiny --shards outputs/shards/smoke --seed 0 --gpus 8 --max-steps 200 --allow-dirty` (writes to `outputs/runs/exp2/tiny-bpe-128k-ro70-s0/`).
- Convert and verify forward-pass logit parity in `train/.venv`: `train/.venv/bin/python tools/convert_nanotron_model.py --checkpoint outputs/runs/exp2/tiny-bpe-128k-ro70-s0/checkpoints/<step> --config outputs/runs/exp2/tiny-bpe-128k-ro70-s0/config.yaml --out artifacts/models/exp2/tiny-bpe-128k-ro70-s0 --check-parity`.
- Score smoke BPB in `train/.venv`: `train/.venv/bin/python eval/bpb.py --model artifacts/models/exp2/tiny-bpe-128k-ro70-s0 --out outputs/eval/tiny-bpe-128k-ro70-s0/ro_bpb --limit 50`.
- **Done when:**
  - training finishes with exit 0;
  - the log shows `qk_norm` parameters in the model summary;
  - `--check-parity` passes (`max abs diff < 1e-2` bf16);
  - `scores.json` has all 7 domains (`web`, `wiki`, `legal`, `books`, `en`, `code`, `maths`) plus `legal_ws_collapsed`.

#### B3. Three arms, seed 0
- For `c` in 64k, 96k, 128k: `uv run python train/launch.py --shape 150m --shards outputs/shards/exp2/bpe-<c>-ro70 --seed 0 --gpus 8` (writes to `outputs/runs/exp2/150m-bpe-<c>-ro70-s0/`). Each is ~1–1.5 h wall time (~5–10 H100-h).
- Convert each with `--check-parity` in `train/.venv`, then run full `eval/bpb.py` (no `--limit`) in `train/.venv`.
- **Divergence rule:** a NaN loss, or a loss more than 1.5× its running minimum after warmup, means rerunning **all three** arms at `--lr 6e-4` (one learning rate for every arm; writes to `...-lr6e-4/` with no collision), with the change recorded in the spec.

#### B4. Second seeds and decision
- **Seed-0 winner (`best_s0`):** the arm with the lowest seed-0 BPB on the most of the three decision domains (`web`, `wiki`, `legal`; ADR 0003). Ties go to the lowest seed-0 BPB pooled over the three, byte-weighted.
- Train **seed 1 on `bpe-64k-ro70`** AND, if `best_s0 != bpe-64k-ro70`, train **seed 1 on `best_s0`** (4 total 150M runs if `64k` wins seed 0; 5 total if `96k` or `128k` wins seed 0). Convert with `--check-parity` and score full `eval/bpb.py`.
- `eval/compare_bpb.py` decision rule, fixed before the runs:
  - **Seed averaging:** for each arm `a` and domain `d`, `bpb_a(d)` is the mean BPB across available seeds (`mean(s0, s1)` for 2-seed arms; `s0` for the remaining single-seed arm). For paired-doc bootstrap (`bpb_diff`), average per-document bits across seeds for 2-seed arms before resampling (`10,000` resamples, decoupled deterministic RNG seed per `(domain, arm_a, arm_b)`).
  - **Within noise / practical equivalence:** for each decision domain `d ∈ {web, wiki, legal_ws_collapsed}`, let `best_d` be the arm with the lowest seed-averaged `bpb(d)`. Arm `a` is **within noise / practically equivalent on `d`** if any of these holds:
    - `a == best_d`;
    - the seed-averaged gap is below the pre-registered practical margin: `bpb_a(d) - bpb_best_d(d) < max(0.005, 0.005 * bpb_best_d(d))` (`0.005` bpb or `0.5%` relative);
    - the **Holm-corrected** (across the 3 decision domains, family-wise α = 0.05) 95% paired-doc bootstrap CI for `bpb_diff(a, best_d)` includes 0.
  - **Choice:** the smallest vocabulary within noise / practical equivalence on all of `web`, `wiki` and `legal_ws_collapsed`.
  - **Split branch:** if no arm qualifies on all three (domains split; ADR 0002 "Reopen if"): the smallest vocabulary within noise / equivalence on `wiki` and `legal_ws_collapsed`; if none, the arm with the lowest seed-averaged pooled `wiki + legal_ws_collapsed` BPB. Set `split: true` and `needs_team_ratification: true` (`tokenizer/freeze.py` refuses until explicitly overridden with `--allow-split` / `--ratified`).
  - **Reported (not deciding):** raw `legal` (diagnostic), `books`, `en`, `code`, `maths` (non-regression guardrails covering the 60% non-Ro mix).
- Generate `reports/exp2/bpb.{json,md}`. `bpb.md` holds:
  - per-seed and seed-averaged BPB for every arm across all 7 domains + `legal_ws_collapsed`;
  - Kish `N_eff` per domain (highlighting `legal`'s `N_eff ≈ 19.3`);
  - pairwise Holm-corrected bootstrap intervals and practical-margin checks against `best_d`;
  - the choice, the rule branch taken, and whether team ratification is required.

#### B5. Teardown (artifact retrieval before terminating GPU host)
Before terminating the rented GPU host, pull all non-reproducible run outputs back to the Mac with `rsync -a` and verify file counts/checksums:
- `reports/exp2/bpb.{json,md}`;
- `outputs/eval/`;
- `outputs/runs/exp2/*/{manifest.json,config.yaml,train.log,wandb/}` (offline W&B logs + manifests);
- converted `artifacts/models/exp2/` (optional if archiving).

### Phase C: provisional freeze and release

#### C1. Freeze
- `uv run python tokenizer/freeze.py --candidate artifacts/tokenizers/<choice> --status provisional --exp2 reports/exp2/bpb.json --gate reports/tokenizer/gate.json` (fails if `needs_team_ratification: true` unless team ratifies and passes `--allow-split`).
- Write the printed sha256 into `FROZEN_SHA256` in `tests/test_frozen_tokenizer.py`.
- Commit **`reports/exp2/bpb.{json,md}`, `tokenizer/frozen/<choice>/`, and `tests/test_frozen_tokenizer.py` together** so the working tree is clean for C2. (`tokenizer/frozen/<choice>/` is 4.7–9.5 MB and needs no LFS.)

#### C2. Card and upload
- `uv run python tools/publish.py tokenizer --dry-run`.
- If `configs/release/hub.yaml` has an `org`: run `tools/publish.py tokenizer` (private). Otherwise stop after the dry run and report that the upload waits for the org name.

#### C3. Record the decisions
- `docs/roadmap.md`:
  - rows M1, M2, M3, M4, E1, E2, S7 (provisional part), X2 → done;
  - T2 → provisional, with the choice;
  - T3 → provisional freeze;
  - R4 → private;
  - each row links `specs/003-vocabulary-choice`.
- `README.md` status table, changed in the same commit as the roadmap.
- ADR 0004 open items:
  - W&B chosen;
  - nanotron pinned at `a1d47c7` with `train/nanotron-qk-norm.patch`, in `train/.venv`;
  - WSD emulated with `lr_decay_starting_step`;
  - Exp 2 used Standard Parameterization (SP); µP applies from 500M onward.
- ADR 0005 open item: final shape ladder lives in `src/rai/model_shapes.py` (fixed `head_dim=128`, TP-divisible KV heads at 500M/1B).
- ADR 0002: the provisional choice, a link to `reports/exp2/bpb.md`, the corrected marginal 64k→128k compute cost (+16% per token / +9.6% iso-data at 500M, +11% / +4.8% at 1B — ADR 0002's 25–45% was total LM-head/body ratio), and the commitment to test at least the top-2 vocabularies at 500M (Exp 5).
- A decision-log row for each of these.

## Critical files and anchors

- `src/rai/tokenization.py` (`encode_raw`, `encode_raw_batch`, `check_special_ids`, `EOS`, `special_tokens`): raw-encoding and special-ID semantics shared across shards, scoring and freezing.
- `src/rai/tokenizer_sample.py` (`HeldoutExcluder`, `heldout_texts`): held-out exclusion (with short-ngram prefilter) reused by the stream builder.
- `src/rai/tokenizer_gate.py:74-87` (`reduction`): the bootstrap pattern extended in `bpb_diff`.
- nanotron `src/nanotron/models/qwen.py` and `src/nanotron/data/` at `a1d47c7`: where `train/nanotron-qk-norm.patch` applies.
- `eval/run.py` (`command`, `eval_manifest`, the main loop): E1 changes, `--limit` forwarding and `rai_bpb` runner dispatch.

## Verification

- After Phase A, on the Mac: `uv run ruff check` and `uv run pytest`. All new tests pass, including these consumer-visible cases:
  - `tests/test_shards.py`: a `<think>` literal stays text and EOS separates docs; uint16 vs uint32; no `tokens.ds.index` written.
  - `tests/test_stream.py`: held-out docs never appear; shares within 1%; deterministic rebuild; `StreamError` names the short source and cleans `out.tmp/`.
  - `tests/test_bpb.py`: strided windowing (`stride=window//2`, no `[EOS]` prefix) equals the full-sequence total; `compare_bpb` uses seed-averaged BPB, practical margin + Holm-corrected CI, and handles the split.
  - `tests/test_convert_nanotron_model.py`: round-trip logits equal; saved dtype is `bfloat16`; tied `lm_head` handled; unknown keys raise.
  - `tests/test_publish.py`: `--public` with provisional status or unverified sources (`verified: false`) is refused; a null org is refused before any network call.
- CPU end-to-end dry run:
  - `uv run python data/build_stream.py` on a fixture config (`tests/fixtures/` paths, `total_reference_tokens: 2e4`);
  - then `train/tokenize.py`;
  - then `train/launch.py --shape tiny --gpus 1 --max-steps 10 --dry-run` (omitting `--max-steps` on a 20k-token fixture raises `ValueError` because `train_steps < 1`);
  - expect `config.yaml` with `token_size_in_bytes: 2`, `micro_batch_size: 4`, `zero_stage: 1`, `rope_interleaved: false`, and manifests chained through `upstream` sha256s plus patch/requirements hashes.
- On the GPU host, B2 is the gate before any 150M run: `--check-parity` passes (`max abs diff < 1e-2` bf16), and `scores.json` has all 7 domains plus `legal_ws_collapsed`.
- After B4, `reports/exp2/bpb.json` contains `choice.candidate` (canonical ID), `rule_branch`, `needs_team_ratification` and every pairwise Holm-corrected interval. `tokenizer/freeze.py` accepts that candidate, refuses any other name, and refuses `needs_team_ratification: true` without `--allow-split`.
- After C1: `uv run pytest tests/test_frozen_tokenizer.py` passes, not skipped, and `git status` is clean.
- After C2: `tools/publish.py tokenizer --dry-run` lists `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `manifest.json`, `FROZEN.json` and `README.md`. If uploaded, the Hub repo shows `private: true`.

## Assumptions and contingencies

- **Exp 2 is an iso-data, iso-body screening test (not iso-FLOP).** At 141.6M body / 3B 64k-ref tokens, `128k` has `N_emb = 48.1%` of total parameters (`272.7M` total), `-5.5%` optimizer steps, higher total FLOPs, and severe rare-token starvation (~13–15% `<500` occurrences, ~25–29% `<1,000`). Exp 5 at 500M therefore **tests at least the top-2 vocabularies**, not just the single 150M winner.
- **Standard Parameterization (SP) in Exp 2.** ADR 0004/0005 specify µP for scaling across widths; Exp 2 trains at a single width (`150m`) using SP, deferring µP to the 500M–8B scaling plan.
- **Data sampler at `a1d47c7`.** `run_train.py` uses `TokenizedBytes` (`TokenizedBytesFolderDataset` + sequential `MegatronPretrainingSampler`; `Nanoset` is commented out). Because `tokens_arm` differs across 64k/96k/128k, chunk boundaries and step counts still differ (and if `Nanoset` is ever re-enabled, global chunk shuffling means arms share the exact document set rather than chunk order or WSD cooldown prefix).
- **A source runs short at 4 passes** (`StreamError` in B1): lower `total_reference_tokens` in `configs/mix/exp2.yaml` to the largest value every source can fill at ≤ 4 passes, rounded down to 0.1e9, keep the shares, rebuild, and record the change in the spec.
- **No GPU host is available** when Phase A and B1 are done: stop after Phase A + B1 verification and report that B2–B5 and C wait for an 8× H100 SSH host and `WANDB_API_KEY`. Do not rent compute without the user.
- **The prebuilt `flash-attn==2.8.3` wheel does not install** for `torch==2.8.0+cu126`: `train/setup_gpu.sh` automatically falls back to building `flash-attn==2.8.3` from source in stage 2 with `--no-build-isolation` (`MAX_JOBS=16`).
- **The parity check fails** on the smoke run: do not start B3. Check `rope_interleaved: false`, QK-norm tensor axes/placement (before RoPE on both packed and unpacked paths), and tied `lm_head`. The check must pass before any 150M run.
- **GPU counts other than 8:** global batch stays 128 sequences at `micro_batch_size: 4`, so `n_gpus` must divide `32` (1, 2, 4, 8, 16, or 32).
- **The Hub organisation** is set to `org: rai-llm` (with private working bucket `rai-llm/rai-runs`) in `configs/release/hub.yaml`. C2 uploads the provisional tokenizer privately once `HF_TOKEN` is exported.
- **Tokenizer training mix bug deferred to Experiment 5 / `final` freeze (recorded in ADR 0002).** In the current `bpe-{64,96,128}k-ro70` manifests, `tokenizer/train.py` read `corpora/other_full/` alphabetically and hit its 30% non-Ro budget from `code` (16.3%) + `en_edu` (13.6%), giving **`maths` 0%** (and 70% Ro came from web only, 0% wiki/legal/books). Because digits are already split 1-by-1 and all three arms share the same mix, this does not block Exp 2's provisional vocab-size screen (`maths`/`code`/`en` are monitored as BPB guardrails); before the `final` public tokenizer freeze (Exp 5, alongside S4 `ro_institutional`), fix `tokenizer/train.py` to use explicit per-source quotas (~65% Ro web+wiki+legal, ~20% En, ~10% code, ~5% maths/LaTeX).
- **The decision is provisional by design.** If 500M (Exp 5, testing top-2 vocabs) disagrees, `tokenizer/freeze.py --replace` re-freezes, and public release waits for `status: final` AND all training sources having `verified: true`.
- **The grammar probe (`ro_grammar_pairs`, roadmap E3) does not exist.** Experiment 2 decides on bits per byte alone, which ADR 0002 allows. ADR 0003's mention of the probe for 150M decisions is not applied here.
