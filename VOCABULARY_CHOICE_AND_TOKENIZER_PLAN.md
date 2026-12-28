# Vocabulary choice (experiment 2) and provisional tokenizer release

## Context

The tokenizer passed its compression gate (five of six candidates; `reports/tokenizer/gate.md`), but the vocabulary is not chosen or frozen. ADR 0002 picks it by training: equal-body 150M models on `bpe-64k-ro70`, `bpe-96k-ro70` and `bpe-128k-ro70`, judged by bits per byte per domain, with the tie-break "smallest vocabulary within noise of the best". This plan builds the missing code, runs that experiment on rented cloud H100s, freezes the winner as **provisional** and releases it to a **private** Hub repo. It goes public only after the 500M confirmation (experiment 5), which gets its own plan later; experiments 3–5, S4 and D5 are not part of this plan.

The end state:
- milestone A code exists: roadmap items M1, M2, M3, M4, E1, E2 and a provisional S7;
- four 150M runs are trained and scored;
- `reports/exp2/bpb.{json,md}` names the provisional vocabulary;
- `tokenizer/frozen/<name>/` is committed, with a test pinning its hash;
- the tokenizer card and publish tool exist, and the upload is private.

## Fixed facts the steps rely on (verified this session)

- **Candidates.** `artifacts/tokenizers/bpe-{64,96,128}k-ro70/` each hold `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` and `manifest.json`.
  - Total vocabulary is 64000 / 96000 / 128000, including the 128 special tokens.
  - `<|end_of_text|>` has ID 1 (`EOS` in `src/rai/tokenization.py`).
  - `artifacts/` and `outputs/` are gitignored.
- **Held-out sets.** Public: `eval/tokenizer/{wiki,legal,books}.jsonl` plus `manifest.json`. Private: `artifacts/heldout/{web,en}.jsonl` plus `manifest.json`.
  - Texts are already normalised.
  - `rai.tokenizer_sample.heldout_texts(dirs)` returns `(texts, record)`.
  - `rai.tokenizer_sample.HeldoutExcluder(texts)` is a callable `text -> bool`.
  - `rai.tokenizer_sample.iter_docs(patterns)` yields `Doc` with `id`, `text` and `metadata`.
- **Romanian training text.** `outputs/full/capped/000_0000{0..3}.parquet` (datatrove parquet; `text`, `id`, `metadata`).
- **Non-Romanian training text.** `corpora/other_150m/{en_edu,code,maths}/train.parquet` (a `text` column only).
  - Sizes: 4.60B, 2.05B and 1.03B characters.
  - A sibling `manifest.json` records licence and revision.
- **Provenance.** `rai.manifest` provides `run_record(config=, seed=, argv=)`, `config_record(path)`, `upstream_record(path)`, `files_record(paths)`, `file_sha256`, `git_state()` and `write_manifest(path, dict)`. Every new script writes its manifest with these.
- **Gate code.** `rai.tokenizer_gate.reduction` shows the paired-bootstrap pattern to copy (`random.Random(seed)`, 1,000 resamples, 2.5/97.5 percentiles).
- **Test conventions.** Scripts are loaded with `importlib.util.spec_from_file_location`; Hypothesis is configured with `@settings(max_examples=N, deadline=None)` inline; there is no conftest. A tiny tokenizer is trained in-test as in `tests/test_tokenizer.py` (`BpeTrainer` with `vocab_size=600` on `tests/fixtures/src_a/docs.jsonl` and `src_b`).
- **nanotron** (pin `a1d47c7ef0f2442a25871e9d5aa4105313d1c37a`, 2026-10-08):
  - Models: `LlamaConfig` and `Qwen2Config`. Neither has QK-norm. There is no WSD decay style.
  - LR schedule: `lr_decay_starting_step`, `lr_decay_steps`, `lr_decay_style` (`linear`, `cosine`, `1-sqrt`) and `min_decay_lr`.
  - Data: `NanosetDatasetsArgs` reads `*.ds` raw token files from `dataset_folder` (non-recursive). If `tokenizer_name` is set in the config, the `.metadata` file is ignored; otherwise it is read.
  - `token_size_in_bytes` is 2 (uint16) or 4 (uint32).
  - Samples are non-overlapping chunks of `sequence_length+1` tokens.
  - Document masking uses the tokenizer's `eos_token_id` when `_use_doc_masking: true`.
  - `run_train.py` asserts `len(AutoTokenizer.from_pretrained(tokenizer_name_or_path)) == model_config.vocab_size`.
  - Launch: `CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --nproc_per_node=N run_train.py --config-file X`.
  - Checkpoints: `<checkpoints_path>/<step>/model/<dotted param path as dirs>/model_<leaf>_pp-rank-0-of-1_tp-rank-0-of-1.safetensors`.
  - Parameter names: `model.token_position_embeddings.pp_block.token_embedding.weight`, and per layer `model.decoder.{i}.pp_block.{input_layernorm,post_attention_layernorm}.weight`, `...attn.qkv_proj.weight` (rows q, then k, then v), `...attn.o_proj.weight`, `...mlp.gate_up_proj.weight` (rows gate, then up) and `...mlp.down_proj.weight`; plus `model.final_layer_norm.pp_block.weight`. `model.lm_head.pp_block.weight` is tied to the embedding.
  - W&B: `general.project` and `general.run`.
  - nanotron needs `numpy<2`, but this repo locks numpy 2.5.5 (datatrove 0.11). **nanotron therefore lives in its own environment, `train/.venv`**, and never in the repo's `uv.lock`.

## Approach

Phase A is CPU code with offline tests and runs on this Mac. Phase B needs the GPU host. Phase C freezes and releases. Each step leaves `uv run pytest` green.

### Phase A: code (CPU, offline-tested)

#### A0. Spec and dependencies
- Create `specs/003-vocabulary-choice/` with `spec.md`, `plan.md` and `tasks.md`, using `.specify/templates/overrides/spec-template.md`.
  - It merges roadmap items M1, M2, M3, M4, E1, E2, S7 (provisional), X2, T3 (provisional) and R2–R4 (tokenizer only), and says so.
  - Fill the Experiment section from this plan: arms, metric, rule (step B4) and a budget of about 40 H100-hours (4 runs at about 10 each, output layer included).
- Set `.specify/feature.json` to `{"feature_directory": "specs/003-vocabulary-choice"}`.
- `uv add pyarrow` (new code imports it directly).
- Add `wandb` only to `train/requirements.txt` (step A5), not to `pyproject.toml`.

#### A1. Batch raw encoding
- Add `encode_raw_batch(tok: Tokenizer, texts: list[str]) -> list[list[int]]` to `src/rai/tokenization.py`.
  - Same flag handling as `encode_raw`: set `encode_special_tokens=True`, call `tok.encode_batch(texts, add_special_tokens=False)`, restore the flag in `finally`.
  - Used by A3 and A4.
- Test in `tests/test_properties_encode_raw.py`: for Hypothesis lists of texts (including a literal `<think>`), `encode_raw_batch` equals `[encode_raw(t) for t in texts]`.

#### A2. Model shapes (M1)
- Create `src/rai/model_shapes.py` with:
  - `@dataclass(frozen=True) class Shape: name, depth, width, n_heads, n_kv_heads, head_dim, intermediate, context=4096, rope_theta=10000.0, rms_norm_eps=1e-6`;
  - `SHAPES: dict[str, Shape]`;
  - `non_embedding_params(s: Shape) -> int`, computed as `depth*(width*H*hd + 2*width*KV*hd + H*hd*width + 3*width*intermediate + 2*width + 2*hd) + width`, which counts QK-norm and the final norm.
- Shapes. All follow ADR 0005's starting point (width = 128 × depth), GQA, SwiGLU, QK-norm and tied embeddings.

| name | depth | width | heads | kv | head_dim | intermediate | non-emb params |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tiny` (smoke only) | 2 | 256 | 4 | 2 | 64 | 768 | — |
| `150m` | 9 | 1152 | 9 | 3 | 128 | 3072 | 127.4M |
| `500m` | 14 | 1792 | 14 | 7 | 128 | 4864 | 501.0M |
| `1b` | 18 | 2304 | 24 | 8 | 96 | 6144 | 1019.3M |

- `1b` uses head_dim 96 so it can have 8 KV heads (ADR 0005) while width stays 128 × depth. `150m` is the nearest shape to 150M under the rule (depth 10 would give 182M).
- `tests/test_model_shapes.py`:
  - the three table values (127.4M, 501.0M, 1019.3M, to 0.1M);
  - `width == 128*depth` for the non-tiny shapes;
  - `n_heads % n_kv_heads == 0` and `n_heads*head_dim == width`.

#### A3. Provisional mix stream (S7)
- Create `configs/mix/exp2.yaml`:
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
- Create `src/rai/stream.py` with `build_stream(cfg: dict, out: Path) -> dict`, which returns the manifest.
  - **Per-source iterator.** Docs come from `iter_docs(paths)` in file order. Pass p (0-based) runs the docs through a shuffle buffer of `shuffle_buffer_docs`, seeded with `random.Random(f"{seed}:{source}:{p}")`.
  - **Held-out exclusion.** A doc is dropped if `HeldoutExcluder(heldout_texts(cfg["heldout"])[0])(text)` is true. The check runs on pass 0 only; dropped IDs are remembered for later passes.
  - **Counting.** Reference tokens are counted with `encode_raw_batch` on the reference tokenizer, in batches of 1,000 docs, plus 1 for the EOS each doc gets in A4.
  - **Interleaving.** A deficit scheduler picks the next doc: among sources still below target, the one with the largest `share*emitted_total - emitted[source]`; ties go to config order. A source stops once its target `share*total` is reached.
  - **Exhaustion.** If a source needs more than `max_passes` passes, raise `StreamError(f"{source}: {have} of {target} reference tokens after {max_passes} passes")`.
  - **Output.** `out/stream-{k:05d}.parquet` with columns `id, source, pass, text`, 100,000 rows per file, in emission order, written to `out.tmp/` and renamed when complete.
  - **Manifest.** `out/manifest.json` holds:
    - `run_record(config=config_record(cfg_path), seed=seed)`;
    - per source: `docs`, `chars`, `reference_tokens`, `passes_used`, `heldout_dropped`;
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
  - a source too small for `max_passes` raises `StreamError` naming it;
  - pass counts are recorded.

#### A4. Tokenized shards (M2)
- Create `src/rai/shards.py` with `write_shards(stream_dir: Path, tokenizer_dir: Path, out: Path) -> dict`.
  - Load `Tokenizer.from_file(tokenizer_dir/"tokenizer.json")`.
  - Read stream files in name order and rows in order. Encode in batches of 1,000 with `encode_raw_batch` and append `EOS` ID 1 after each doc.
  - Write one file, `out/tokens.ds`: little-endian `<u2` if the vocabulary is ≤ 65536, else `<u4`.
  - Write `out/manifest.json` with:
    - `tokenizer_dir`, `tokenizer_sha256`, `vocab_size`, `token_size_in_bytes`, `eos_token_id`;
    - `tokens`, `docs`;
    - `stream: upstream_record(stream_dir/"manifest.json")`;
    - `run_record(...)`.
  - Write to `out.tmp/`, then rename.
- Create `train/tokenize.py`: `uv run python train/tokenize.py --stream outputs/streams/exp2 --tokenizer artifacts/tokenizers/bpe-64k-ro70 --out outputs/shards/exp2/bpe-64k-ro70`. It refuses an existing `--out`.
- `tests/test_shards.py`:
  - reading `tokens.ds` back with numpy and splitting on EOS gives exactly `encode_raw` of each stream text;
  - the dtype is 2 bytes for a 600-token tokenizer;
  - a monkeypatched vocab size of 70000 gives 4 bytes;
  - a text containing `<think>` round-trips as text: its IDs contain no special ID 0–127 except the trailing EOS.

#### A5. nanotron environment, QK-norm patch, config generator and launcher (M1, M3)
- **`train/nanotron-qk-norm.patch`**, a git diff against nanotron at the pinned commit. It adds Qwen3-style QK-norm:
  - `src/nanotron/config/models_config.py`: field `qk_norm: bool = False` on `Qwen2Config`.
  - `src/nanotron/models/qwen.py`, `Qwen2Attention.__init__`:
    - if `config.qk_norm`, `assert tp_pg.size() == 1, "qk_norm supports tp=1 only"`;
    - `self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)` and `self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)`, where `RMSNorm` is the file's `LlamaRMSNorm` import, not Triton.
  - `Qwen2Attention._forward_packed`, before the rotary call:
    - `if self.config.qk_norm:`
    - `q = self.q_norm(q)`
    - `kv = torch.stack([self.k_norm(kv[:, :, 0]), kv[:, :, 1]], dim=2)`
  - In whichever init path raises on uninitialised parameters (`Qwen2ForTraining.init_model_randomly`, or the per-module init it calls), initialise `*.attn.q_norm.weight` and `*.attn.k_norm.weight` to 1, exactly like `input_layernorm.weight`. Find that branch by grepping `layernorm` in `qwen.py` and the trainer's init code.
- **`train/requirements.txt`** (train env only):
  - `torch==2.7.1` (CUDA 12.6 index), `flash-attn==2.8.3`;
  - `transformers==5.27.1`, `tokenizers==0.23.3`, `safetensors==0.8.0`;
  - `datatrove[io,processing]==0.11.0`, `numpy>=2`, `numba`, `datasets`;
  - `dacite`, `pyyaml`, `packaging`, `tqdm`, `torchtyping`, `wandb`.
- **`train/setup_gpu.sh`** (bash, `set -euo pipefail`):
  1. Clone nanotron into `train/.nanotron`, check out the pin and `git apply ../nanotron-qk-norm.patch`.
  2. `uv venv train/.venv --python 3.11`.
  3. `uv pip install --python train/.venv -r train/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126` (flash-attn with `--no-build-isolation`).
  4. `uv pip install --python train/.venv --no-deps -e train/.nanotron`. `--no-deps` sidesteps nanotron's stale `numpy<2` pin.
  5. Print `python -c "import nanotron, flash_attn; print('ok')"`.
- Add `train/.nanotron/` and `train/.venv/` to `.gitignore`.
- **`src/rai/train_config.py`**, with `nanotron_config(shape: Shape, shard_dir: Path, tokenizer_dir: Path, run_dir: Path, seed: int, n_gpus: int, lr: float = 1e-3) -> dict`. It reads `shard_dir/manifest.json` and emits the nanotron YAML dict, with the same keys as nanotron's `examples/config_qwen.yaml` and these values:
  - model: `Qwen2Config` fields from the shape:
    - `hidden_act: silu`, `tie_word_embeddings: true`, `attention_bias: false`;
    - `qk_norm: true`, `_use_doc_masking: true`, `_attn_implementation: flash_attention_2`;
    - `vocab_size` and `eos_token_id: 1`, `bos_token_id: 0` from the manifest;
    - `max_position_embeddings: 4096`, `rope_theta: 10000.0`.
  - `model.init_method: {std: 0.02, scaling_method: NUM_LAYERS}`, `dtype: bfloat16`, `make_vocab_size_divisible_by: 1`.
  - tokens:
    - `sequence_length: 4096`, `micro_batch_size: 8`, `global_batch = 128` sequences;
    - `batch_accumulation_per_replica = 128 // (n_gpus*8)`; raise `ValueError` unless `n_gpus*8` divides 128;
    - `train_steps = tokens // (128*4097)`.
  - optimizer: AdamW with `adam_beta1 0.9`, `adam_beta2 0.95`, `adam_eps 1e-8`, `weight_decay 0.1`, `clip_grad 1.0`, `zero_stage 0`, `accumulate_grad_in_fp32 true`.
  - LR schedule (WSD): `learning_rate=lr`, `lr_warmup_style linear`, `lr_warmup_steps = min(1000, round(0.05*train_steps))`, `lr_decay_style linear`, `lr_decay_starting_step = round(0.8*train_steps)`, `lr_decay_steps = train_steps - lr_decay_starting_step`, `min_decay_lr = 0.05*lr`.
  - data: one stage named `stable`, with `dataset_folder: [shard_dir]`, `tokenizer_name: tokenizer_dir`, `vocab_size`, `token_size_in_bytes` from the manifest, `shuffle_files: false`, `skip_in_stream: false`, `return_positions: true` and `seed`.
  - checkpoints: `checkpoints_path: run_dir/checkpoints`, `checkpoint_interval: lr_decay_starting_step`, so the last stable checkpoint is kept for later cooldown branches; `save_final_state: true`.
  - parallelism: `dp=n_gpus`, `tp=1`, `pp=1`, `context_parallel_size=1`, `expert_parallel_size=1`.
  - general: `project: rai-exp2`, `run: f"{tokenizer_dir.name}-s{seed}"`, `seed`.
  - `tokenizer.tokenizer_name_or_path: tokenizer_dir`.
- **`train/launch.py`**: `uv run python train/launch.py --shape 150m --shards outputs/shards/exp2/bpe-64k-ro70 --seed 0 --gpus 8 [--lr 1e-3] [--max-steps N] [--allow-dirty]`.
  - Run dir: `outputs/runs/exp2/<tokenizer name>-s<seed>/`, where the tokenizer path comes from the shard manifest.
  - Writes `config.yaml` there.
  - Refuses a dirty tree (`git_state()["dirty"]`) unless `--allow-dirty`, which is recorded.
  - Writes `manifest.json` with `run_record(seed=)`, the shape, `upstream_record(shard manifest)`, `tokenizer_sha256`, `config_record(config.yaml)`, `hardware` (output of `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader`, null if absent) and `tracker: {wandb_project, wandb_run, mode}`.
  - W&B mode is `online` if `WANDB_API_KEY` is set, else it sets `WANDB_MODE=offline` and records `offline`.
  - Runs `CUDA_DEVICE_MAX_CONNECTIONS=1 train/.venv/bin/torchrun --nproc_per_node=<gpus> train/.nanotron/run_train.py --config-file <run_dir>/config.yaml`, teeing stdout and stderr to `<run_dir>/train.log`.
  - `--max-steps` overrides `train_steps` and scales the schedule from it (smoke only).
  - `--dry-run` writes config and manifest without launching.
- `tests/test_train_config.py`:
  - `token_size_in_bytes` is 2 for a 64000-vocab manifest and 4 for 96000;
  - `train_steps` equals `tokens // 524416`;
  - the decay starts at 80%;
  - `n_gpus=3` raises `ValueError`;
  - the 150M config's model fields equal `SHAPES["150m"]`;
  - `launch.py --dry-run` on a fake shard dir writes `config.yaml` and a manifest whose `shards` upstream sha256 matches.

#### A6. Checkpoint conversion (M4)
- Create `tools/convert_nanotron_model.py`, self-contained like `tools/convert_neurograf_model.py` and runnable in the repo env (torch, safetensors, transformers; no nanotron): `uv run --extra eval python tools/convert_nanotron_model.py --checkpoint outputs/runs/exp2/<run>/checkpoints/<step> --config outputs/runs/exp2/<run>/config.yaml --out artifacts/models/exp2/<run>`.
  - `load_nanotron_state(ckpt) -> dict[str, Tensor]`: walks `ckpt/model/**.safetensors`. The parameter name is the relative dir parts plus the leaf from `model_<leaf>_pp-rank-0-of-1_tp-rank-0-of-1.safetensors`, joined by `.`. Each file's single tensor is the value. It raises on any `tp-rank-*-of-N` with N > 1.
  - `to_hf(state, mcfg) -> dict`:
    - split `qkv_proj` rows into `[H*hd, KV*hd, KV*hd]` → `q_proj`, `k_proj`, `v_proj`;
    - split `gate_up_proj` rows in half → `gate_proj`, `up_proj`;
    - `attn.q_norm` → `self_attn.q_norm`, `attn.k_norm` → `self_attn.k_norm`;
    - norms and `o_proj` and `down_proj` map one-to-one;
    - embedding → `model.embed_tokens.weight`; final norm → `model.norm.weight`;
    - `lm_head` is absent (tied);
    - raise on any unmapped nanotron key.
  - Build a `transformers.Qwen3Config` with: `hidden_size`, `intermediate_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `rms_norm_eps`, `rope_theta`, `max_position_embeddings=4096`, `vocab_size`, `tie_word_embeddings=True`, `attention_bias=False`, `hidden_act="silu"`, `bos_token_id=0`, `eos_token_id=1`, `torch_dtype="bfloat16"`.
  - Load with `Qwen3ForCausalLM`, `load_state_dict(strict=True)`, `save_pretrained(out)`, and copy the tokenizer files from the run's tokenizer dir.
  - Write `out/manifest.json`: `run_record`, checkpoint path and per-file sha256, and `upstream_record(run manifest)`.
- **`--check-loss` (the parity gate).** Requires CUDA. Loads the converted model in bf16 and computes the mean next-token cross-entropy on the **last** 64 complete `4097`-token chunks consumed in training (chunk indices `train_steps*128 - 64 … train_steps*128 - 1` of `tokens.ds`). It mirrors nanotron's document masking: each chunk is split into per-document segments exactly as the pinned nanotron data/attention code does (EOS placement, position IDs reset to 0 per document, no cross-document attention; verify against `nanosets`/collator and `_forward_packed` at the pin), each segment is run separately in HF with positions from 0, and the loss is averaged over the same target tokens nanotron counts. It compares that with the mean of the last 50 `lm_loss` values parsed from `train.log` (regex `lm_loss: ([0-9.]+)`; confirm it on the smoke run and adjust only the regex if the log format differs).
  - Exit 1 if `|hf - nanotron| > 0.05` nats; record both values in the manifest.
  - This checks nanotron-vs-Transformers semantics: RoPE convention, QK-norm placement and tying.
- `tests/test_convert_nanotron_model.py`, CPU:
  - build a random tiny `Qwen3ForCausalLM`;
  - write its weights in nanotron layout with an inverse mapping defined in the test (concatenate q, k, v and gate, up);
  - convert;
  - assert logits are equal (max abs diff < 1e-5) and that an extra unknown file raises.

#### A7. Eval provenance (E1) and `ro_bpb` (E2)
- E1 in `eval/run.py`:
  - `command()` always appends `--log_samples`;
  - `eval_manifest` records `model_revision`: for a local dir, `{path, files: files_record(config.json, *.safetensors)}`; for a Hub id, `HfApi().model_info(id).sha`, with null plus the error on failure, mirroring `rai.manifest.hub_dataset_revision`.
  - Update `tests/test_eval.py` for both.
  - Byte-normalised multiple-choice scoring is left to E4: no multiple-choice task is judged at 150M.
- Create `src/rai/bpb.py`:
  - `doc_bits(model, ids: list[int], window: int = 4096) -> float`: sequence `s = [EOS] + ids`; for `i` in `range(0, len(s)-1, window-1)`, feed `s[i:i+window]` and sum the cross-entropy (`reduction="sum"`, fp32 logits) of predicting `s[i+1:i+window]`. Returns the total in bits (`/ln 2`). Every document token is predicted exactly once, with one token of overlap between windows.
  - `score_domains(model, tok, domains: dict[str, list[tuple[id, text]]]) -> dict` returns, per domain, `docs: [{id, bits, bytes}]` (bytes = `len(text.encode())`) and `bpb = Σbits/Σbytes`.
  - `bpb_diff(a: list[(bits, bytes)], b: list[(bits, bytes)], resamples=1000, seed=0) -> {diff, lo, hi}`: the point estimate is `bpb(a) - bpb(b)`, with a 95% paired bootstrap over documents copied from `tokenizer_gate.reduction`. Raise `ValueError` on unequal or empty inputs or mismatched IDs.
- Create `eval/bpb.py`: `uv run --extra eval python eval/bpb.py --model artifacts/models/exp2/<run> --out outputs/eval/<run>/ro_bpb`.
  - Domains: `wiki`, `legal`, `books` from `eval/tokenizer/*.jsonl`; `web` and `en` from `artifacts/heldout/*.jsonl`. Each is required; exit 2 if one is missing.
  - Encodes with `encode_raw` on the model dir's `tokenizer.json`, runs bf16 on CUDA if available, else CPU.
  - Writes `scores.json` and `manifest.json` (`run_record`, `heldout_texts` record, model manifest upstream).
  - `--max-docs N` marks `for_report: false`.
- `eval/suites.yaml`: set `ro_bpb` to `status: ready, runner: rai_bpb`. In `eval/run.py`, a task with `runner: rai_bpb` runs `[sys.executable, "eval/bpb.py", "--model", model, "--out", str(out/<model>/"ro_bpb")]` instead of lm-eval.
- Create `eval/compare_bpb.py` (the experiment 2 decision; rule in step B4): `uv run python eval/compare_bpb.py --arm 64k=outputs/eval/bpe-64k-ro70-s0/ro_bpb ... --seed2 outputs/eval/<best>-s1/ro_bpb --out reports/exp2/bpb`. Writes `bpb.json` and `bpb.md`.
- `tests/test_bpb.py`:
  - property test: for a fake model returning fixed logits, `doc_bits` with `window=8` equals a direct full-sequence computation for any length 1–40, i.e. windowing neither drops nor double-counts tokens;
  - bits per byte is unchanged when two tokenizers split the same text differently but assign the same total bits;
  - `bpb_diff` of an arm with itself gives `diff == lo == hi == 0`;
  - mismatched document IDs raise;
  - `compare_bpb` decision cases: clear winner, within-noise smallest wins, split by domain.

#### A8. Freeze tool (T3, provisional)
- Create `tokenizer/freeze.py`: `uv run python tokenizer/freeze.py --candidate artifacts/tokenizers/<name> --status provisional --exp2 reports/exp2/bpb.json --gate reports/tokenizer/gate.json`.
  - Refuses unless `<name>` equals `bpb.json["choice"]["candidate"]` and the gate report lists the candidate as pass.
  - Copies `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` and `manifest.json` to `tokenizer/frozen/<name>/`.
  - Writes `FROZEN.json`: `name`, `status` (`provisional`|`final`), `tokenizer_json_sha256`, `vocab_size`, `special_tokens` (`{token: id}` for all 128), the sha256 of the gate and exp2 reports, `run_record()`.
  - If `tokenizer/frozen/` already holds a different name, refuse unless `--replace` is given; the 500M plan uses that.
  - Verifies, before writing, that every special token holds its ID 0–127, reusing the check from `tokenizer/train.py:check_special_ids` (import it via importlib, or move it into `rai.tokenization` and update the `train.py` import).
- `tests/test_frozen_tokenizer.py`: skipped with a reason while `tokenizer/frozen/` is empty. Once frozen, it asserts:
  - the `tokenizer.json` sha256 equals the literal `FROZEN_SHA256`, written into the test in step C1;
  - vocab size;
  - `token_to_id(t) == i` for `special_tokens()`;
  - `encode_raw(tok, "<think>")` does not contain 11.

#### A9. Card, publish tool and licence (R1 subset, R2, R3, R4; F2 licence only)
- Create `configs/release/hub.yaml`:
  - `org: null`, `tokenizer_repo: rai-tokenizer`;
  - a comment saying `org` is an ADR 0007 open item and the publish tool refuses uploads while it is null.
- Create `src/rai/cards.py`, with `tokenizer_card(frozen_dir: Path, gate: dict, exp2: dict) -> str`. It renders `README.md`:
  - YAML front matter: `license: apache-2.0`, `language: [ro, en]`, `library_name: transformers`, `tags: [tokenizer]`;
  - a status banner: provisional (the vocabulary may change after the 500M confirmation, experiment 5) or final;
  - design facts from ADR 0002 (normaliser, pre-tokeniser, the 128 special tokens table, the ChatML template);
  - the candidate's curated reduction against each baseline, plus web and en, from `gate.json`;
  - the experiment 2 bpb table and decision from `bpb.json`;
  - provenance: commit, `FROZEN.json` hashes, held-out manifest hash;
  - a loading snippet: `AutoTokenizer.from_pretrained("<org>/<repo>")`.
- Create `tools/publish.py`: `uv run python tools/publish.py tokenizer [--dry-run] [--public]`.
  - Stages the frozen files and `README.md` into `outputs/release/tokenizer/`.
  - Prints each file with its sha256.
  - Refusals, each `error:` with exit 1:
    - the tokenizer sha256 does not match `FROZEN.json`;
    - dirty tree;
    - `--public` while the status is not `final`;
    - not a dry run and `org` is null;
    - not a dry run and `HF_TOKEN` is unset.
  - Otherwise `HfApi().create_repo(f"{org}/{repo}", repo_type="model", private=not public, exist_ok=True)` and `upload_folder(...)` with commit message `tokenizer <status> <sha256[:12]>`.
  - Writes `outputs/release/tokenizer/manifest.json` with the Hub commit OID.
- Add `LICENSE`: the Apache 2.0 text from https://www.apache.org/licenses/LICENSE-2.0.txt.
- Add `NOTICE`, naming `eval/tokenizer/{wiki,legal,books}.jsonl` as Romanian Wikipedia and Wikisource text under the licences recorded in `eval/tokenizer/manifest.json`.
- In `pyproject.toml`, add `license = "Apache-2.0"` and `license-files = ["LICENSE", "NOTICE"]`.
- `tests/test_publish.py`: the dry run on a fixture frozen dir lists files; `--public` with `provisional` fails; a non-dry run with `org: null` fails before any network call (monkeypatch `HfApi` to raise if called).

### Phase B: experiment 2 on the GPU host

Prerequisites, supplied by the user:
- an SSH host with 8× H100 80GB, CUDA ≥ 12.6 driver, 200 GB of free disk and ≥ 64 CPU cores;
- `WANDB_API_KEY` set on the host.

On the host:
1. Clone the repo at the commit with Phase A.
2. `uv sync --extra eval` and `bash train/setup_gpu.sh`.
3. Copy the gitignored inputs from the Mac with `rsync -a`: `outputs/full/capped/`, `corpora/other_150m/`, `artifacts/tokenizers/bpe-{64,96,128}k-ro70/` and `artifacts/heldout/`.

#### B1. Stream and shards
- `uv run python data/build_stream.py configs/mix/exp2.yaml --out outputs/streams/exp2`.
  - On `StreamError`, follow the first contingency under Assumptions.
- For each of the three candidates: `uv run python train/tokenize.py --stream outputs/streams/exp2 --tokenizer artifacts/tokenizers/<c> --out outputs/shards/exp2/<c>`. The three can run in parallel.
- **Done when:** the three shard manifests carry the same `stream.sha256`, and the 64k shard holds about 3.0e9 tokens (within 1%).

#### B2. Smoke run (gates B3)
- Build a tiny shard: `train/tokenize.py --stream outputs/streams/exp2 --tokenizer artifacts/tokenizers/bpe-128k-ro70 --out outputs/shards/smoke --max-docs 20000`. Add this `--max-docs` flag in A4 (the first N rows only); the shard manifest records it.
- `train/launch.py --shape tiny --shards outputs/shards/smoke --seed 0 --gpus 8 --max-steps 200 --allow-dirty`.
- Convert the final checkpoint with `--check-loss`.
- `eval/bpb.py --max-docs 50`.
- **Done when:**
  - training finishes;
  - the log shows `qk_norm` parameters in the model summary;
  - the converter's loss check passes;
  - `scores.json` has five domains.
- Using the 128k uint32 path here also exercises 4-byte tokens.

#### B3. Three arms, seed 0
- For `c` in 64k, 96k, 128k: `train/launch.py --shape 150m --shards outputs/shards/exp2/bpe-<c>-ro70 --seed 0 --gpus 8`. Each is about 1–1.5 h wall time.
- Then convert with `--check-loss`, then `eval/bpb.py` (full, no `--max-docs`).
- **Divergence rule:** a NaN loss, or a loss more than 1.5× its running minimum after warmup, means rerunning **all three** arms at `--lr 6e-4` (one learning rate for every arm), with the change recorded in the spec.

#### B4. Second seed and decision
- **Best arm:** the one with the lowest bits per byte on the most of the three decision domains (`web`, `wiki`, `legal`; ADR 0003). Ties go to the lowest bits per byte pooled over the three, byte-weighted.
- Train the best arm again with `--seed 1`, then convert and score.
- `eval/compare_bpb.py` decision rule, fixed before the runs:
  - For each decision domain `d`, with `best_d` the arm lowest on `d` (seed 0), arm `a` is **within noise on d** if any of these holds:
    - `a == best_d`;
    - the `bpb_diff(a, best_d)` 95% interval includes 0;
    - `|bpb_a - bpb_best_d| < spread_d`, where `spread_d = |bpb(best arm, seed 0) - bpb(best arm, seed 1)|` on `d`.
  - **Choice:** the smallest vocabulary within noise on all of web, wiki and legal.
  - If no arm qualifies on all three (domains split; ADR 0002 "Reopen if"): the smallest vocabulary within noise on `wiki` and `legal`; if none, the arm with the lowest pooled wiki+legal bits per byte. Set `split: true` and `needs_team_ratification: true`.
  - `books` and `en` are reported, not used.
- Commit `reports/exp2/bpb.{json,md}`. `bpb.md` holds:
  - the per-domain table with the seed-0 values for every arm and the seed-1 value for the best arm;
  - the pairwise intervals against the best;
  - the spreads;
  - the choice and the rule branch taken.

### Phase C: provisional freeze and release

#### C1. Freeze
- `uv run python tokenizer/freeze.py --candidate artifacts/tokenizers/<choice> --status provisional --exp2 reports/exp2/bpb.json --gate reports/tokenizer/gate.json`.
- Write the printed sha256 into `FROZEN_SHA256` in `tests/test_frozen_tokenizer.py`.
- Commit `tokenizer/frozen/<choice>/`. It is 4.7–9.5 MB and needs no LFS.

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
  - nanotron pinned at `a1d47c7` with `train/nanotron-qk-norm.patch`, in its own env because of numpy<2;
  - WSD emulated with `lr_decay_starting_step`.
- ADR 0005 open item: shapes live in `src/rai/model_shapes.py`.
- ADR 0002: the provisional choice and a link to `reports/exp2/bpb.md`.
- A decision-log row for each of these.

## Critical files and anchors

- `src/rai/tokenization.py` (`encode_raw`, `EOS`, `special_tokens`): the raw-encoding semantics every shard and score must share.
- `src/rai/tokenizer_sample.py:382-429` (`HeldoutExcluder`, `heldout_texts`): held-out exclusion reused by the stream builder.
- `src/rai/tokenizer_gate.py:74-87` (`reduction`): the bootstrap to copy for `bpb_diff`.
- nanotron `src/nanotron/models/qwen.py`, `Qwen2Attention.__init__` and `_forward_packed` (around lines 150–330 at the pin): where the QK-norm patch goes.
- `eval/run.py` (`command`, `eval_manifest`, the main loop): E1 changes and the `rai_bpb` runner dispatch.

## Verification

- After Phase A, on the Mac: `uv run ruff check` and `uv run pytest`. All new tests pass, including these consumer-visible cases:
  - `tests/test_shards.py`: a `<think>` literal stays text and EOS separates docs; uint16 vs uint32.
  - `tests/test_stream.py`: held-out docs never appear; shares within 1%; deterministic rebuild; `StreamError` names the short source.
  - `tests/test_bpb.py`: windowing equals the full-sequence total; `compare_bpb` picks the smallest within-noise arm and handles the split.
  - `tests/test_convert_nanotron_model.py`: round-trip logits equal; unknown keys raise.
  - `tests/test_publish.py`: `--public` with a provisional status is refused; a null org is refused before any network call.
- CPU end-to-end dry run:
  - `uv run python data/build_stream.py` on a fixture config (`tests/fixtures/` paths, `total_reference_tokens: 2e4`);
  - then `train/tokenize.py`;
  - then `train/launch.py --shape tiny --gpus 1 --dry-run`;
  - expect `config.yaml` with `token_size_in_bytes: 2`, `train_steps` equal to `tokens // 524416`, and manifests chained through `upstream` sha256s.
- On the GPU host, B2 is the gate before any 150M run: the converter's `--check-loss` passes (|Δ| ≤ 0.05 nats), and `scores.json` has all five domains.
- After B4, `reports/exp2/bpb.json` contains `choice.candidate`, `rule_branch` and every pairwise interval. `tokenizer/freeze.py` accepts that candidate and refuses any other name; check by running it once with a wrong `--candidate` and expecting exit 1.
- After C1: `uv run pytest tests/test_frozen_tokenizer.py` passes, not skipped.
- After C2: `tools/publish.py tokenizer --dry-run` lists `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `manifest.json`, `FROZEN.json` and `README.md`. If uploaded, the Hub repo shows `private: true`.

## Assumptions and contingencies

- **A source runs short at 4 passes** (`StreamError` in B1): lower `total_reference_tokens` in `configs/mix/exp2.yaml` to the largest value every source can fill at ≤ 4 passes, rounded down to 0.1e9, keep the shares, rebuild, and record the change in the spec.
- **No GPU host is available** when Phase A is done: stop after Phase A verification and report that B and C wait for an 8× H100 SSH host and `WANDB_API_KEY`. Do not rent compute without the user.
- **The flash-attn 2.8.3 wheel does not install** for torch 2.7.1/cu126: build it from source with `MAX_JOBS=16 uv pip install --no-build-isolation flash-attn==2.8.3`. If the build fails, use `torch==2.6.0` with `flash-attn==2.7.4.post1`.
- **The patch does not apply** at the pin, or nanotron fails at import with `--no-deps`: fix the patch or the requirement list against the pinned source. The pin itself stays.
- **The converter's loss check fails** on the smoke run: do not start B3. Check `rope_interleaved` (false at the pin) and the q/k-norm placement (before RoPE in both nanotron and Qwen3). The check must pass before any 150M run.
- **No GPU count other than 8 divides the global batch cleanly** except 1, 2, 4 and 16: with a different node size, the global batch stays 128 sequences and the GPU count must be one of those.
- **The Hub organisation is unset** (`org: null`, as now): C2 stops at the dry run. The private upload runs once the user fills `org` in `configs/release/hub.yaml`.
- **The decision is provisional by design.** The 500M confirmation (experiment 5, with S4, D5 and experiments 3 and 4) is a separate plan. If 500M disagrees, `tokenizer/freeze.py --replace` re-freezes, and the public release waits for `status: final`.
- **The grammar probe (`ro_grammar_pairs`, roadmap E3) does not exist.** Experiment 2 decides on bits per byte alone, which ADR 0002 allows. ADR 0003's mention of the probe for 150M decisions is not applied here.
