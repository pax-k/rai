# Feature Specification: Vocabulary choice (experiment 2) and provisional tokenizer release

**Feature Branch**: `main` (no git extension; the spec directory is the record)

**Created**: 2026-12-28

**Status**: Draft

**Input**: Approved plan "Vocabulary choice (experiment 2) and provisional tokenizer release"
(`docs/plan/VOCABULARY_CHOICE_AND_TOKENIZER_PLAN.md`). It merges roadmap items M1, M2, M3, M4, E1, E2,
S7 (provisional), X2, T3 (provisional) and R2–R4 (tokenizer only) into one spec, because experiment 2
needs all of them and none is useful alone.

## Context *(mandatory)*

- **Workstream**: Training, Evaluation, Tokenizer
- **Plan reference**: experiment 2 in [docs/plan/prototype-2027.md](../../docs/plan/prototype-2027.md);
  milestone A in [docs/roadmap.md](../../docs/roadmap.md)
- **Decisions it depends on**: ADR 0002 (tokenizer; vocabulary by training, tie-break "smallest
  vocabulary within noise of the best"), ADR 0003 (decision domains web, Wikipedia, legal; books
  reported only), ADR 0004 (nanotron), ADR 0005 (GQA, SwiGLU, QK-norm, tied embeddings, 4k context,
  size ladder), ADR 0007 (Hub; organisation still open; public release requires verified licences),
  spec 002 (run provenance)
- **Supersedes**: none
- **Deviations recorded here**:
  - *nanotron environment*: roadmap M1 asks for nanotron as a `train` extra in `uv.lock`. nanotron at
    the pin declares `numpy<2` while this repo locks `numpy==2.5.5` (`datatrove==0.11.0`), and `uv.lock`
    locks Linux `torch==2.16.0` on CUDA 13 (`cu13`). nanotron therefore lives in its own Python 3.11
    environment, `train/.venv`, built by `train/setup_gpu.sh` from exact-pinned `train/requirements.txt`;
    on CUDA 12.6–12.9 hosts, GPU conversion, parity and `eval/bpb.py` also run inside `train/.venv`.
  - *Standard Parameterization (SP)*: ADR 0004/0005 specify µP for width transfer across 150M→8B. Exp 2
    trains at a single fixed width (`150m`) using SP (`init_method: {std: 0.02, scaling_method: NUM_LAYERS}`);
    µP transfer is deferred to the 500M–8B scaling plan.
  - *Cost table drift*: `docs/inventory/cost-estimates.csv` still carries the body-only 6 H100-h/run figure
    (roadmap M6 deferred); this spec tracks the full 4–5 run budget including the tied output layer.

## Experiment *(include if this work runs an experiment or a training run)*

- **Experiment**: 2: vocabulary at 150M (iso-data, iso-body screening test)
- **Question / hypothesis**: whether a larger vocabulary than 64k buys bits per byte on Romanian at
  equal non-embedding body; ADR 0002 expects diminishing returns. Because 141.6M / 3B starves rare 128k
  tokens (`N_emb = 48.1%` of total params, `-5.5%` steps, higher total FLOPs), **experiment 5 at 500M
  commits to testing at least the top-2 vocabularies**, not just the single 150M winner.
- **Decision it informs**: the provisional vocabulary for 500M–8B (finalised after experiment 5)
- **Arms**: `bpe-64k-ro70`, `bpe-96k-ro70`, `bpe-128k-ro70`; shape `150m` (141.6M non-embedding
  parameters: depth 12, width 1024, 8 heads, 4 KV heads, `head_dim` 128, intermediate 2816,
  `rope_theta` 500,000); every arm tokenizes the same document stream (S7, `configs/mix/exp2.yaml`, 3.0e9
  reference tokens counted with `bpe-64k-ro70`) so arms share the **exact same document set** (at
  `a1d47c7`, `run_train.py` uses `TokenizedBytes` with sequential `MegatronPretrainingSampler`, while
  `Nanoset` is commented out; chunk boundaries and step counts still differ across vocabs, and if
  `Nanoset` is ever re-enabled its global shuffling gives distinct chunk orders and cooldown prefixes);
  one learning rate (`1e-3`, or `6e-4` for all arms after a divergence), WSD schedule
  (warmup, stable, linear decay over the last 20%), `micro_batch_size: 4`, `zero_stage: 1`. All three
  arms run seed 0; **`bpe-64k-ro70` AND the seed-0 winner (if different) also run seed 1** (4 runs if
  `64k` wins seed 0, 5 runs otherwise).
- **Metric**: bits per byte per domain (`ro_bpb`: `web`, `wiki`, `legal_ws_collapsed` decide; raw
  `legal`, `books`, `en`, `code`, `maths` reported as diagnostic and non-regression guardrails —
  `legal_ws_collapsed` decides because raw `legal.jsonl` has 14% Wikisource layout-space padding that
  inflates `neurograf-560m` BPB 4.6× from `0.5606` to `2.5938`) on the held-out sets, scored with no
  `[EOS]` prefix and strided sliding window (`window=4096, stride=2048`, scoring the second half on
  windows `>= 1`); 95% paired bootstrap over documents (`10,000` resamples, decoupled per-domain/pair
  RNG seeds) with Holm step-down correction across the 3 decision domains.
- **Pass / fail rule** (fixed before the runs):
  - Identify `best_s0`: the arm with lowest seed-0 BPB on most of `{web, wiki, legal_ws_collapsed}`
    (ties: lowest byte-weighted pooled BPB over those three). Run seed 1 on `bpe-64k-ro70` and on
    `best_s0` if `best_s0 != bpe-64k-ro70`.
  - Compute seed-averaged BPB per arm (`mean(s0, s1)` for 2-seed arms; `s0` for the single-seed arm)
    and average per-document bits across seeds before paired bootstrap.
  - Per decision domain `d ∈ {web, wiki, legal}`, let `best_d` be the arm with lowest seed-averaged
    `bpb(d)`. Arm `a` is **within noise / practically equivalent on `d`** if `a == best_d`, OR
    `bpb_a(d) - bpb_best_d(d) < max(0.005, 0.005 * bpb_best_d(d))` (pre-registered practical margin:
    `0.005` bpb or `0.5%` relative), OR the Holm-corrected (across 3 domains, α = 0.05) 95% paired-doc
    bootstrap CI for `bpb_diff(a, best_d)` includes 0.
  - **Choice**: the smallest vocabulary within noise / equivalence on `web`, `wiki` and `legal`.
  - **Split branch**: if none qualifies on all three, pick the smallest within noise / equivalence on
    `wiki` and `legal` (else lowest seed-averaged pooled `wiki + legal` BPB), set `split: true` and
    `needs_team_ratification: true`. `tokenizer/freeze.py` refuses to freeze until explicitly overridden.
- **Budget**: ~40–50 H100-hours at ADR 0004's conservative 12% MFU (4–5 runs at ~10 each, output layer
  included; ~20–30 H100-hours at 20–30% MFU), plus one rerun of all three arms if any diverges. Building
  the stream and shards (B1) off-GPU on CPU avoids 6–10 wasted H100-hours.
- **Run manifest**: `outputs/runs/exp2/<shape>-<tokenizer>-s<seed>[-lr<lr>]/manifest.json` (F1 record,
  shape, shard manifest upstream, tokenizer sha256, config, hardware, tracker, `nanotron_commit`,
  `nanotron-qk-norm.patch` sha256, `train/requirements.txt` sha256, `train/.venv` freeze); shard and
  stream manifests chained by `upstream`.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - One stream, three tokenizations (Priority: P1)

A contributor runs `data/build_stream.py configs/mix/exp2.yaml` once on CPU off-GPU, then
`train/tokenize.py` per candidate. Every arm gets the exact same document set without tokenizer
held-out documents.

**Independent Test**: `tests/test_stream.py` and `tests/test_shards.py` on fixtures.

**Acceptance Scenarios**:

1. **Given** the fixture config, **When** the stream is built twice, **Then** the parquet files are
   byte-identical and realised shares are within 1% of the config.
2. **Given** a document equal to a held-out text, **When** the stream is built, **Then** it never appears.
3. **Given** a source too small for `max_passes`, **When** the stream is built, **Then** `StreamError`
   names the source and removes `out.tmp/`.
4. **Given** a stream, **When** shards are written, **Then** splitting `tokens.ds` on EOS gives exactly
   `encode_raw` of each text, in uint16 for vocabularies ≤ 65536 and uint32 above, with no
   `tokens.ds.index` file written.

### User Story 2 - Train, convert and score a 150M arm (Priority: P1)

`train/launch.py` writes a nanotron config and manifest and runs `torchrun`;
`tools/convert_nanotron_model.py` turns the checkpoint into a `bfloat16` `Qwen3ForCausalLM` directory
and checks direct forward-pass logit parity; `eval/bpb.py` scores it per domain.

**Independent Test**: `tests/test_train_config.py`, `tests/test_convert_nanotron_model.py`,
`tests/test_bpb.py` offline; the B2 smoke run on the GPU host.

**Acceptance Scenarios**:

1. **Given** a shard manifest, **When** `launch.py --dry-run` runs, **Then** `config.yaml` has the
   manifest's token size, `micro_batch_size: 4`, `zero_stage: 1`, `rope_interleaved: false`,
   `log_attn_probs: false`, `weight_decay_exclude_named_params: [".*norm.*"]` and
   `train_steps = tokens // 524416` (or raises `ValueError` if `< 1`), and the run manifest names the
   shard manifest sha256 plus `nanotron` patch/requirements hashes.
2. **Given** a random tiny Qwen3 model written in nanotron layout (sharded `model_weight_pp-rank-...`
   and unsharded `model_weight.safetensors`, with or without tied `lm_head`),
   **When** converted, **Then** saved safetensors are `bfloat16`, logits match within 1e-5 (fp32) /
   1e-2 (bf16), and an unknown parameter file raises.
3. **Given** a converted smoke checkpoint, **When** `--check-parity` runs against nanotron on a fixed
   probe batch, **Then** `max abs diff < 1e-2` in `bfloat16` (`< 1e-3` in `float32`).

### User Story 3 - Decide, freeze and release privately (Priority: P2)

`eval/compare_bpb.py` applies the seed-averaged rule with practical margin and Holm correction;
`tokenizer/freeze.py` freezes the chosen candidate as provisional (refusing unratified splits);
`tools/publish.py tokenizer` stages it with a card and uploads it privately.

**Independent Test**: `tests/test_bpb.py` (decision cases), `tests/test_publish.py`,
`tests/test_frozen_tokenizer.py`.

**Acceptance Scenarios**:

1. **Given** `bpb.json`, **When** `freeze.py` gets a candidate other than the choice or sees
   `needs_team_ratification: true` without `--allow-split`, **Then** it exits 1.
2. **Given** a provisional freeze, or a final freeze with any unverified source (`verified: false`),
   **When** `publish.py tokenizer --public` runs, **Then** it refuses.
3. **Given** `org: null`, **When** a non-dry publish runs, **Then** it refuses before any network call.

### Edge Cases

- A literal `<think>` in training or held-out text stays text (no special ID except the trailing EOS).
- A document longer than the 4096 window is scored with strided sliding windows (`stride = 2048`),
  predicting each token in `ids[1:]` once with ≥ 2048 tokens of left context on windows `>= 1`.
- A source runs out before its share at 4 passes: the build fails and cleans `out.tmp/`; it never
  silently reweights.
- GPU counts where `n_gpus * 4` does not divide the 128-sequence global batch are refused.
- Non-empty `run_dir` is refused by `train/launch.py` unless `--overwrite` is passed.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: `rai.tokenization.encode_raw_batch` MUST equal `encode_raw` per text;
  `rai.tokenization.check_special_ids` MUST raise `ValueError` on special-ID mismatch.
- **FR-002**: `rai.model_shapes` MUST define `tiny` (1.6M), `150m` (141.6M), `500m` (503.4M), `1b`
  (1003.6M) with fixed `head_dim=128`, power-of-2 KV heads (`4, 4, 8`), `rope_theta=500_000.0` on the
  non-tiny ladder, and count non-embedding parameters including QK-norm.
- **FR-003**: `data/build_stream.py` MUST build a deterministic, held-out-free, share-exact stream using
  `expand_each`, clean `out.tmp/` on error, and record per-source docs, characters, reference tokens,
  passes, held-out drops and sibling manifest provenance.
- **FR-004**: `train/tokenize.py` MUST write `tokens.ds` (never `tokens.ds.index`) with `encode_raw`
  semantics and EOS after each document, support `--max-docs`, and write a manifest naming the tokenizer
  hash and stream manifest.
- **FR-005**: `train/launch.py` MUST refuse a dirty tree unless `--allow-dirty` (recorded), refuse a
  non-empty `run_dir` unless `--overwrite`, set `WANDB_DIR=<run_dir>`, propagate `torchrun`'s exit code,
  and record hardware, tracker mode, `nanotron_commit`, patch/requirements hashes and `train/.venv`
  freeze in `manifest.json`.
- **FR-006**: `tools/convert_nanotron_model.py` MUST parse both sharded
  (`model_<leaf>_pp-rank-0-of-1_tp-rank-0-of-1.safetensors`) and unsharded (`model_<leaf>.safetensors`)
  checkpoint files, map every nanotron parameter or raise, handle tied `lm_head`, save `bfloat16`
  safetensors with non-deprecated `Qwen3Config` fields (`dtype`, `rope_parameters`), and verify direct
  forward-pass logit parity (`--check-parity`) against nanotron.
- **FR-007**: `eval/run.py` MUST always log samples, record the model revision, forward `--limit` to
  `rai_bpb` tasks, and use consistent output paths.
- **FR-008**: `eval/bpb.py` MUST score `web`, `wiki`, `legal`, `books`, `en`, `code`, `maths` and
  `legal_ws_collapsed` (exiting 2 on missing required domain), support both local dirs and Hub IDs, and
  use strided sliding-window scoring with no `[EOS]` prefix.
- **FR-009**: `tokenizer/freeze.py` MUST match canonical candidate IDs, only freeze the experiment's
  choice if it passed the gate, refuse `needs_team_ratification: true` unless `--allow-split`, verify
  special IDs and `AutoTokenizer` parity, and ensure `tokenizer_config.json` is Transformers 4.x
  compatible (no `TokenizersBackend` lock-in).
- **FR-010**: `tools/publish.py` MUST refuse public uploads of a provisional freeze, any source with
  `verified: false`, a null org, a missing `HF_TOKEN`, a dirty tree and a hash mismatch. `LICENSE` and
  `NOTICE` MUST explicitly carve out CC BY-SA 4.0 `eval/tokenizer/*.jsonl` with attribution, URI and
  modification notice.

### Invariants *(include if a rule must hold for every input)*

- **INV-001**: For every list of texts, `encode_raw_batch(tok, texts) == [encode_raw(tok, t) for t in texts]`.
- **INV-002**: For every document length `>= 2`, strided `doc_bits` with fixed logits equals the
  full-sequence total (no `[EOS]` prefix, every token in `ids[1:]` scored once).
- **INV-003**: Bits per byte depends only on total bits and UTF-8 bytes, not on the tokenization.

### Data and licences

- **Romanian web**: `outputs/full/capped/*.parquet` (pipeline output; currently lacks spec 002
  manifests on disk and has unverified HPLT 2.0 licence — acceptable for private provisional C2, must
  be verified before public release).
- **English, code, maths**: `corpora/other_150m/*/train.parquet` and `heldout.jsonl`, licences and
  revisions in sibling `manifest.json`.
- **Held-out**: `eval/tokenizer/{wiki,legal,books}.jsonl` (public, CC BY-SA 4.0 Wikipedia and
  Wikisource, excluded from Apache 2.0 in `LICENSE` with full attribution in `NOTICE`),
  `artifacts/heldout/{web,en}.jsonl` (private).

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: `uv run pytest` and `uv run ruff check` pass offline on the Mac after Phase A.
- **SC-002**: `reports/exp2/bpb.json` names `choice.candidate` (canonical ID), `rule_branch`,
  `needs_team_ratification` and every pairwise Holm-corrected interval across seed-averaged arms.
- **SC-003**: `tokenizer/frozen/<choice>/` is committed with `tests/test_frozen_tokenizer.py` passing
  and clean `git status` before C2.

## Assumptions

- An 8× H100 SSH host (CUDA ≥ 12.6 for `train/.venv`; CUDA 13+ if using repo `.venv` on GPU) with
  `WANDB_API_KEY` is supplied by the user; without it, work stops after Phase A + off-GPU B1.
- The decision is provisional until the 500M confirmation (experiment 5, separate plan), which commits
  to testing at least the top-2 vocabularies.
- The grammar probe (E3) does not exist; experiment 2 decides on bits per byte alone, which ADR 0002
  allows.

## Constitution notes

- nanotron outside `uv.lock` (see Context): reproducibility is kept by pinning the commit (`a1d47c7`),
  the patch (`train/nanotron-qk-norm.patch`), and exact versions in `train/requirements.txt`, and
  `train/launch.py` records all three hashes plus the `train/.venv` freeze in every run `manifest.json`.
