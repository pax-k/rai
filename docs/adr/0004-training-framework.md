# ADR 0004: Training framework and recipe

Status: proposed (for 20 January 2027)

## Decision
A small, readable framework for the prototype; the full-scale framework chosen by the machine we are awarded.

- **Prototype, up to 1B: nanotron** (`train/`). It reads datatrove's tokenized output directly and
  runs on a few GPUs. nanochat was the alternative considered.
- **At scale (3B and about 8B): Megatron Core on NVIDIA, TorchTitan on AMD.** The EuroHPC allocation
  decides which; we do not port twice. Beyond 3B the model is split across GPUs (tensor and pipeline
  parallelism); up to 3B, FSDP2 or a distributed optimizer is enough.
- **Optimizer: AdamW** as the baseline. **Muon** is an optional test on NVIDIA only (150M–500M), adopted
  only if it reaches equal loss with **at least 5% fewer tokens at 1B**.
- **Schedule: warmup-stable-decay (WSD)**, so runs can branch from checkpoints and finish on the
  cleanest data (the annealing stage in ADR 0006).
- **Scaling curve from cooldown branches.** At several compute budgets per size, branch a short decay
  (about 10–20% of the steps so far) from a stable-phase checkpoint and measure the decayed model, not
  the plateau checkpoint. The branches fit inside the existing 20–50% margin for restarts and evaluation.
- **Utilisation assumed in cost estimates:** about 12% MFU at 150M, which is overhead-bound, so a 150M
  run costs about 6 H100-hours; 40% from 500M up ([cost-estimates.csv](../inventory/cost-estimates.csv)).
- **Hyperparameters: µP** plus small sweeps at proxy scale, so 3B and 8B are not re-tuned. At scale this
  needs **Megatron Core 0.17.0 or later**.
- **Precision: bf16**; FP8 only once runs are stable.
- **Operations:** Slurm; experiment tracking in Weights & Biases or a self-hosted MLflow. **Every run's
  config, seed, data version and commit live in this repository.**

## Why
- nanotron is small and readable, which suits a volunteer team learning pretraining. nanochat is also
  good for small models (Neurograf trained up to 6B with a modified version) but is not built for
  large runs; neither framework has the large-scale features we need later.
- Megatron Core is the most proven at scale (FP8, MoE, every kind of parallelism, µP since 0.17.0) but
  is heavy and NVIDIA-centric. TorchTitan is PyTorch-native, uses FSDP2 and runs on AMD, where FP8
  training is now upstream for MI300-class GPUs. MaxText needs TPUs; DeepSpeed is losing momentum.
- Muon has been shown on AMD MI300X only with custom kernels and is not built into TorchTitan, so it
  stays NVIDIA-only. A small, measured gain is not worth a framework fork.
- WSD and µP make each size reusable: the ladder (ADR 0005) tunes once and carries settings upwards.
- Neurograf confirms WSD at our scales: about one million logged steps across five models (160M–6B)
  with no divergence, and a final learning-rate multiplier of 0.05
  ([Neurograf, Sections 4.2 and 4.4](https://arxiv.org/abs/2610.13134)).
- Its iso-FLOP analysis used undecayed plateau checkpoints, and the authors say the resulting bias
  is unquantified ([Neurograf, Section 4.6](https://arxiv.org/abs/2610.13134)). Cooldown branches
  avoid that bias.
- On four H100s Neurograf measured 12.38% MFU at 160M, against 48.13%, 50.96%, 51.92% and 41.77% from
  560M to 6B ([Neurograf, Table 10](https://arxiv.org/abs/2610.13134)). Small models are
  overhead-bound, so 40% is kept only from 500M up.
- The full comparison and sources are in the [decision log](../decisions/log.md).

## Reopen if
- The awarded machine is neither a standard NVIDIA nor an AMD MI300-class system.
- Muon reaches equal loss with at least 5% fewer tokens at 1B.

## Open items
- Which machine the EuroHPC award lands on; it fixes the scale-up framework.
- Unverified: whether Megatron Core 0.16 added layer-wise distributed Muon.
- Done (30 December 2026, Spec 003 / Exp 2): **W&B** chosen for experiment tracking (online when `WANDB_API_KEY` is set, offline otherwise); **nanotron** pinned at commit `a1d47c7` with `train/nanotron-qk-norm.patch` in `train/.venv`; **WSD** emulated via `lr_decay_starting_step` (80% stable / 20% linear decay); Exp 2 used Standard Parameterization (SP), with µP applying from 500M onward; launch script and run manifest implemented in `train/launch.py` and `train/run_exp2_arm.sh`.
- Done (31 December 2026, Exp 9): screened `1-sqrt` decay to `0.0` + `--exclude-embed-wd` (`combined`) against the baseline (`linear` decay to `0.05×` + standard embed weight decay) at 150M / 3B tokens ([reports/exp9/bpb.md](../../reports/exp9/bpb.md)); baseline won on all 8 domains (`+0.0005` to `+0.0035` BPB) with tighter logit norms, so we keep the baseline recipe for 500M and 1B.
- **Recipe ablations before 500M confirmation (`X9`, [architecture-benchmark.md](../architecture-benchmark.md)):** keep Exp 2/3/4 defaults unchanged for comparability, then test at 150M (knobs wired in `src/rai/train_config.py` and `train/launch.py`):
  - WSD decay floor (`min_decay_lr_ratio=0.0` vs `0.05`) and decay shape (`1-sqrt` / `cosine` vs `linear`, Hägele et al. 2024);
  - Excluding token embeddings from weight decay (`[".*norm.*", ".*token_embedding.*"]`, OLMo 2 / SmolLM3);
  - Enabling `z_loss` (`1e-4`) as standard insurance at 3B/8B and FP8 (`U2`).
