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
- The full comparison and sources are in the [decision log](../decisions/log.md).

## Reopen if
- The awarded machine is neither a standard NVIDIA nor an AMD MI300-class system.
- Muon reaches equal loss with at least 5% fewer tokens at 1B.

## Open items
- Which machine the EuroHPC award lands on; it fixes the scale-up framework.
- Unverified: whether Megatron Core 0.16 added layer-wise distributed Muon.
- W&B or self-hosted MLflow: pick one before the first 150M run.
- Launch scripts and a run-manifest format (config, seed, data version, commit) under `train/`.
