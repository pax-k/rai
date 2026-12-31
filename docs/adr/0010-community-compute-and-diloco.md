# ADR 0010: Community compute network and DiLoCo training (`torchft` + `torchtitan`)

Status: proposed (31 December 2026)

## Context

Rai's prototype phase runs 150M, 500M and 1B models plus evaluations and synthetic post-training data
generation (~360–1,000 H100-hours total, [cost-estimates.csv](../inventory/cost-estimates.csv)).
Scaling to 3B and 8B requires 800–35,400 H100-hours. Alongside EuroHPC allocations
([ADR 0004](0004-training-framework.md)), Romanian community contributors, partner labs, and
universities can donate idle consumer and workstation GPUs (12–80 GB VRAM) if onboarding takes
minutes, requires no SSH access to volunteer machines, and exposes no project write credentials.

A single operator needs full control to queue workloads, monitor available GPUs, ingest outputs into
Rai's Hugging Face organisation (`rai-llm`, [ADR 0007](0007-hugging-face-hub.md)), and seamlessly
transition from independent single-GPU jobs today to pooled multi-volunteer pretraining at 1B–8B.

## Decision

1. **Dual-mode community compute architecture:**
   - **Standalone job dispatch (prototype & post-training):** Independent `eval/run.py`,
     `posttrain/generate.py`, `posttrain/judge.py`, and single-node `train/launch.py` (nanotron or
     TorchTitan) jobs run at 100% scaling efficiency on individual volunteer GPUs with zero
     inter-node communication.
   - **Pooled semi-synchronous pretraining (1B–8B):** **`meta-pytorch/torchft` +
     `pytorch/torchtitan`** using **DiLoCo** (`semi_sync_method = "diloco"`,
     `process_group = "gloo"`, `data_parallel_replicate_degree = 1`). This directly reuses the
     TorchTitan scale-up path chosen in [ADR 0004](0004-training-framework.md) and Rai's
     `Qwen3ForCausalLM` isomorphism ([ADR 0005](0005-architecture-and-size-ladder.md)).
2. **Sole-operator CPU VPS control plane (`compute/`, `src/rai/compute/`, `deploy/compute/`):**
   - Hosted on a single low-cost Ubuntu 24.04 LTS CPU VPS behind **Caddy** automatic TLS.
   - Runs a lightweight **FastAPI + SQLite (WAL)** coordinator managing volunteer tokens, live GPU
     inventory, VRAM-aware job scheduling, DiLoCo `replica_id` slot leasing/reclamation, and an
     authenticated artifact upload proxy.
   - Supervises per-swarm **`torchft` Lighthouse** processes (`python -m torchft.lighthouse`) bound
     exclusively to the private Tailscale interface (`:29510–29599`).
   - Exposes Prometheus `/metrics` only internally (blocked with `403` on public Caddy, matching
     [ADR 0009](0009-inference-infrastructure.md)).
3. **Private mesh networking via Tailscale (`deploy/compute/tailscale-acl.json`):**
   - Handles residential NAT, CGNAT, and dynamic IPs without port forwarding.
   - Least-privilege ACLs separate `tag:rai-operator`, `tag:rai-coord`, and `tag:rai-worker`.
     Community workers can only reach Coordinator HTTPS (`:443`), Lighthouse (`:29510–29599`), and
     peer `torchft` Gloo ports (`:29500–29600`)—never SSH (`:22`) or operator personal devices.
4. **Vetted onboarding & zero write-secret exposure:**
   - Because `torchft` DiLoCo does not provide Byzantine gradient verification, onboarding is
     **vetted**: the operator issues revocable per-volunteer `RAI_WORKER_TOKEN`s (stored as SHA-256
     hashes in SQLite) and tagged Tailscale auth keys.
   - Volunteers run a single sandboxed Docker container (`ghcr.io/rai-llm/rai-worker:latest`) mounting
     only the GPU and a persistent `/cache` volume.
   - **Workers never receive `HF_WRITE_TOKEN` or `WANDB_API_KEY`.**
     - Data shards and frozen tokenizers are pulled from `hf://buckets/rai-llm/rai-runs` using a
       read-only token strictly validated against [configs/release/hub.yaml](../../configs/release/hub.yaml)'s
       `private_path_patterns` (never `eval_fresh`, `heldout`, `team`, or `removed`).
     - Standalone results upload to the Coordinator VPS (checked for SHA-256, size bounds, path
       traversal, and privacy patterns); only the VPS syncs them to Hugging Face.
     - In DiLoCo swarms, **Replica 0** is pinned to a trusted operator **anchor node** that holds
       checkpointing responsibility (`[checkpoint] enable = true`) and uploads milestones to
       `hf://buckets/rai-llm/rai-runs/checkpoints/`. Community replicas disable local checkpoint
       writes to avoid redundant disk I/O and upload bandwidth.
5. **Reproducibility:**
   - Every standalone job and DiLoCo swarm records `git_commit`, `seed`, `shape`,
     `hf_stream_prefix`, generated TOML SHA-256, and GPU hardware inventory in SQLite and in
     `manifest.json` (`src/rai/manifest.py`).

## Why

- **`torchft` + `torchtitan` over `hivemind` / `Psyche` / `Petals`:**
  - `torchtitan` is already ADR 0004's PyTorch-native scale-up path and natively implements `qwen3`
    (matching Rai's exact GQA + RoPE + Pre-RMSNorm + QK-norm + SwiGLU shape).
  - `torchft` provides active, first-party PyTorch fault tolerance and DiLoCo without blockchain
    coordination overhead (`Psyche`/`nousnet`, `templar`) or `hivemind`'s heavier FSDP2/WSD
    integration glue.
  - `Petals` / `Exo` / `Parallax` target layer-sharded inference; Rai's 150M–8B models fit on a
    single consumer GPU, so inference sharding is not a bottleneck.
- **Pull-based Docker worker over SSH/Slurm:**
  - Volunteers will not grant root SSH into home PCs; a pull-based Docker worker keeps the trust
    boundary clean in both directions (volunteers sandbox Rai; Rai sandboxes credentials).
- **Tailscale over self-hosted Headscale / raw WireGuard:**
  - Free tier covers up to 100 devices with zero VPN control-plane maintenance and declarative ACLs.
    Because the network layer is decoupled behind `GLOO_SOCKET_IFNAME=tailscale0`, migrating to
    self-hosted Headscale later requires zero changes to `src/rai/compute/`.

## Reopen if

- The vetted community pool exceeds 100 devices (migrate from Tailscale free tier to self-hosted
  Headscale).
- Unvetted/anonymous public participation is desired (requires Byzantine-tolerant gradient validation
  or verified compute protocols beyond `torchft`).
- Residential upload links prove too slow even for DiLoCo outer syncs at 8B (evaluate `DisTrO`/DeMo
  compressed momentum in a bounded 150M/500M ablation before adopting).
- Post-training moves to distributed asynchronous RL at scale (evaluate `PrimeIntellect-ai/prime-rl`
  alongside `vLLM`).

## Open items

- Provision the initial Ubuntu 24.04 LTS coordinator VPS using
  [deploy/compute/provision-vps.sh](../../deploy/compute/provision-vps.sh) and publish the first
  `ghcr.io/rai-llm/rai-worker:latest` image via
  [.github/workflows/build-worker.yml](../../.github/workflows/build-worker.yml).
- Run a 2-node 150M DiLoCo parity check against the Experiment 2 `nanotron` baseline (`reports/exp2/bpb.md`)
  before opening 1B/3B pooled runs.
