# Implementation Plan: Rai Community Compute Network (`torchft` + `torchtitan` + VPS Control Plane)

Status: approved & implemented (31 December 2026)  
Decision record: [ADR 0010](../adr/0010-community-compute-and-diloco.md)  
Operator & volunteer runbook: [docs/compute-network.md](../compute-network.md)

## Goal

Enable Rai to pool vetted community, university, and partner GPUs under a **sole operator** with zero SSH access to volunteer machines and zero write credentials exposed to untrusted hosts.

The architecture supports two complementary execution modes through one unified worker container and one low-cost CPU VPS control plane:

1. **Standalone Experiment Dispatch (Prototype Phase — 150M–1B, Evals, Post-training):**
   Dispatches independent arms (`eval/run.py`, `posttrain/generate.py`, `posttrain/judge.py`, single-node `train/launch.py` nanotron or TorchTitan runs) across idle volunteer GPUs at 100% scaling efficiency.
2. **Pooled Semi-Synchronous Pretraining (`torchft` + `torchtitan` DiLoCo — 1B → 3B → 8B):**
   Coordinates heterogeneous community GPUs over the public internet via **Tailscale** + **`torchft` Lighthouse** + **TorchTitan (`qwen3` flavors matching `src/rai/model_shapes.py`)** using DiLoCo periodic outer synchronization (`semi_sync_method = "diloco"`, `process_group = "gloo"`).

All data distribution and artifact archival integrate directly with Rai's Hugging Face Hub layout (`configs/release/hub.yaml` and [ADR 0007](../adr/0007-hugging-face-hub.md)):
- **Inputs (Data & Tokenizers):** Workers pull assigned shard slices from `hf://buckets/rai-llm/rai-runs/streams/<exp>/` using a read-only token scoped strictly to non-private streams (enforcing ADR 0007 `private_path_patterns`).
- **Outputs (Results & Checkpoints):** Workers never hold `HF_WRITE_TOKEN` or `WANDB_API_KEY`. Standalone outputs upload to the Coordinator VPS (validated for SHA-256, size limits, path traversal, and privacy rules), and **only the VPS** syncs them to `hf://buckets/rai-llm/rai-runs` or `rai-llm/rai-eval-results`. In DiLoCo runs, only **Replica 0** (your trusted anchor GPU node) persists checkpoints to the HF bucket.

```mermaid
flowchart LR
    OP["Sole Operator (Laptop)<br/>compute/ctl.py (RAI_ADMIN_TOKEN)"] -->|"HTTPS :443"| CADDY

    subgraph VPS["Control Plane VPS (Ubuntu 24.04, CPU-only, ~$5-10/mo)"]
        direction TB
        CADDY["Caddy TLS Proxy<br/>(:443 public, blocks /metrics)"]
        COORD["FastAPI Coordinator + SQLite<br/>(auth, GPU inventory, scheduler,<br/>HF upload proxy)"]
        LH["torchft Lighthouse<br/>(:29510-29599 on tailscale0 only)"]
        MLF["Optional MLflow / Prometheus<br/>(127.0.0.1 / Tailscale only)"]
        CADDY --> COORD
        COORD -->|"supervises"| LH
    end

    subgraph MESH["Tailscale Private Mesh (tag:rai-worker ACLs)"]
        W0["Anchor Node (Replica 0)<br/>Trusted GPU, checkpoints -> HF"]
        W1["Volunteer A (Docker)<br/>RTX 4090 24GB (Replica 1)"]
        W2["Volunteer B (Docker)<br/>2x RTX 3090 (Replica 2, local FSDP2)"]
        W3["Volunteer C (Docker)<br/>RTX 3060 12GB (Standalone evals)"]
    end

    subgraph HF["Hugging Face Hub (rai-llm, ADR 0007)"]
        BUCKET["Private Bucket<br/>hf://buckets/rai-llm/rai-runs"]
        EVALS["Public/Private Repos<br/>rai-eval-results, rai-tokenizer"]
    end

    COORD <-->|"Poll/Heartbeat/Lease + Artifact Upload"| MESH
    LH <-->|"DiLoCo Quorum & Heartbeats (tailscale0)"| W0
    LH <-->|"DiLoCo Quorum & Heartbeats (tailscale0)"| W1
    LH <-->|"DiLoCo Quorum & Heartbeats (tailscale0)"| W2
    W0 <-->|"Periodic Gloo AllReduce (tailscale0)"| W1
    W1 <-->|"Periodic Gloo AllReduce (tailscale0)"| W2
    BUCKET -->|"Read-only token (non-private streams)"| MESH
    COORD -->|"HF_WRITE_TOKEN (VPS-only)"| BUCKET
    COORD -->|"HF_WRITE_TOKEN (VPS-only)"| EVALS
    W0 -->|"Anchor checkpoints"| BUCKET
```

## Constitution Check

- **Principle I (Docs first):** Adds `docs/adr/0010-community-compute-and-diloco.md` and `docs/compute-network.md` before code changes, without drifting `docs/roadmap.md` or `docs/inventory/cost-estimates.csv` (`tests/test_docs_sync.py` remains green).
- **Principle IV (Privacy & secrets):** No tokens committed; `deploy/compute/.env` is gitignored. Coordinator rejects uploads and worker stream prefixes matching `configs/release/hub.yaml`'s `private_path_patterns`.
- **Principle VI (Reproducibility):** Every job and DiLoCo swarm records `git_commit`, `seed`, `shape`, `hf_stream_prefix`, generated TOML SHA-256, and hardware probe in SQLite and in run manifests.
- **Principle VIII (Offline & property tests):** Full offline `pytest` + Hypothesis suite covers TOML invariants, scheduling, token auth/revocation, path-traversal & privacy rejection, worker lifecycle, and provisioning script syntax.

## Security & Trust Boundary

`torchft` DiLoCo does not perform Byzantine gradient verification:
1. Onboarding is **vetted** (individual revocable `TS_AUTHKEY` tagged `tag:rai-worker` + per-volunteer `RAI_WORKER_TOKEN` stored as SHA-256).
2. Tailscale ACLs (`deploy/compute/tailscale-acl.json`) block `tag:rai-worker` from reaching SSH (`:22`) or operator personal devices—allowing only Coordinator HTTPS (`:443`), Lighthouse (`:29510-29599`), and peer Gloo/c10d ports (`:29500-29600`).
3. Workers run inside an unprivileged Docker container mounting only the GPU and a dedicated `rai-cache` volume, never holding `HF_WRITE_TOKEN` or `WANDB_API_KEY`.

## Architecture & File Map

### 1. Documentation & Governance
- `docs/adr/0010-community-compute-and-diloco.md` — Architecture decision record
- `docs/compute-network.md` — VPS provisioning, operator CLI, volunteer onboarding, DiLoCo tuning runbook
- `docs/plan/community-compute.md` — This implementation plan

### 2. Core Library (`src/rai/compute/`)
- `src/rai/compute/schema.py` — Typed Pydantic v2 contracts (structured job payloads, no arbitrary shell strings)
- `src/rai/compute/torchtitan.py` — TorchTitan `qwen3` `ModelArgs` + TorchFT DiLoCo TOML builder, VRAM estimator, `torchrun` launcher command builder
- `src/rai/compute/store.py` — SQLite WAL-mode persistence (`volunteers`, `workers`, `swarms`, `jobs`, `artifacts`), atomic claiming, heartbeat eviction & DiLoCo slot reclamation
- `src/rai/compute/lighthouse.py` — Subprocess supervisor for `torchft` Lighthouse (`:29510-29599`)
- `src/rai/compute/hf_proxy.py` — Coordinator-side Hugging Face bucket/Hub sync with ADR 0007 privacy & path-traversal guards
- `src/rai/compute/coordinator.py` — FastAPI control plane (`/healthz`, `/metrics`, `/v1/admin/*`, `/v1/worker/*`) + background stale-worker reaper
- `src/rai/compute/worker.py` — Pull-based GPU worker agent (GPU/Tailscale probing, HF read-only cache pull, typed executors, artifact uploader, clean shutdown)

### 3. CLI Entrypoints & TorchTitan Plugin (`compute/`)
- `compute/coordinator.py` — Runs the FastAPI coordinator via `uvicorn`
- `compute/worker.py` — Runs the worker agent daemon (`--once`, `--dry-run`)
- `compute/ctl.py` — Sole-operator CLI (`volunteer`, `workers`, `submit`, `jobs`, `cancel`, `swarm`, `push-stream`)
- `compute/torchtitan_launch.py` — Generates `config.toml` + `manifest.json` and launches `torchrun`
- `compute/rai_torchtitan_models.py` — Registers Rai shapes (`rai_tiny`..`rai_8b_deep`) into TorchTitan's `qwen3` registry + `RaiShardedTokenDataset`

### 4. VPS Provisioning, Docker, Caddy & Tailscale (`deploy/compute/`)
- `deploy/compute/provision-vps.sh` — Idempotent Ubuntu 24.04 LTS bootstrap (Docker, Tailscale, UFW, fail2ban, systemd, smoke checks)
- `deploy/compute/cloud-init.yaml` — Zero-touch cloud-init userdata template
- `deploy/compute/docker-compose.coordinator.yml` — Coordinator + Caddy (+ optional `--profile mlflow`)
- `deploy/compute/Caddyfile` — Automatic TLS + public `/metrics` 403 block
- `deploy/compute/coordinator.Dockerfile` — CPU Python 3.12 + `uv` + `rai[compute]` + `torchft` + `hf` CLI
- `deploy/compute/worker.Dockerfile` & `deploy/compute/worker-entrypoint.sh` — CUDA + PyTorch + `torchtitan` + `torchft` + `tailscale` + `rai[compute,eval]`
- `deploy/compute/tailscale-acl.json` — Least-privilege Tailscale ACL policy
- `deploy/compute/.env.example` — VPS environment variable template
- `deploy/compute/join.sh` — One-command volunteer onboarding script
- `.github/workflows/build-worker.yml` — GHCR image build pipeline

## Verification Strategy

### Offline Automated Tests
- `tests/test_compute_torchtitan.py` — Shape/TOML invariants + Hypothesis property tests + sharded token dataset partitioning
- `tests/test_compute_coordinator.py` — Auth/revocation, VRAM-aware scheduling, anchor Replica 0 pinning, stale-worker eviction, Hypothesis privacy/path-traversal tests, artifact upload + HF sync
- `tests/test_compute_worker.py` — End-to-end mock worker lifecycle against in-process coordinator for standalone & DiLoCo jobs
- `tests/test_compute_provision.py` — `bash -n` on shell scripts, YAML/JSON parsing, zero secret literals check
- Full regression: `uv run ruff check` and `uv run pytest` (including `tests/test_docs_sync.py`)

### Live VPS Rollout Verification
1. Provision Ubuntu 24.04 VPS with `deploy/compute/provision-vps.sh`; verify `/healthz` returns 200 and public `/metrics` returns 403.
2. Mint volunteer token with `compute/ctl.py volunteer add test-gpu`.
3. Run standalone smoke job (`compute/ctl.py submit smoke`) and verify artifact upload + HF bucket sync.
4. Run 2-node 150M DiLoCo smoke swarm (`compute/ctl.py swarm start`), confirm Lighthouse quorum and survival when killing Replica 1 mid-run.
