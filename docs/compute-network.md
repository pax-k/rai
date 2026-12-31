# Rai Community Compute Network Runbook

Operate Rai's community GPU pool as a **sole operator**: dispatch standalone evaluations, synthetic
post-training shards, and single-node ablations today, and pool vetted volunteer GPUs into
**`torchft` + `torchtitan` DiLoCo** pretraining runs at 1B–8B.

Design & security boundary: [ADR 0010](adr/0010-community-compute-and-diloco.md)  
Implementation blueprint: [docs/plan/community-compute.md](plan/community-compute.md)

---

## 1. Architecture Overview

| Plane | Where it runs | Responsibility | Secrets held |
|---|---|---|---|
| **Operator CLI** (`compute/ctl.py`) | Your laptop | Add/revoke volunteers, view GPUs, queue jobs, start/stop DiLoCo swarms | `RAI_ADMIN_TOKEN`, `HF_TOKEN` (for pushing streams) |
| **Control Plane VPS** (`deploy/compute/`) | 1× Ubuntu 24.04 CPU VPS (~€5–10/mo, 2–4 vCPU, 4–8 GB RAM, 40+ GB NVMe) | Caddy TLS, FastAPI + SQLite scheduler, `torchft` Lighthouse (`:29510–29599` on `tailscale0`), HF upload proxy | `RAI_ADMIN_TOKEN`, `HF_WRITE_TOKEN`, `HF_READ_TOKEN`, `TS_AUTHKEY_COORD` |
| **Anchor Node** (Replica 0) | Your trusted GPU or rented spot GPU | Runs `replica_id = 0` in DiLoCo swarms with `[checkpoint] enable = true` | `RAI_WORKER_TOKEN`, `TS_AUTHKEY`, `HF_WRITE_TOKEN` (optional for direct checkpoint sync) |
| **Community Workers** (`rai-worker` Docker) | Volunteer NVIDIA/AMD machines | Poll jobs, pull non-private streams, run standalone jobs or DiLoCo replicas `1..N-1`, upload results to VPS | `RAI_WORKER_TOKEN` (revocable), `TS_AUTHKEY` (`tag:rai-worker`) — **never** `HF_WRITE_TOKEN` or `WANDB_API_KEY` |

---

## 2. One-Time VPS Setup (15 Minutes)

### Step 2.1: Configure Tailscale ACLs

1. Open the Tailscale Admin Console → **Access Controls** and paste
   [deploy/compute/tailscale-acl.json](../deploy/compute/tailscale-acl.json) (replacing
   `you@example.com` with your Tailscale admin email).
2. Generate two reusable or single-use **Auth Keys**:
   - **Coordinator key (`TS_AUTHKEY_COORD`):** tagged `tag:rai-coord` (pre-approved, non-ephemeral).
   - **Volunteer keys:** generated per volunteer, tagged `tag:rai-worker`, single-use (or ephemeral).

### Step 2.2: Point DNS to Your VPS

Create an `A` record pointing `coord.yourdomain.ro` to the VPS public IPv4 address. Caddy will
automatically provision a Let's Encrypt TLS certificate on first start.

### Step 2.3: Provision Ubuntu 24.04 LTS

Either pass [deploy/compute/cloud-init.yaml](../deploy/compute/cloud-init.yaml) when creating the
VPS, or SSH into a fresh Ubuntu 24.04 LTS server and run:

```bash
curl -fsSL https://raw.githubusercontent.com/pax-k/rai/main/deploy/compute/provision-vps.sh -o provision-vps.sh

sudo COORD_DOMAIN="coord.yourdomain.ro" \
     TS_AUTHKEY_COORD="tskey-auth-..." \
     bash provision-vps.sh
```

The script is idempotent and will:
- Install Docker Engine, Compose plugin, Tailscale, UFW, and `fail2ban`.
- Lock down UFW: publicly allow only `22/tcp` (rate-limited), `80/tcp`, and `443/tcp`; allow
  `29510:29599/tcp` (TorchFT Lighthouse) and `3000/tcp` (Grafana) **only** on `tailscale0` (never
  exposing coordinator `:8788` to workers).
- Clone `pax-k/rai` into `/opt/rai`, create `/var/lib/rai-coordinator`, and generate
  `/opt/rai/deploy/compute/.env` with strong random `RAI_ADMIN_TOKEN` and `GRAFANA_ADMIN_PASSWORD`.
- Install and enable `rai-coordinator.service` (`systemd`) running
  `deploy/compute/docker-compose.coordinator.yml`.

### Step 2.4: Add Hugging Face Tokens on the VPS

Edit `/opt/rai/deploy/compute/.env` on the VPS (never commit this file):

```bash
# Write token (stays strictly on the VPS — used by HF upload proxy to push to rai-llm/rai-runs)
HF_WRITE_TOKEN=hf_...

# Dedicated non-private bucket/repo for worker stream pulls (separate from private rai-llm/rai-runs)
RAI_STREAMS_BUCKET=rai-llm/rai-streams

# Read-only fine-grained token scoped EXCLUSIVELY to `rai-llm/rai-streams` (NEVER org-wide `rai-llm`,
# and NEVER granted read access to `rai-llm/rai-runs` or `rai-llm/rai-eval-fresh`)
HF_READ_TOKEN=hf_...
```

Restart the service and verify health:

```bash
sudo systemctl restart rai-coordinator

# Public healthz returns 200 OK
curl -fsS https://coord.yourdomain.ro/healthz

# Public /metrics MUST return 403 Forbidden
curl -i https://coord.yourdomain.ro/metrics
```

Copy `RAI_ADMIN_TOKEN` from `/opt/rai/deploy/compute/.env` to your laptop shell environment:

```bash
export RAI_COORDINATOR_URL="https://coord.yourdomain.ro"
export RAI_ADMIN_TOKEN="<copied-token>"
```

### Step 2.5: Enable Pre-configured Grafana & Prometheus Dashboard (Optional)

Start the bundled `observability` profile on the VPS to scrape `127.0.0.1:8788/metrics` and serve the
pre-provisioned **Rai Community Compute Overview** dashboard strictly over Tailscale
(`http://<RAI_TAILSCALE_IP>:3000`, never exposed publicly):

```bash
cd /opt/rai/deploy/compute
docker compose -f docker-compose.coordinator.yml --env-file .env --profile observability up -d
```

---

## 3. Sole-Operator Workflow (`compute/ctl.py`)

### 3.1 Onboard or Revoke a Volunteer

```bash
# Mint a per-volunteer token + ready-to-share onboarding command
uv run python compute/ctl.py volunteer add "cluj-rtx4090" --note "UTCN lab workstation"

# List volunteers
uv run python compute/ctl.py volunteer list

# Instant kill-switch (immediately rejects future heartbeats, claims, and uploads)
uv run python compute/ctl.py volunteer revoke <volunteer_id>
```

### 3.2 Inspect Live Community GPUs

```bash
uv run python compute/ctl.py workers
```

### 3.3 Push Training Streams to the Dedicated Non-Private Worker Streams Bucket

Keep community worker training streams in a dedicated non-private bucket (`rai-llm/rai-streams`,
configured via `RAI_STREAMS_BUCKET`), separate from Rai's private working bucket
(`rai-llm/rai-runs`). The coordinator's `/v1/worker/hf-read-config` endpoint serves only
`RAI_STREAMS_BUCKET`, and stream prefix validation rejects any prefix outside `streams/<name>` or
referencing private buckets/paths:

```bash
# Push tokenized shards (produced by train/tokenize.py) under streams/<name>
hf sync outputs/shards/exp2/bpe-96k-ro70 hf://buckets/rai-llm/rai-streams/streams/exp2-bpe96k
```

> Never push `eval_fresh`, `heldout`, `team`, or `removed` directories under a stream prefix—the
> coordinator enforces ADR 0007's `private_path_patterns` and rejects them automatically.

### 3.4 Dispatch Standalone Jobs (Immediate Prototype ROI)

Standalone jobs run on any single matching volunteer GPU with 100% scaling efficiency:

```bash
# Quick end-to-end smoke test
uv run python compute/ctl.py submit smoke

# Evaluation suite on a Hub checkpoint
uv run python compute/ctl.py submit eval \
  --model rai-llm/rai-150m-base \
  --suite english_base \
  --min-vram 12

# Single-node nanotron ablation arm (e.g. Exp 3 / Exp 4 / Exp 9)
uv run python compute/ctl.py submit nanotron \
  --shape 150m \
  --stream-prefix streams/exp2-bpe96k \
  --seed 42 \
  --lr 1e-3 \
  --min-vram 16

# Sharded synthetic post-training generation (4 independent shards)
for i in 0 1 2 3; do
  uv run python compute/ctl.py submit posttrain \
    --stage generate \
    --config-path configs/posttrain/sft.yaml \
    --shard-index $i --num-shards 4 --min-vram 24
done
```

Monitor jobs and cancel if needed:

```bash
uv run python compute/ctl.py jobs
uv run python compute/ctl.py cancel <job_id>
```

### 3.5 Launch a Pooled `torchft` + `torchtitan` DiLoCo Swarm

When pooling multiple volunteer GPUs onto a single 150M parity check, 1B, 3B, or 8B pretraining run:

```bash
uv run python compute/ctl.py swarm start \
  --run-id rai-3b-diloco-01 \
  --shape 3b-balanced \
  --group-size 8 \
  --min-replica-size 1 \
  --sync-steps 100 \
  --steps 50000 \
  --stream-prefix streams/exp_3b \
  --anchor-worker <your-anchor-worker-id>
```

What happens automatically:
1. The Coordinator VPS allocates a Lighthouse port (`29510–29599`) on `tailscale0` and starts
   `python -m torchft.lighthouse --port <port>`.
2. It renders a validated TorchTitan + TorchFT TOML config (`semi_sync_method = "diloco"`,
   `process_group = "gloo"`, `data_parallel_replicate_degree = 1`) matching `src/rai/model_shapes.py`.
3. It creates replica jobs `0..group_size-1`:
   - **Replica 0** is pinned to `--anchor-worker` with `[checkpoint] enable = true`.
   - **Replicas 1..N-1** are claimed by any online volunteer GPU meeting the shape's VRAM floor.
4. If a volunteer shuts down their PC, `torchft` evicts that replica without crashing the run, and
   after the heartbeat TTL (90s) the coordinator releases that `replica_id` slot so another
   volunteer can join seamlessly and sync weights from the healthy quorum.

Inspect or stop a swarm:

```bash
uv run python compute/ctl.py swarm list
uv run python compute/ctl.py swarm status rai-3b-diloco-01
uv run python compute/ctl.py swarm stop rai-3b-diloco-01
```

---

## 4. Volunteer Onboarding Guide (3 Minutes)

### Prerequisites
- Linux machine (or WSL2) with an **NVIDIA GPU** (CUDA + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)) or **AMD GPU** (ROCm `/dev/kfd` + `/dev/dri`) — ≥12 GB VRAM for evals/150M–500M; ≥24 GB for 1B–3B
- Docker Engine
- Two tokens provided by the Rai operator: `TS_AUTHKEY` and `RAI_WORKER_TOKEN`

### Security Guarantees for Volunteers
- **No SSH access** to your machine.
- Runs inside a sandboxed container with access **only** to your GPU and a dedicated Docker volume (`rai-cache`).
- Every published image (`rai-worker`, `rai-worker-rocm`, `rai-coordinator`) includes a signed **GitHub Artifact Attestation** (`actions/attest-build-provenance`); set `RAI_VERIFY_ATTESTATION=true` in `join.sh` to verify provenance automatically via `gh attestation verify` before starting.
- Stop or remove at any time with `docker rm -f rai-worker`.

### One-Command Start (Auto-detects CUDA or ROCm)

```bash
curl -fsSL https://raw.githubusercontent.com/pax-k/rai/main/deploy/compute/join.sh | \
  TS_AUTHKEY="tskey-auth-..." \
  RAI_WORKER_TOKEN="rai_w_..." \
  RAI_COORDINATOR="https://coord.yourdomain.ro" \
  bash
```

### Optional Resource, Schedule & Verification Controls

Volunteers can cap resource usage, restrict runtime to off-peak hours (UTC), pin a specific GPU, or verify image provenance:

```bash
curl -fsSL https://raw.githubusercontent.com/pax-k/rai/main/deploy/compute/join.sh | \
  TS_AUTHKEY="tskey-auth-..." \
  RAI_WORKER_TOKEN="rai_w_..." \
  RAI_COORDINATOR="https://coord.yourdomain.ro" \
  RAI_BACKEND="auto" \
  RAI_GPU_DEVICES="device=0" \
  RAI_MAX_RAM="32g" \
  RAI_MAX_CPUS="8" \
  RAI_ACTIVE_HOURS="23:00-07:00" \
  RAI_MAX_JOB_SECONDS="14400" \
  RAI_VERIFY_ATTESTATION="true" \
  bash
```

- `RAI_BACKEND`: `auto` (default), `cuda` (`ghcr.io/rai-llm/rai-worker:latest`), or `rocm` (`ghcr.io/rai-llm/rai-worker-rocm:latest`).
- `RAI_GPU_DEVICES`: NVIDIA GPU selector (`all` or `device=0`, `device=0,1`).
- `RAI_MAX_RAM` / `RAI_MAX_CPUS`: Docker `--memory` and `--cpus` hard caps.
- `RAI_ACTIVE_HOURS`: `HH:MM-HH:MM` UTC window (supports overnight wrap-around like `23:00-07:00`); outside the window, the worker stays idle and does not claim new jobs.
- `RAI_MAX_JOB_SECONDS`: hard per-job timeout; if exceeded, the worker cleanly stops the child process and releases the slot back to the queue.

View worker logs: `docker logs -f rai-worker`

---

## 5. VRAM Floors & DiLoCo Tuning Reference

| Rai Shape | Params (Body / Total @ 96k) | Min VRAM / Replica (bf16 + AC) | Recommended Node Setup |
|---|---|---|---|
| `150m` | 142M / 240M | 8 GB | Any single consumer GPU (RTX 3060/4060+) |
| `500m` | 485M / 633M | 12 GB | Single 12–16 GB GPU |
| `1b` | 970M / 1.17B | 16 GB | Single 16–24 GB GPU (RTX 3090/4090/L4) |
| `3b-deep` / `3b-balanced` | 2.81B / 3.01–3.11B | 24 GB | 1×24 GB (AC on) or 2×24 GB / 1×48 GB (L40S) |
| `8b` / `8b-deep` | 6.95–6.98B / 7.73–7.77B | 48 GB | 1×80 GB (A100/H100) or 4×24 GB (local FSDP2) |

### Handling Heterogeneous Speeds
In synchronous DiLoCo, fast GPUs wait for slower peers at each `sync_steps` barrier. Keep throughput
high by:
1. Using `--min-vram` / `--gpu-tier` to group similar GPUs into the same swarm.
2. Increasing `sync_steps` (e.g., `100`–`500`) so WAN Gloo communication is amortized below 5% of
   wall-clock time.
3. Keeping `min_replica_size = 1` during early community runs so the swarm never stalls if
   volunteers disconnect overnight.

### Running TorchTitan + TorchFT Locally (Dry Run / Debugging)

Generate a TorchTitan TOML and provenance manifest offline without starting Docker:

```bash
uv run python compute/torchtitan_launch.py \
  --shape 150m \
  --shards outputs/shards/exp2/bpe-96k-ro70 \
  --tokenizer tokenizer/frozen/bpe-96k-ro70 \
  --run-dir outputs/runs/torchtitan-smoke \
  --diloco --lighthouse http://127.0.0.1:29510 \
  --replica-id 0 --group-size 2 --min-replica-size 1 --sync-steps 10 \
  --gpus 1 --anchor --dry-run
```
