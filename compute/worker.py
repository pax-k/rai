"""Run the pull-based community GPU worker daemon (ADR 0010).

Usage:
    RAI_COORDINATOR=https://coord.yourdomain.ro RAI_WORKER_TOKEN=rai_w_... \
        uv run python compute/worker.py [--cache-dir /cache] [--once] [--dry-run]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from rai.compute.worker import WorkerAgent


def main(argv: list[str] | None = None) -> int:
    # Pop sensitive tokens from os.environ immediately so child job processes cannot inherit them.
    env_worker_token = os.environ.pop("RAI_WORKER_TOKEN", "")
    os.environ.pop("TS_AUTHKEY", None)

    ap = argparse.ArgumentParser(description="Rai Community Compute Worker Agent")
    ap.add_argument("--coordinator", default=os.environ.get("RAI_COORDINATOR", ""))
    ap.add_argument("--token", default="", help="Prefer RAI_WORKER_TOKEN env var instead of CLI argv")
    ap.add_argument("--cache-dir", type=Path, default=Path(os.environ.get("RAI_CACHE_DIR", "/cache")))
    ap.add_argument("--gpu-tier", default=os.environ.get("RAI_GPU_TIER", "default"))
    ap.add_argument("--gloo-ifname", default=os.environ.get("GLOO_SOCKET_IFNAME", "tailscale0"))
    ap.add_argument(
        "--active-hours",
        default=os.environ.get("RAI_ACTIVE_HOURS", "") or None,
        help="Optional UTC window 'HH:MM-HH:MM' when this worker may claim jobs (e.g. '23:00-07:00')",
    )
    ap.add_argument(
        "--max-job-seconds",
        type=int,
        default=int(os.environ["RAI_MAX_JOB_SECONDS"]) if os.environ.get("RAI_MAX_JOB_SECONDS") else None,
        help="Hard per-job runtime cap in seconds before cleanly cancelling",
    )
    ap.add_argument("--poll-interval", type=float, default=10.0)
    ap.add_argument("--heartbeat-interval", type=float, default=30.0)
    ap.add_argument("--once", action="store_true", help="Claim and run at most one job, then exit")
    ap.add_argument("--dry-run", action="store_true", help="Generate execution plans without running heavy workloads")
    args = ap.parse_args(argv)

    worker_token = args.token or env_worker_token
    if not args.coordinator:
        print("error: set RAI_COORDINATOR or pass --coordinator", file=sys.stderr)
        return 2
    if not worker_token:
        print("error: set RAI_WORKER_TOKEN (preferred) or pass --token", file=sys.stderr)
        return 2

    agent = WorkerAgent(
        coordinator_url=args.coordinator,
        worker_token=worker_token,
        cache_dir=args.cache_dir,
        gpu_tier=args.gpu_tier,
        poll_interval_seconds=args.poll_interval,
        heartbeat_interval_seconds=args.heartbeat_interval,
        gloo_ifname=args.gloo_ifname,
        active_hours=args.active_hours,
        max_job_seconds=args.max_job_seconds,
        dry_run=args.dry_run,
    )
    if args.once:
        did_work = agent.run_once()
        print("completed 1 job" if did_work else "no eligible jobs queued")
        return 0

    agent.run_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
