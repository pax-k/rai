"""Run the Rai community compute coordinator (FastAPI + SQLite + torchft Lighthouse, ADR 0010).

Usage:
    RAI_ADMIN_TOKEN=... uv run python compute/coordinator.py --host 127.0.0.1 --port 8788
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn

from rai.compute.coordinator import CoordinatorSettings, create_app
from rai.compute.hf_proxy import HfUploadProxy
from rai.compute.lighthouse import LighthouseManager
from rai.compute.store import ComputeStore


def build_coordinator_app(args: argparse.Namespace):
    admin_token = args.admin_token or os.environ.get("RAI_ADMIN_TOKEN", "")
    if not admin_token:
        raise SystemExit("error: set RAI_ADMIN_TOKEN or pass --admin-token")

    tailscale_ip = args.tailscale_ip or os.environ.get("RAI_TAILSCALE_IP", "127.0.0.1")
    public_url = args.public_url or os.environ.get("RAI_PUBLIC_URL", "https://coord.rai-llm.ro")
    worker_image = args.worker_image or os.environ.get("RAI_WORKER_IMAGE", "ghcr.io/rai-llm/rai-worker:latest")
    auto_sync = args.auto_sync_hf or os.environ.get("RAI_AUTO_SYNC_HF", "").lower() in ("1", "true", "yes")

    store = ComputeStore(args.db)
    lighthouse = LighthouseManager(
        advertise_host=tailscale_ip,
        bind_host=tailscale_ip,
        port_start=args.lighthouse_port_start,
        port_end=args.lighthouse_port_end,
        log_dir=Path(args.artifacts_dir).parent / "lighthouse_logs",
        dry_run=args.dry_run_lighthouse,
    )
    hf_proxy = HfUploadProxy(
        write_token=os.environ.get("HF_WRITE_TOKEN", ""),
        read_token=os.environ.get("HF_READ_TOKEN", ""),
        streams_bucket_id=os.environ.get("RAI_STREAMS_BUCKET", "rai-llm/rai-streams"),
        dry_run=args.dry_run_hf,
    )
    settings = CoordinatorSettings(
        admin_token=admin_token,
        public_url=public_url,
        worker_image=worker_image,
        artifacts_dir=Path(args.artifacts_dir),
        heartbeat_ttl_seconds=args.heartbeat_ttl,
        auto_sync_hf=auto_sync,
    )
    return create_app(store=store, lighthouse=lighthouse, hf_proxy=hf_proxy, settings=settings)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rai Community Compute Coordinator")
    ap.add_argument("--host", default=os.environ.get("RAI_COORD_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("RAI_COORD_PORT", "8788")))
    ap.add_argument("--db", type=Path, default=Path(os.environ.get("RAI_DB_PATH", "outputs/coordinator/state.db")))
    ap.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path(os.environ.get("RAI_ARTIFACTS_DIR", "outputs/coordinator/artifacts")),
    )
    ap.add_argument("--admin-token", default=None)
    ap.add_argument("--tailscale-ip", default=None)
    ap.add_argument("--public-url", default=None)
    ap.add_argument("--worker-image", default=None)
    ap.add_argument(
        "--lighthouse-port-start",
        type=int,
        default=int(os.environ.get("RAI_LIGHTHOUSE_PORT_START", "29510")),
    )
    ap.add_argument(
        "--lighthouse-port-end",
        type=int,
        default=int(os.environ.get("RAI_LIGHTHOUSE_PORT_END", "29599")),
    )
    ap.add_argument(
        "--heartbeat-ttl",
        type=int,
        default=int(os.environ.get("RAI_HEARTBEAT_TTL", "90")),
    )
    ap.add_argument("--auto-sync-hf", action="store_true")
    ap.add_argument("--dry-run-lighthouse", action="store_true")
    ap.add_argument("--dry-run-hf", action="store_true")
    args = ap.parse_args(argv)

    app = build_coordinator_app(args)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
