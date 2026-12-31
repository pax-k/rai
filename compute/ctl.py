"""Sole-operator CLI for Rai's community GPU compute network (ADR 0010).

Environment variables:
    RAI_COORDINATOR_URL  Coordinator base URL (e.g. https://coord.yourdomain.ro)
    RAI_ADMIN_TOKEN      Operator bearer token from deploy/compute/.env on the VPS

Examples:
    uv run python compute/ctl.py volunteer add "cluj-rtx4090" --note "UTCN workstation"
    uv run python compute/ctl.py workers
    uv run python compute/ctl.py submit smoke
    uv run python compute/ctl.py submit eval --model rai-llm/rai-150m-base --suite english_base
    uv run python compute/ctl.py swarm start --run-id rai-3b-01 --shape 3b-balanced --group-size 4 --stream-prefix streams/exp_3b
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Any

import httpx


def _current_git_commit() -> str:
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


class OperatorClient:
    def __init__(self, base_url: str, admin_token: str, client: httpx.Client | None = None) -> None:
        if not base_url:
            raise ValueError("set RAI_COORDINATOR_URL or pass --url")
        if not admin_token:
            raise ValueError("set RAI_ADMIN_TOKEN or pass --token")
        self.base_url = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {admin_token}"}
        self._client = client or httpx.Client(base_url=self.base_url, headers=self.headers, timeout=30.0)

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        resp = self._client.get(path, params=params, headers=self.headers)
        resp.raise_for_status()
        return resp.json()

    def post(self, path: str, payload: dict[str, Any] | None = None) -> Any:
        resp = self._client.post(path, json=payload, headers=self.headers)
        resp.raise_for_status()
        return resp.json()


def _print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print(fmt.format(*["-" * w for w in widths]))
    for row in rows:
        print(fmt.format(*row))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Rai Community Compute Operator CLI")
    ap.add_argument("--url", default=os.environ.get("RAI_COORDINATOR_URL", ""))
    ap.add_argument("--token", default=os.environ.get("RAI_ADMIN_TOKEN", ""))
    ap.add_argument("--json", dest="as_json", action="store_true", help="Print raw JSON output")

    sub = ap.add_subparsers(dest="cmd", required=True)

    # volunteer
    p_vol = sub.add_parser("volunteer", help="Manage vetted volunteers")
    vol_sub = p_vol.add_subparsers(dest="vol_cmd", required=True)
    p_vadd = vol_sub.add_parser("add", help="Mint a worker token and onboarding snippet")
    p_vadd.add_argument("name", help="Volunteer display name")
    p_vadd.add_argument("--note", default="", help="Optional hardware / contact note")
    vol_sub.add_parser("list", help="List volunteers")
    p_vrev = vol_sub.add_parser("revoke", help="Immediately revoke a volunteer token")
    p_vrev.add_argument("volunteer_id")

    # workers
    sub.add_parser("workers", help="List connected community GPUs")

    # submit
    p_sub = sub.add_parser("submit", help="Enqueue a standalone job")
    sub_kind = p_sub.add_subparsers(dest="job_kind", required=True)

    p_smoke = sub_kind.add_parser("smoke", help="Enqueue an end-to-end smoke job")
    p_smoke.add_argument("--message", default="rai-compute-smoke")
    p_smoke.add_argument("--min-vram", type=int, default=0)
    p_smoke.add_argument("--min-gpus", type=int, default=0)

    p_eval = sub_kind.add_parser("eval", help="Enqueue an lm-evaluation-harness job")
    p_eval.add_argument("--model", required=True)
    p_eval.add_argument("--suite", default="english_base")
    p_eval.add_argument("--kind", choices=["base", "instruct"], default="base")
    p_eval.add_argument("--revision", default="main")
    p_eval.add_argument("--limit", type=int, default=None)
    p_eval.add_argument("--min-vram", type=int, default=12)

    p_nano = sub_kind.add_parser("nanotron", help="Enqueue a single-node nanotron training job")
    p_nano.add_argument("--shape", required=True)
    p_nano.add_argument("--stream-prefix", required=True)
    p_nano.add_argument("--tokenizer", default="tokenizer/frozen/bpe-96k-ro70")
    p_nano.add_argument("--seed", type=int, default=0)
    p_nano.add_argument("--lr", type=float, default=1e-3)
    p_nano.add_argument("--max-steps", type=int, default=None)
    p_nano.add_argument("--min-vram", type=int, default=0)
    p_nano.add_argument("--min-gpus", type=int, default=1)

    p_tt = sub_kind.add_parser("torchtitan", help="Enqueue a single-node TorchTitan training job")
    p_tt.add_argument("--shape", required=True)
    p_tt.add_argument("--stream-prefix", required=True)
    p_tt.add_argument("--tokenizer", default="tokenizer/frozen/bpe-96k-ro70")
    p_tt.add_argument("--seed", type=int, default=0)
    p_tt.add_argument("--lr", type=float, default=3e-4)
    p_tt.add_argument("--steps", type=int, default=1000)
    p_tt.add_argument("--min-vram", type=int, default=0)
    p_tt.add_argument("--min-gpus", type=int, default=1)

    p_pt = sub_kind.add_parser("posttrain", help="Enqueue a post-training / synthetic generation shard")
    p_pt.add_argument("--stage", choices=["generate", "judge", "prepare", "train"], default="generate")
    p_pt.add_argument("--config-path", required=True)
    p_pt.add_argument("--input-prefix", default="")
    p_pt.add_argument("--shard-index", type=int, default=0)
    p_pt.add_argument("--num-shards", type=int, default=1)
    p_pt.add_argument("--min-vram", type=int, default=16)

    # jobs / cancel
    p_jobs = sub.add_parser("jobs", help="List jobs")
    p_jobs.add_argument("--status", default=None)
    p_jobs.add_argument("--swarm-id", default=None)
    p_cancel = sub.add_parser("cancel", help="Cancel a job")
    p_cancel.add_argument("job_id")

    # swarm
    p_sw = sub.add_parser("swarm", help="Manage torchft + torchtitan DiLoCo swarms")
    sw_sub = p_sw.add_subparsers(dest="sw_cmd", required=True)

    p_sw_start = sw_sub.add_parser("start", help="Launch a DiLoCo swarm")
    p_sw_start.add_argument("--run-id", required=True)
    p_sw_start.add_argument("--shape", required=True)
    p_sw_start.add_argument("--stream-prefix", required=True)
    p_sw_start.add_argument("--tokenizer", default="tokenizer/frozen/bpe-96k-ro70")
    p_sw_start.add_argument("--vocab-size", type=int, default=96000)
    p_sw_start.add_argument("--group-size", type=int, default=2)
    p_sw_start.add_argument("--min-replica-size", type=int, default=1)
    p_sw_start.add_argument("--sync-steps", type=int, default=100)
    p_sw_start.add_argument("--steps", type=int, default=5000)
    p_sw_start.add_argument("--lr", type=float, default=3e-4)
    p_sw_start.add_argument("--seed", type=int, default=0)
    p_sw_start.add_argument("--anchor-worker", default=None)
    p_sw_start.add_argument("--min-vram", type=int, default=None)
    p_sw_start.add_argument("--min-gpus", type=int, default=1)
    p_sw_start.add_argument("--gpu-tier", default=None)

    sw_sub.add_parser("list", help="List DiLoCo swarms")
    p_sw_status = sw_sub.add_parser("status", help="Inspect one swarm and its replica jobs")
    p_sw_status.add_argument("swarm_id")
    p_sw_stop = sw_sub.add_parser("stop", help="Stop a swarm and terminate its Lighthouse")
    p_sw_stop.add_argument("swarm_id")

    # push-stream (wraps tools/sync_hub.py)
    p_push = sub.add_parser("push-stream", help="Upload local shards to Rai's private HF bucket")
    p_push.add_argument("local_dir")
    p_push.add_argument("remote_prefix")
    p_push.add_argument("--dry-run", action="store_true")

    return ap


def main(argv: list[str] | None = None, *, client: OperatorClient | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.cmd == "push-stream":
        cmd = [sys.executable, "tools/sync_hub.py", "push", args.local_dir, args.remote_prefix]
        if args.dry_run:
            cmd.append("--dry-run")
        return subprocess.run(cmd, check=False).returncode

    op = client or OperatorClient(args.url, args.token)

    if args.cmd == "volunteer":
        if args.vol_cmd == "add":
            data = op.post("/v1/admin/volunteers", {"display_name": args.name, "note": args.note})
            if args.as_json:
                print(json.dumps(data, indent=2))
            else:
                v = data["volunteer"]
                print(f"Created volunteer {v['id']} ({v['display_name']})")
                print(f"RAI_WORKER_TOKEN: {data['worker_token']}  (shown once!)\n")
                print("One-line volunteer join command:")
                print(f"  {data['join_command']}\n")
                print("Direct Docker command:")
                print(f"  {data['docker_command']}")
        elif args.vol_cmd == "list":
            rows = op.get("/v1/admin/volunteers")
            if args.as_json:
                print(json.dumps(rows, indent=2))
            else:
                _print_table(
                    ["ID", "NAME", "STATUS", "TAG", "NOTE"],
                    [[r["id"], r["display_name"], r["status"], r["tailscale_tag"], r["note"]] for r in rows],
                )
        elif args.vol_cmd == "revoke":
            data = op.post(f"/v1/admin/volunteers/{args.volunteer_id}/revoke")
            if args.as_json:
                print(json.dumps(data, indent=2))
            else:
                print(f"Revoked {data['id']} ({data['display_name']})")
                print(
                    "Note: also remove/expire this volunteer's Tailscale peer in the Tailscale Admin Console "
                    "(https://login.tailscale.com/admin/machines)."
                )
        return 0

    if args.cmd == "workers":
        rows = op.get("/v1/admin/workers")
        if args.as_json:
            print(json.dumps(rows, indent=2))
        else:
            _print_table(
                ["WORKER_ID", "VOLUNTEER", "STATUS", "GPUS", "VRAM_GB", "TAILSCALE_IP", "JOB"],
                [
                    [
                        r["id"],
                        r.get("volunteer_name") or r["volunteer_id"],
                        r["status"],
                        str(r["gpu_count"]),
                        f"{r['total_vram_gb']:.1f}",
                        r["tailscale_ip"] or "-",
                        r["current_job_id"] or "-",
                    ]
                    for r in rows
                ],
            )
        return 0

    if args.cmd == "submit":
        commit = _current_git_commit()
        if args.job_kind == "smoke":
            req = {
                "kind": "smoke",
                "payload": {"message": args.message},
                "min_vram_gb": args.min_vram,
                "min_gpus": args.min_gpus,
                "git_commit": commit,
            }
        elif args.job_kind == "eval":
            req = {
                "kind": "eval",
                "payload": {
                    "model": args.model,
                    "suite": args.suite,
                    "kind": args.kind,
                    "revision": args.revision,
                    "limit": args.limit,
                },
                "min_vram_gb": args.min_vram,
                "min_gpus": 1,
                "git_commit": commit,
            }
        elif args.job_kind == "nanotron":
            req = {
                "kind": "train_nanotron",
                "payload": {
                    "shape": args.shape,
                    "hf_stream_prefix": args.stream_prefix,
                    "tokenizer_ref": args.tokenizer,
                    "seed": args.seed,
                    "lr": args.lr,
                    "max_steps": args.max_steps,
                },
                "min_vram_gb": args.min_vram,
                "min_gpus": args.min_gpus,
                "git_commit": commit,
            }
        elif args.job_kind == "torchtitan":
            req = {
                "kind": "train_torchtitan",
                "payload": {
                    "shape": args.shape,
                    "hf_stream_prefix": args.stream_prefix,
                    "tokenizer_ref": args.tokenizer,
                    "seed": args.seed,
                    "lr": args.lr,
                    "steps": args.steps,
                },
                "min_vram_gb": args.min_vram,
                "min_gpus": args.min_gpus,
                "git_commit": commit,
            }
        else:
            req = {
                "kind": "posttrain",
                "payload": {
                    "stage": args.stage,
                    "config_path": args.config_path,
                    "hf_input_prefix": args.input_prefix,
                    "shard_index": args.shard_index,
                    "num_shards": args.num_shards,
                },
                "min_vram_gb": args.min_vram,
                "min_gpus": 1,
                "git_commit": commit,
            }
        data = op.post("/v1/admin/jobs", req)
        print(json.dumps(data, indent=2) if args.as_json else f"Queued {data['id']} ({data['kind']}, min_vram={data['min_vram_gb']}GB)")
        return 0

    if args.cmd == "jobs":
        params = {k: v for k, v in (("status", args.status), ("swarm_id", args.swarm_id)) if v}
        rows = op.get("/v1/admin/jobs", params=params)
        if args.as_json:
            print(json.dumps(rows, indent=2))
        else:
            _print_table(
                ["JOB_ID", "KIND", "STATUS", "SWARM", "REP", "WORKER", "VRAM"],
                [
                    [
                        r["id"],
                        r["kind"],
                        r["status"],
                        r["swarm_id"] or "-",
                        str(r["replica_id"]) if r["replica_id"] is not None else "-",
                        r["assigned_worker_id"] or "-",
                        f"{r['min_vram_gb']}GB",
                    ]
                    for r in rows
                ],
            )
        return 0

    if args.cmd == "cancel":
        data = op.post(f"/v1/admin/jobs/{args.job_id}/cancel")
        print(json.dumps(data, indent=2) if args.as_json else f"Cancelled {data['id']}")
        return 0

    if args.cmd == "swarm":
        if args.sw_cmd == "start":
            req = {
                "run_id": args.run_id,
                "shape": args.shape,
                "hf_stream_prefix": args.stream_prefix,
                "tokenizer_ref": args.tokenizer,
                "vocab_size": args.vocab_size,
                "group_size": args.group_size,
                "min_replica_size": args.min_replica_size,
                "sync_steps": args.sync_steps,
                "steps": args.steps,
                "lr": args.lr,
                "seed": args.seed,
                "anchor_worker_id": args.anchor_worker,
                "min_vram_gb": args.min_vram,
                "min_gpus": args.min_gpus,
                "gpu_tier": args.gpu_tier,
                "git_commit": _current_git_commit(),
            }
            data = op.post("/v1/admin/swarms", req)
            if args.as_json:
                print(json.dumps(data, indent=2))
            else:
                print(f"Started DiLoCo swarm {data['id']} ({data['shape']}, group_size={data['group_size']})")
                print(f"  Lighthouse: {data['lighthouse_url']}")
                print(f"  Stream:     {data['hf_stream_prefix']}")
                print(f"  Config SHA: {data['config_sha256'][:16]}")
        elif args.sw_cmd == "list":
            rows = op.get("/v1/admin/swarms")
            if args.as_json:
                print(json.dumps(rows, indent=2))
            else:
                _print_table(
                    ["SWARM_ID", "SHAPE", "STATUS", "REPLICAS", "SYNC_STEPS", "LIGHTHOUSE"],
                    [
                        [
                            r["id"],
                            r["shape"],
                            r["status"],
                            f"{r['active_replicas']}/{r['group_size']}",
                            str(r["sync_steps"]),
                            r["lighthouse_url"],
                        ]
                        for r in rows
                    ],
                )
        elif args.sw_cmd == "status":
            swarm = op.get(f"/v1/admin/swarms/{args.swarm_id}")
            jobs = op.get("/v1/admin/jobs", params={"swarm_id": args.swarm_id})
            if args.as_json:
                print(json.dumps({"swarm": swarm, "replicas": jobs}, indent=2))
            else:
                print(f"Swarm {swarm['id']} [{swarm['status']}] shape={swarm['shape']} lighthouse={swarm['lighthouse_url']}")
                _print_table(
                    ["REPLICA", "JOB_ID", "STATUS", "WORKER", "PINNED"],
                    [
                        [
                            str(j["replica_id"]),
                            j["id"],
                            j["status"],
                            j["assigned_worker_id"] or "-",
                            j["pinned_worker_id"] or "-",
                        ]
                        for j in sorted(jobs, key=lambda x: x["replica_id"] or 0)
                    ],
                )
        elif args.sw_cmd == "stop":
            data = op.post(f"/v1/admin/swarms/{args.swarm_id}/stop")
            print(json.dumps(data, indent=2) if args.as_json else f"Stopped swarm {data['id']}")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
