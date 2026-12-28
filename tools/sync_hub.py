"""Sync working directories with Rai's private Hugging Face Hub bucket (ADR 0007).

Usage:
    uv run python tools/sync_hub.py push outputs/exp2 exp2 --dry-run
    uv run python tools/sync_hub.py pull exp2/shards corpora/shards
    uv run python tools/sync_hub.py ls exp2
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from rai.hub import DEFAULT_HUB_CONFIG, build_bucket_uri, hf_cli_executable, load_hub_config


def build_sync_command(
    *,
    action: str,
    cfg: dict,
    bucket: str,
    local_dir: str | None = None,
    remote_prefix: str = "",
    dry_run: bool = False,
    delete: bool = False,
    excludes: list[str] | None = None,
) -> list[str]:
    """Build the underlying `hf` CLI command for push, pull, or ls."""
    hf = hf_cli_executable()
    uri = build_bucket_uri(cfg, bucket_name=bucket, remote_prefix=remote_prefix)
    if action == "ls":
        return [*hf, "buckets", "ls", uri]
    if not local_dir:
        raise ValueError(f"action {action!r} requires a local directory")
    src, dst = (local_dir, uri) if action == "push" else (uri, local_dir)
    cmd = [*hf, "sync", src, dst]
    if dry_run:
        cmd.append("--dry-run")
    if delete:
        cmd.append("--delete")
    for pat in excludes or []:
        cmd.extend(["--exclude", pat])
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync working artifacts with Rai's private HF bucket.")
    parser.add_argument("--config", type=Path, default=DEFAULT_HUB_CONFIG, help="Path to hub.yaml")
    parser.add_argument("--bucket", default="runs", help="Bucket key in hub.yaml (default: runs)")

    sub = parser.add_subparsers(dest="action", required=True)

    p_push = sub.add_parser("push", help="Sync a local folder up to the private bucket")
    p_push.add_argument("local_dir", help="Local directory to upload")
    p_push.add_argument("remote_prefix", nargs="?", default="", help="Prefix inside the bucket")
    p_push.add_argument("--dry-run", action="store_true", help="Print sync plan without uploading")
    p_push.add_argument("--delete", action="store_true", help="Delete remote files missing locally")
    p_push.add_argument("--exclude", action="append", default=[], help="Glob pattern to exclude (repeatable)")

    p_pull = sub.add_parser("pull", help="Sync a prefix from the private bucket to a local folder")
    p_pull.add_argument("remote_prefix", help="Prefix inside the bucket")
    p_pull.add_argument("local_dir", help="Local destination directory")
    p_pull.add_argument("--dry-run", action="store_true", help="Print sync plan without downloading")
    p_pull.add_argument("--delete", action="store_true", help="Delete local files missing remotely")
    p_pull.add_argument("--exclude", action="append", default=[], help="Glob pattern to exclude (repeatable)")

    p_ls = sub.add_parser("ls", help="List files inside the private bucket")
    p_ls.add_argument("remote_prefix", nargs="?", default="", help="Optional prefix inside the bucket")

    args = parser.parse_args(argv)
    cfg = load_hub_config(args.config)

    if args.action == "push" and not Path(args.local_dir).exists():
        print(f"error: local path does not exist: {args.local_dir}", file=sys.stderr)
        return 2

    cmd = build_sync_command(
        action=args.action,
        cfg=cfg,
        bucket=args.bucket,
        local_dir=getattr(args, "local_dir", None),
        remote_prefix=getattr(args, "remote_prefix", ""),
        dry_run=getattr(args, "dry_run", False),
        delete=getattr(args, "delete", False),
        excludes=getattr(args, "exclude", None),
    )
    print("+", " ".join(cmd), file=sys.stderr)
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
