"""Generate a TorchTitan (+ TorchFT DiLoCo) TOML config + provenance manifest and launch `torchrun` (ADR 0010).

Usage (dry-run offline):
    uv run python compute/torchtitan_launch.py \
        --shape 150m \
        --shards outputs/shards/exp2/bpe-96k-ro70 \
        --tokenizer tokenizer/frozen/bpe-96k-ro70 \
        --run-dir outputs/runs/torchtitan-150m \
        --diloco --lighthouse http://127.0.0.1:29510 \
        --replica-id 0 --group-size 2 --min-replica-size 1 --sync-steps 50 \
        --gpus 1 --anchor --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from rai.compute.torchtitan import (
    ALL_SHAPES,
    build_torchrun_command,
    build_torchtitan_config,
    render_torchtitan_toml,
)
from rai.manifest import git_state, write_manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rai TorchTitan + TorchFT DiLoCo launcher")
    ap.add_argument("--shape", required=True, choices=sorted(ALL_SHAPES))
    ap.add_argument("--shards", type=Path, required=True, help="Directory with tokens.ds + manifest.json")
    ap.add_argument("--tokenizer", type=Path, required=True, help="Frozen tokenizer directory")
    ap.add_argument("--run-dir", type=Path, required=True, help="Output directory for config.toml and checkpoints")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--local-batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vocab-size", type=int, default=None, help="Auto-read from shard manifest if omitted")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--no-activation-checkpointing", action="store_true")
    ap.add_argument("--toml-overrides", default=None, help="Optional JSON dict of TorchTitan TOML overrides")
    ap.add_argument("--diloco", action="store_true", help="Enable TorchFT DiLoCo semi-synchronous training")
    ap.add_argument("--lighthouse", default=os.environ.get("TORCHFT_LIGHTHOUSE", ""))
    ap.add_argument("--replica-id", type=int, default=0)
    ap.add_argument("--group-size", type=int, default=1)
    ap.add_argument("--min-replica-size", type=int, default=1)
    ap.add_argument("--sync-steps", type=int, default=100)
    ap.add_argument("--process-group", choices=["gloo", "nccl"], default="gloo")
    ap.add_argument("--gloo-ifname", default=os.environ.get("GLOO_SOCKET_IFNAME", "tailscale0"))
    ap.add_argument("--anchor", action="store_true", help="Enable checkpointing on this replica (Replica 0)")
    ap.add_argument("--dry-run", action="store_true", help="Write config.toml and manifest.json without launching")
    args = ap.parse_args(argv)

    vocab_size = args.vocab_size
    if vocab_size is None:
        manifest_path = args.shards / "manifest.json"
        if manifest_path.is_file():
            shard_meta = json.loads(manifest_path.read_text(encoding="utf-8"))
            vocab_size = int(shard_meta["vocab_size"])
        else:
            vocab_size = 96_000

    extra_overrides = json.loads(args.toml_overrides) if args.toml_overrides else None

    cfg = build_torchtitan_config(
        shape_name=args.shape,
        run_name=args.run_dir.name,
        dump_folder=args.run_dir,
        tokenizer_path=args.tokenizer,
        dataset_path=args.shards,
        steps=args.steps,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        local_batch_size=args.local_batch_size,
        grad_accum=args.grad_accum,
        seq_len=args.seq_len,
        seed=args.seed,
        vocab_size=vocab_size,
        activation_checkpointing=not args.no_activation_checkpointing,
        diloco=args.diloco,
        group_size=args.group_size,
        min_replica_size=args.min_replica_size,
        replica_id=args.replica_id,
        sync_steps=args.sync_steps,
        process_group=args.process_group,
        enable_checkpoint=args.anchor or not args.diloco,
        extra_overrides=extra_overrides,
    )
    toml_text, toml_sha = render_torchtitan_toml(cfg)

    args.run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = args.run_dir / "config.toml"
    cfg_path.write_text(toml_text, encoding="utf-8")

    argv_cmd, extra_env = build_torchrun_command(
        config_path=cfg_path,
        n_gpus=args.gpus,
        diloco=args.diloco,
        lighthouse_url=args.lighthouse if args.diloco else None,
        replica_id=args.replica_id if args.diloco else None,
        vocab_size=vocab_size,
        gloo_ifname=args.gloo_ifname,
    )

    provenance = {
        "framework": "torchtitan+torchft" if args.diloco else "torchtitan",
        "shape": args.shape,
        "vocab_size": vocab_size,
        "seed": args.seed,
        "config_path": str(cfg_path),
        "config_sha256": toml_sha,
        "diloco": args.diloco,
        "replica_id": args.replica_id if args.diloco else None,
        "group_size": args.group_size if args.diloco else 1,
        "is_anchor": bool(args.anchor or not args.diloco),
        "command": argv_cmd,
        "git": git_state(),
    }
    write_manifest(args.run_dir / "manifest.json", provenance)

    if args.dry_run:
        print(f"wrote {cfg_path} (sha256={toml_sha[:16]})")
        print("env:", " ".join(f"{k}={v}" for k, v in sorted(extra_env.items())))
        print("cmd:", " ".join(argv_cmd))
        return 0

    env = {**os.environ, **extra_env}
    env["PYTHONPATH"] = f"{Path(__file__).resolve().parents[1]}:{env.get('PYTHONPATH', '')}".rstrip(":")
    return subprocess.run(argv_cmd, env=env, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
