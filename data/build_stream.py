"""Build the document stream every arm of an experiment trains on (roadmap S7, spec 003).

    uv run python data/build_stream.py configs/mix/exp2.yaml --out outputs/streams/exp2

Writes <out>/stream-NNNNN.parquet (id, source, pass, text in training order) and <out>/manifest.json.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
from pathlib import Path

import yaml

from rai.stream import StreamError, build_stream
from rai.tokenizer_sample import HeldoutError


def _default_workers() -> int:
    if "fork" in mp.get_all_start_methods():
        return min(8, os.cpu_count() or 1)
    return 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=None,
                    help="CPU workers for pass-0 held-out exclusion (default: min(8, cpus) with fork)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing --out")
    ap.add_argument(
        "--release",
        action="store_true",
        help="require every source to be licence-verified in config and docs/inventory/licences.yaml",
    )
    args = ap.parse_args(argv)
    if args.out.exists() and not args.overwrite:
        print(f"error: {args.out} exists; pass --overwrite to replace it", file=sys.stderr)
        return 1
    workers = _default_workers() if args.workers is None else args.workers
    cfg = yaml.safe_load(args.config.read_text())
    try:
        m = build_stream(cfg, args.out, cfg_path=args.config, workers=workers, release=args.release)
    except (StreamError, HeldoutError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for name, s in m["sources"].items():
        print(f"{name}: {s['docs']} docs, {s['reference_tokens']} reference tokens "
              f"({s['realised_share']:.4f}), {s['passes_used']} passes, {s['heldout_dropped']} held-out dropped")
    print(f"{m['reference_tokens']} reference tokens in {len(m['files'])} files -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
