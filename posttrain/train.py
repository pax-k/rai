"""CLI: config-driven SFT / DPO training entrypoint (LoRA or full fine-tuning).

Usage:
    uv run python posttrain/train.py configs/posttrain/smoke.yaml --dry-run
    uv run --extra posttrain python posttrain/train.py configs/posttrain/<recipe>.yaml
"""

from __future__ import annotations

import argparse
import json

from rai.posttrain.config import load_recipe
from rai.posttrain.train import run_training


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run SFT or DPO training from a prepared recipe.")
    ap.add_argument("config", help="Path to post-training YAML recipe")
    ap.add_argument("--dry-run", action="store_true", help="Validate config, data, and print training plan without GPU")
    args = ap.parse_args(argv)

    recipe = load_recipe(args.config)
    manifest = run_training(recipe, config_path=args.config, dry_run=args.dry_run)
    printable = {k: v for k, v in manifest.items() if k != "run"}
    print(json.dumps(printable, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
