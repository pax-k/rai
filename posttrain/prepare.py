"""CLI: run the mandatory hygiene, licence, dedup, decontamination, length, and split gate.

Usage:
    uv run python posttrain/prepare.py configs/posttrain/smoke.yaml
    uv run python posttrain/prepare.py configs/posttrain/<recipe>.yaml --strict-release
"""

from __future__ import annotations

import argparse
import json

from rai.posttrain.config import load_recipe
from rai.posttrain.prepare import prepare_dataset


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare and validate SFT/DPO datasets from a recipe YAML.")
    ap.add_argument("config", help="Path to post-training YAML recipe")
    ap.add_argument(
        "--strict-release",
        action="store_true",
        default=None,
        help="Fail if any source has verified: false",
    )
    args = ap.parse_args(argv)

    recipe = load_recipe(args.config)
    summary = prepare_dataset(recipe, config_path=args.config, strict_release=args.strict_release)
    printable = {k: v for k, v in summary.items() if k != "run"}
    print(json.dumps(printable, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
