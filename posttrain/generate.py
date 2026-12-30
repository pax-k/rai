"""CLI: resumable OpenAI-compatible synthetic SFT or DPO candidate generation.

Reads the `generate:` section of a post-training YAML recipe. Works against any local or remote
OpenAI-compatible `/v1/chat/completions` endpoint.

Usage:
    uv run python posttrain/generate.py configs/posttrain/<recipe>.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rai.manifest import config_record, run_record, write_manifest
from rai.posttrain.config import load_recipe
from rai.posttrain.generate import generate_dpo_candidates, generate_sft_from_seeds


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run OpenAI-compatible synthetic data generation from a recipe YAML.")
    ap.add_argument("config", help="Path to post-training YAML recipe")
    ap.add_argument("--out", default=None, help="Override output JSONL path")
    args = ap.parse_args(argv)

    recipe = load_recipe(args.config)
    gen_cfg = recipe.get("generate")
    if not gen_cfg:
        raise SystemExit("recipe has no `generate:` section")

    mode = str(gen_cfg.get("mode", "sft_from_seeds" if recipe["method"] == "sft" else "dpo_candidates"))
    default_name = "generated_sft.jsonl" if mode == "sft_from_seeds" else "dpo_candidates.jsonl"
    out_path = Path(args.out or gen_cfg.get("output") or (Path(recipe["output_dir"]) / "generated" / default_name))

    if mode == "sft_from_seeds":
        stats = generate_sft_from_seeds(gen_cfg, out_path, seed=int(recipe["seed"]))
    elif mode == "dpo_candidates":
        stats = generate_dpo_candidates(gen_cfg, out_path)
    else:
        raise SystemExit(f"unsupported generate.mode: {mode!r}")

    write_manifest(
        out_path.with_suffix(".manifest.json"),
        {
            "stage": "posttrain_generate",
            "name": recipe["name"],
            "mode": mode,
            "stats": stats,
            "run": run_record(config=config_record(args.config), seed=int(recipe["seed"])),
        },
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
