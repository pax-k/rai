"""CLI: deterministic quality filter, optional LLM judge, and DPO preference pair builder.

Reads the `judge:` section of a post-training YAML recipe.

Usage:
    uv run python posttrain/judge.py configs/posttrain/<recipe>.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rai.manifest import config_record, run_record, write_manifest
from rai.posttrain.config import load_recipe
from rai.posttrain.judge import build_dpo_pairs, filter_sft_records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Filter SFT data or build DPO pairs using deterministic + judge rules.")
    ap.add_argument("config", help="Path to post-training YAML recipe")
    ap.add_argument("--input", default=None, help="Override input JSONL path")
    ap.add_argument("--out", default=None, help="Override output JSONL path")
    args = ap.parse_args(argv)

    recipe = load_recipe(args.config)
    judge_cfg = recipe.get("judge") or {}
    mode = str(judge_cfg.get("mode", "filter_sft" if recipe["method"] == "sft" else "build_dpo_pairs"))

    gen_dir = Path(recipe["output_dir"]) / "generated"
    if mode == "filter_sft":
        in_path = Path(args.input or judge_cfg.get("input") or (gen_dir / "generated_sft.jsonl"))
        out_path = Path(args.out or judge_cfg.get("output") or (gen_dir / "judged_sft.jsonl"))
        stats = filter_sft_records(in_path, out_path, judge_cfg)
    elif mode == "build_dpo_pairs":
        in_path = Path(args.input or judge_cfg.get("input") or (gen_dir / "dpo_candidates.jsonl"))
        out_path = Path(args.out or judge_cfg.get("output") or (gen_dir / "dpo_pairs.jsonl"))
        stats = build_dpo_pairs(in_path, out_path, judge_cfg)
    else:
        raise SystemExit(f"unsupported judge.mode: {mode!r}")

    write_manifest(
        out_path.with_suffix(".manifest.json"),
        {
            "stage": "posttrain_judge",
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
