"""CLI: end-to-end post-training pipeline orchestrator (generate -> judge -> prepare -> train).

Runs any configured subset of stages in order from one unified YAML recipe. Stages that have
no config block (`generate:` or `judge:`) are cleanly skipped unless explicitly requested.

Usage:
    uv run python posttrain/pipeline.py configs/posttrain/smoke.yaml --dry-run
    uv run python posttrain/pipeline.py configs/posttrain/<recipe>.yaml --stages prepare train
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rai.manifest import config_record, run_record, write_manifest
from rai.posttrain.config import load_recipe
from rai.posttrain.generate import generate_dpo_candidates, generate_sft_from_seeds
from rai.posttrain.judge import build_dpo_pairs, filter_sft_records
from rai.posttrain.prepare import prepare_dataset
from rai.posttrain.train import run_training

ALL_STAGES = ("generate", "judge", "prepare", "train")


def run_pipeline(
    config_path: str | Path,
    *,
    stages: list[str] | None = None,
    strict_release: bool | None = None,
    dry_run: bool = False,
) -> dict:
    """Execute requested stages for a post-training recipe and write a top-level pipeline manifest."""
    recipe = load_recipe(config_path)
    selected = list(stages) if stages else list(ALL_STAGES)
    explicit = stages is not None

    results: dict = {
        "stage": "posttrain_pipeline",
        "name": recipe["name"],
        "method": recipe["method"],
        "stages_requested": selected,
        "stages_executed": [],
        "outputs": {},
    }

    gen_dir = Path(recipe["output_dir"]) / "generated"

    for stage in selected:
        if stage == "generate":
            gen_cfg = recipe.get("generate")
            if not gen_cfg:
                if explicit:
                    raise ValueError("stage 'generate' requested but recipe has no `generate:` block")
                continue
            mode = str(gen_cfg.get("mode", "sft_from_seeds" if recipe["method"] == "sft" else "dpo_candidates"))
            default_name = "generated_sft.jsonl" if mode == "sft_from_seeds" else "dpo_candidates.jsonl"
            out_path = Path(gen_cfg.get("output") or (gen_dir / default_name))
            if dry_run:
                results["outputs"]["generate"] = {
                    "mode": mode,
                    "dry_run": True,
                    "skipped": True,
                    "output": str(out_path),
                }
                results["stages_executed"].append("generate")
                continue
            if mode == "sft_from_seeds":
                res = generate_sft_from_seeds(gen_cfg, out_path, seed=int(recipe["seed"]))
            elif mode == "dpo_candidates":
                res = generate_dpo_candidates(gen_cfg, out_path)
            else:
                raise ValueError(f"unsupported generate.mode: {mode!r}")
            results["outputs"]["generate"] = res
            results["stages_executed"].append("generate")

        elif stage == "judge":
            judge_cfg = recipe.get("judge")
            if not judge_cfg:
                if explicit:
                    raise ValueError("stage 'judge' requested but recipe has no `judge:` block")
                continue
            mode = str(judge_cfg.get("mode", "filter_sft" if recipe["method"] == "sft" else "build_dpo_pairs"))
            if dry_run:
                results["outputs"]["judge"] = {
                    "mode": mode,
                    "dry_run": True,
                    "skipped": True,
                }
                results["stages_executed"].append("judge")
                continue
            if mode == "filter_sft":
                in_path = Path(judge_cfg.get("input") or (gen_dir / "generated_sft.jsonl"))
                out_path = Path(judge_cfg.get("output") or (gen_dir / "judged_sft.jsonl"))
                res = filter_sft_records(in_path, out_path, judge_cfg)
            elif mode == "build_dpo_pairs":
                in_path = Path(judge_cfg.get("input") or (gen_dir / "dpo_candidates.jsonl"))
                out_path = Path(judge_cfg.get("output") or (gen_dir / "dpo_pairs.jsonl"))
                res = build_dpo_pairs(in_path, out_path, judge_cfg)
            else:
                raise ValueError(f"unsupported judge.mode: {mode!r}")
            results["outputs"]["judge"] = res
            results["stages_executed"].append("judge")

        elif stage == "prepare":
            res = prepare_dataset(recipe, config_path=config_path, strict_release=strict_release)
            results["outputs"]["prepare"] = {k: v for k, v in res.items() if k != "run"}
            results["stages_executed"].append("prepare")

        elif stage == "train":
            res = run_training(recipe, config_path=config_path, dry_run=dry_run)
            results["outputs"]["train"] = {k: v for k, v in res.items() if k != "run"}
            results["stages_executed"].append("train")

        else:
            raise ValueError(f"unknown stage {stage!r}; expected one of {ALL_STAGES}")

    manifest = {
        **results,
        "run": run_record(config=config_record(config_path), seed=int(recipe["seed"])),
    }
    write_manifest(Path(recipe["output_dir"]) / "pipeline_manifest.json", manifest)
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the Rai post-training pipeline end to end.")
    ap.add_argument("config", help="Path to post-training YAML recipe")
    ap.add_argument("--stages", nargs="+", choices=ALL_STAGES, default=None, help="Subset of stages to run")
    ap.add_argument("--strict-release", action="store_true", default=None, help="Fail on unverified sources")
    ap.add_argument("--dry-run", action="store_true", help="Run train stage in offline dry-run validation mode")
    args = ap.parse_args(argv)

    res = run_pipeline(args.config, stages=args.stages, strict_release=args.strict_release, dry_run=args.dry_run)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
