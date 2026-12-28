"""Run evaluation suites through lm-evaluation-harness, one setting for every model.

    uv run --extra eval python eval/run.py --model artifacts/models/proto-1b --suite english_base
    uv run --extra eval python eval/run.py --model HuggingFaceTB/SmolLM3-3B --kind instruct --suite english_base english_instruct

--model is a local Hugging Face-format checkpoint or a Hub id. Results go to
outputs/eval/<model>/<task>/, with outputs/eval/<model>/manifest.json (spec 002) written before any
task runs. Tasks marked `todo` in suites.yaml are skipped. A run with --limit is not for report (ADR 0003).
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

from rai.manifest import file_sha256, rel_path, run_record, write_manifest

SUITES = Path(__file__).with_name("suites.yaml")
SEED = 1234
TASKS_DIR = Path(__file__).with_name("tasks")


def plan(suites: list[str], kind: str) -> tuple[list[dict], list[str]]:
    cfg = yaml.safe_load(SUITES.read_text())["suites"]
    run, skipped = [], []
    for s in suites:
        for t in cfg[s]["tasks"]:
            if t["status"] != "ready":
                skipped.append(f"{t['name']} (todo)")
            elif t["applies_to"] not in ("both", kind):
                skipped.append(f"{t['name']} ({t['applies_to']} only)")
            else:
                run.append(t)
    return run, skipped


def command(task: dict, model: str, out: Path, batch_size: str, kind: str, limit: float | None = None) -> list[str]:
    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", "hf",
        "--model_args", f"pretrained={model},dtype=bfloat16",
        "--tasks", task["name"],
        "--num_fewshot", str(task.get("num_fewshot", 0)),
        "--batch_size", batch_size,
        "--output_path", str(out / task["name"]),
        "--seed", str(SEED),
    ]
    if TASKS_DIR.is_dir() and any(TASKS_DIR.rglob("*.yaml")):
        cmd += ["--include_path", str(TASKS_DIR)]
    if kind == "instruct":
        cmd += ["--apply_chat_template"]
    if task.get("unsafe_code"):
        cmd += ["--confirm_run_unsafe_code"]
    if limit is not None:
        cmd += ["--limit", f"{limit:g}"]
    return cmd


def eval_manifest(args, tasks: list[dict], skipped: list[str], argv: list[str] | None = None) -> dict:
    return {
        "model": args.model,
        "kind": args.kind,
        "suites": args.suite,
        "suites_file": {"path": rel_path(SUITES), "sha256": file_sha256(SUITES)},
        "tasks": [t["name"] for t in tasks],
        "skipped": skipped,
        "batch_size": args.batch_size,
        "limit": args.limit,
        "for_report": args.limit is None,
        "dry_run": args.dry_run,
        "run": run_record(seed=SEED, argv=argv),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--suite", nargs="+", default=["romanian", "english_base"])
    ap.add_argument("--kind", choices=["base", "instruct"], default="base")
    ap.add_argument("--batch-size", default="auto")
    ap.add_argument("--out", type=Path, default=Path("outputs/eval"))
    ap.add_argument("--limit", type=float, help="examples per task (or a fraction below 1), for quick checks only")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    args = ap.parse_args(argv)

    tasks, skipped = plan(args.suite, args.kind)
    out = args.out / args.model.strip("/").replace("/", "__")
    if skipped:
        print("skipping: " + ", ".join(skipped))
    write_manifest(out / "manifest.json",
                   eval_manifest(args, tasks, skipped, None if argv is None else [sys.argv[0], *argv]))
    for t in tasks:
        cmd = command(t, args.model, out, args.batch_size, args.kind, args.limit)
        print("$ " + shlex.join(cmd))
        if not args.dry_run:
            # HumanEval executes generated code; the `evaluate` code_eval metric refuses without this.
            env = {**os.environ, "HF_ALLOW_CODE_EVAL": "1"} if t.get("unsafe_code") else None
            subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
