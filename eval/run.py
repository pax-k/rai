"""Run evaluation suites through lm-evaluation-harness and repo runners, one setting for every model.

    uv run --extra eval python eval/run.py --model artifacts/models/proto-1b --suite english_base
    uv run --extra eval python eval/run.py --model HuggingFaceTB/SmolLM3-3B --kind instruct --suite english_base english_instruct

--model is a local Hugging Face-format checkpoint or a Hub id. Results go to
outputs/eval/<mangled_model>/<task>/ (where <mangled_model> replaces "/" with "__"), with
outputs/eval/<mangled_model>/manifest.json (spec 002) written before any task runs. Tasks with
`runner: rai_bpb` dispatch to `eval/bpb.py` writing `scores.json` and `manifest.json` under the same
task output directory; other ready tasks run via `lm_eval` with `--log_samples`. Tasks marked `todo`
in suites.yaml are skipped. A run with --limit is not for report (ADR 0003).
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

from rai.manifest import file_sha256, files_record, rel_path, run_record, write_manifest

SUITES = Path(__file__).with_name("suites.yaml")
SEED = 1234
TASKS_DIR = Path(__file__).with_name("tasks")


def _format_limit(limit: float) -> str:
    """Format an integer count as an int string and a fraction < 1 cleanly."""
    return str(int(limit)) if limit >= 1 and float(limit).is_integer() else f"{limit:g}"


def model_revision(model: str, timeout: float = 10.0) -> dict:
    """Revision record for a local checkpoint directory or a Hub model ID (spec 002 / E1)."""
    p = Path(model)
    if p.is_dir():
        files: list[Path] = []
        cfg = p / "config.json"
        if cfg.is_file():
            files.append(cfg)
        files.extend(sorted(p.glob("*.safetensors")))
        return {"path": rel_path(p), "files": files_record(files)}
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(model, timeout=timeout)
        return {"sha": info.sha, "error": None}
    except Exception as e:  # noqa: BLE001 - provenance must never fail the run (FR-006)
        return {"sha": None, "error": f"{type(e).__name__}: {e}"[:300]}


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
    task_out = out / task["name"]
    if task.get("runner") == "rai_bpb":
        cmd = [
            sys.executable,
            "eval/bpb.py",
            "--model",
            model,
            "--out",
            str(task_out),
        ]
        if limit is not None:
            cmd += ["--limit", _format_limit(limit)]
        return cmd

    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", "hf",
        "--model_args", f"pretrained={model},dtype=bfloat16",
        "--tasks", task["name"],
        "--num_fewshot", str(task.get("num_fewshot", 0)),
        "--batch_size", batch_size,
        "--output_path", str(task_out),
        "--seed", str(SEED),
        "--log_samples",
    ]
    if TASKS_DIR.is_dir() and any(TASKS_DIR.rglob("*.yaml")):
        cmd += ["--include_path", str(TASKS_DIR)]
    if kind == "instruct":
        cmd += ["--apply_chat_template"]
    if task.get("unsafe_code"):
        cmd += ["--confirm_run_unsafe_code"]
    if limit is not None:
        cmd += ["--limit", _format_limit(limit)]
    return cmd


def eval_manifest(args, tasks: list[dict], skipped: list[str], argv: list[str] | None = None) -> dict:
    return {
        "model": args.model,
        "model_revision": model_revision(args.model),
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
