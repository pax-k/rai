"""Render April Gate comparison table from per-item score JSON files (roadmap E9, ADR 0006)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from rai.gate_stats import paired_bootstrap_gate, render_gate_table
from rai.manifest import file_sha256, rel_path, run_record, write_manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True, help="JSON with target_params and tasks:{name:{ours,ref_small,ref_large}}")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for gate_table.md, gate_table.json, manifest.json")
    ap.add_argument("--resamples", type=int, default=10_000)
    args = ap.parse_args(argv)

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    target_params = float(payload["target_params"])
    scale = str(payload.get("scale", "pct"))
    results = []
    json_out = {"target_params": target_params, "scale": scale, "tasks": {}}
    for task_name, scores in sorted(payload["tasks"].items()):
        res = paired_bootstrap_gate(
            scores["ours"],
            scores["ref_small"],
            scores["ref_large"],
            target_params=target_params,
            n_resamples=args.resamples,
            scale=scale,
        )
        results.append((task_name, res))
        json_out["tasks"][task_name] = asdict(res)

    args.out.mkdir(parents=True, exist_ok=True)
    md = render_gate_table(results)
    (args.out / "gate_table.md").write_text(md, encoding="utf-8")
    (args.out / "gate_table.json").write_text(json.dumps(json_out, indent=2) + "\n", encoding="utf-8")
    write_manifest(
        args.out / "manifest.json",
        {
            "input": {"path": rel_path(args.input), "sha256": file_sha256(args.input)},
            "scale": scale,
            "resamples": args.resamples,
            "run": run_record(),
        },
    )
    print(md)


if __name__ == "__main__":
    main()
