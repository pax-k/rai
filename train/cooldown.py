"""Generate a WSD cooldown branch config or fit a scaling curve over decayed checkpoints (roadmap M5)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

# Running `python train/cooldown.py` puts `train/` on sys.path[0], which shadows stdlib `tokenize`
# because `train/tokenize.py` sits alongside this script. Drop `train/` before importing third-party/rai.
_HERE = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _HERE]

from rai.manifest import run_record, write_manifest
from rai.scaling import ScalingPoint, fit_scaling_curve, plan_cooldown_branch
from rai.train_config import VALID_LR_DECAY_STYLES


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Emit a cooldown branch spec JSON from a stable checkpoint step")
    p_plan.add_argument("--parent-step", type=int, required=True)
    p_plan.add_argument("--decay-fraction", type=float, default=0.15)
    p_plan.add_argument("--anneal-shards", default=None)
    p_plan.add_argument("--lr-decay-style", choices=VALID_LR_DECAY_STYLES, default="1-sqrt")
    p_plan.add_argument("--min-decay-lr-ratio", type=float, default=0.0)
    p_plan.add_argument("--out", type=Path, required=True)

    p_fit = sub.add_parser("fit", help="Fit power-law BPB scaling curve on decayed checkpoints JSON")
    p_fit.add_argument("--points", type=Path, required=True)
    p_fit.add_argument("--c0", type=float, default=0.0, help="irreducible BPB asymptote c0 (default: 0.0)")
    p_fit.add_argument("--predict-flop", type=float, action="append", default=[])
    p_fit.add_argument("--out", type=Path, required=True)

    args = ap.parse_args(argv)
    if args.cmd == "plan":
        spec = plan_cooldown_branch(
            args.parent_step,
            args.decay_fraction,
            anneal_shards=args.anneal_shards,
            lr_decay_style=args.lr_decay_style,
            min_decay_lr_ratio=args.min_decay_lr_ratio,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(asdict(spec), indent=2) + "\n", encoding="utf-8")
        write_manifest(
            args.out.with_suffix(".manifest.json"),
            {"spec": asdict(spec), "out": str(args.out), "run": run_record(argv=argv)},
        )
        print(f"wrote {args.out} (parent={spec.parent_step}, decay={spec.decay_steps}, total={spec.total_steps})")
    else:
        raw = json.loads(args.points.read_text(encoding="utf-8"))
        pts = [ScalingPoint(**r) for r in raw]
        fit = fit_scaling_curve(pts, c0=args.c0)
        result = {
            "fit": asdict(fit),
            "predictions": {f"{f:.3e}": fit.predict(f) for f in args.predict_flop},
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        write_manifest(
            args.out.with_suffix(".manifest.json"),
            {"points": str(args.points), "c0": args.c0, "run": run_record(argv=argv)},
        )
        print(f"wrote {args.out} (alpha={fit.alpha:.4f}, R2={fit.r_squared:.4f})")


if __name__ == "__main__":
    main()
