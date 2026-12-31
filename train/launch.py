"""Generate a nanotron config + provenance manifest and launch `torchrun` (roadmap M3, spec 003).

    uv run python train/launch.py \
        --shape 150m \
        --shards outputs/shards/exp2/bpe-64k-ro70 \
        --seed 0 \
        --gpus 8 [--lr 1e-3] [--max-steps N] [--run-name NAME] \
        [--out-root outputs/runs/exp2] [--overwrite] [--allow-dirty] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

# Running `python train/launch.py` puts `train/` on sys.path[0], which shadows stdlib `tokenize`
# because `train/tokenize.py` sits alongside this script. Drop `train/` before importing third-party/rai.
_HERE = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _HERE]

import yaml

from rai.manifest import (
    ROOT,
    config_record,
    file_sha256,
    git_state,
    run_record,
    upstream_record,
    write_manifest,
)
from rai.model_shapes import SHAPES
from rai.train_config import (
    DEFAULT_LR,
    DEFAULT_LR_DECAY_STYLE,
    DEFAULT_MIN_DECAY_LR_RATIO,
    DEFAULT_Z_LOSS_COEFFICIENT,
    PROJECT_NAME,
    VALID_LR_DECAY_STYLES,
    nanotron_config,
)

PINNED_NANOTRON_COMMIT = "a1d47c7ef0f2442a25871e9d5aa4105313d1c37a"
DEFAULT_OUT_ROOT = Path("outputs/runs/exp2")


def default_project_name(out_root: Path) -> str:
    """Derive W&B/nanotron project name from `out_root.name` (e.g. `outputs/runs/exp3` -> `rai-exp3`)."""
    name = Path(out_root).name
    if not name:
        return PROJECT_NAME
    return name if name.startswith("rai-") else f"rai-{name}"


def format_lr(lr: float) -> str:
    """Format learning rate compactly for run directory names (e.g. 6e-4, 3.5e-4)."""
    mantissa, exp = f"{lr:.6e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exp)}"


def default_run_name(
    shape_name: str,
    tokenizer_name: str,
    seed: int,
    lr: float,
    *,
    lr_decay_style: str = DEFAULT_LR_DECAY_STYLE,
    min_decay_lr_ratio: float = DEFAULT_MIN_DECAY_LR_RATIO,
    exclude_embed_weight_decay: bool = False,
    z_loss_enabled: bool = False,
) -> str:
    name = f"{shape_name}-{tokenizer_name}-s{seed}"
    if lr != DEFAULT_LR:
        name += f"-lr{format_lr(lr)}"
    if lr_decay_style != DEFAULT_LR_DECAY_STYLE:
        name += f"-decay-{lr_decay_style}"
    if min_decay_lr_ratio != DEFAULT_MIN_DECAY_LR_RATIO:
        ratio_tag = f"{min_decay_lr_ratio:g}"
        name += f"-minlr{ratio_tag}"
    if exclude_embed_weight_decay:
        name += "-noembwd"
    if z_loss_enabled:
        name += "-zloss"
    return name


def probe_hardware() -> list[str] | None:
    """Query GPU name and memory via nvidia-smi, or return None if unavailable."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if res.returncode != 0:
        return None
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    return lines or None


def probe_nanotron_commit(nanotron_dir: Path) -> str:
    if (nanotron_dir / ".git").exists():
        try:
            res = subprocess.run(
                ["git", "-C", str(nanotron_dir), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            )
            commit = res.stdout.strip()
            if commit:
                return commit
        except (OSError, subprocess.CalledProcessError):
            pass
    return PINNED_NANOTRON_COMMIT


def probe_train_venv_packages(venv_dir: Path) -> list[str] | None:
    """Return sorted `pip freeze` lines from `train/.venv`, or None if absent."""
    venv_py = venv_dir / "bin" / "python"
    if not venv_py.is_file():
        return None
    for cmd in (
        [str(venv_py), "-m", "pip", "freeze"],
        ["uv", "pip", "freeze", "--python", str(venv_py)],
    ):
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        except OSError:
            continue
        if res.returncode == 0:
            return sorted(line.strip() for line in res.stdout.splitlines() if line.strip())
    return None


def _resolve_tokenizer_dir(raw_tokenizer_dir: str, root: Path = ROOT) -> Path:
    p = Path(raw_tokenizer_dir)
    return p if p.is_absolute() else (root / p)


def _run_torchrun(
    cmd: list[str],
    env: dict[str, str],
    log_path: Path,
    cwd: Path = ROOT,
) -> int:
    """Stream combined stdout+stderr to console and `log_path`; return exact exit code."""
    with open(log_path, "w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_file.write(line)
            log_file.flush()
        return proc.wait()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", required=True, choices=sorted(SHAPES), help="model shape name")
    ap.add_argument("--shards", type=Path, required=True, help="shard directory containing tokens.ds and manifest.json")
    ap.add_argument("--seed", type=int, required=True, help="random seed")
    ap.add_argument("--gpus", type=int, required=True, help="number of GPUs (DP replicas; prototype scope uses tp=1, pp=1)")
    ap.add_argument("--lr", type=float, default=DEFAULT_LR, help=f"peak learning rate (default: {DEFAULT_LR})")
    ap.add_argument(
        "--lr-decay-style",
        choices=VALID_LR_DECAY_STYLES,
        default=DEFAULT_LR_DECAY_STYLE,
        help=f"WSD decay curve (default: {DEFAULT_LR_DECAY_STYLE}; X9 ablates 1-sqrt)",
    )
    ap.add_argument(
        "--min-decay-lr-ratio",
        type=float,
        default=DEFAULT_MIN_DECAY_LR_RATIO,
        help=f"final decay LR as fraction of peak LR (default: {DEFAULT_MIN_DECAY_LR_RATIO}; X9 ablates 0.0)",
    )
    ap.add_argument(
        "--exclude-embed-wd",
        action="store_true",
        help="exclude token_embedding (and tied lm_head on tied shapes; untied 8B lm_head retains WD) from weight decay",
    )
    ap.add_argument(
        "--z-loss",
        action="store_true",
        help="enable output-logit z-loss regularization (U2 stability guard)",
    )
    ap.add_argument(
        "--z-loss-coef",
        type=float,
        default=DEFAULT_Z_LOSS_COEFFICIENT,
        help=f"z-loss coefficient when --z-loss is enabled (default: {DEFAULT_Z_LOSS_COEFFICIENT})",
    )
    ap.add_argument("--max-steps", type=int, default=None, help="override train_steps (smoke/dry-run)")
    ap.add_argument("--run-name", type=str, default=None, help="explicit run directory name under --out-root")
    ap.add_argument(
        "--project",
        type=str,
        default=None,
        help="W&B / nanotron project name (default: derived from --out-root basename, e.g. rai-exp2)",
    )
    ap.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help=f"parent directory for run folders (default: {DEFAULT_OUT_ROOT})",
    )
    ap.add_argument("--overwrite", action="store_true", help="allow writing into a non-empty run directory")
    ap.add_argument("--allow-dirty", action="store_true", help="allow launching with uncommitted git changes")
    ap.add_argument("--dry-run", action="store_true", help="write config.yaml and manifest.json without launching")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    gs = git_state(ROOT)
    if gs["dirty"] and not args.allow_dirty:
        print("error: working tree is dirty; commit changes or pass --allow-dirty", file=sys.stderr)
        return 1

    shard_manifest_path = args.shards / "manifest.json"
    if not shard_manifest_path.is_file():
        print(f"error: shard manifest not found: {shard_manifest_path}", file=sys.stderr)
        return 1
    shard_manifest = json.loads(shard_manifest_path.read_text(encoding="utf-8"))
    raw_tok_dir = shard_manifest.get("tokenizer_dir")
    if not raw_tok_dir:
        print(f"error: tokenizer_dir missing from {shard_manifest_path}", file=sys.stderr)
        return 1

    tokenizer_dir = _resolve_tokenizer_dir(raw_tok_dir, ROOT)
    tokenizer_name = Path(raw_tok_dir).name

    run_name = args.run_name or default_run_name(
        args.shape,
        tokenizer_name,
        args.seed,
        args.lr,
        lr_decay_style=args.lr_decay_style,
        min_decay_lr_ratio=args.min_decay_lr_ratio,
        exclude_embed_weight_decay=args.exclude_embed_wd,
        z_loss_enabled=args.z_loss,
    )
    run_dir = args.out_root / run_name
    if run_dir.is_file():
        print(f"error: {run_dir} exists and is a file", file=sys.stderr)
        return 1
    if run_dir.exists() and any(run_dir.iterdir()) and not args.overwrite:
        print(f"error: {run_dir} is non-empty; pass --overwrite to reuse it", file=sys.stderr)
        return 1

    shape = SHAPES[args.shape]
    project = args.project if args.project is not None else default_project_name(args.out_root)
    try:
        cfg = nanotron_config(
            shape=shape,
            shard_dir=args.shards,
            tokenizer_dir=tokenizer_dir,
            run_dir=run_dir,
            seed=args.seed,
            n_gpus=args.gpus,
            lr=args.lr,
            max_steps=args.max_steps,
            project=project,
            lr_decay_style=args.lr_decay_style,
            min_decay_lr_ratio=args.min_decay_lr_ratio,
            exclude_embed_weight_decay=args.exclude_embed_wd,
            z_loss_enabled=args.z_loss,
            z_loss_coefficient=args.z_loss_coef,
        )
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    wandb_mode = "online" if os.environ.get("WANDB_API_KEY") else "offline"
    cfg_rec = config_record(config_path)

    tok_sha256 = shard_manifest.get("tokenizer_sha256")
    if tok_sha256 is None and (tokenizer_dir / "tokenizer.json").is_file():
        tok_sha256 = file_sha256(tokenizer_dir / "tokenizer.json")

    patch_path = ROOT / "train" / "nanotron-qk-norm.patch"
    req_path = ROOT / "train" / "requirements.txt"
    nanotron_dir = ROOT / "train" / ".nanotron"
    train_venv = ROOT / "train" / ".venv"

    manifest = {
        "run": run_record(config=cfg_rec, seed=args.seed, argv=argv),
        "shape": args.shape,
        "shape_spec": asdict(shape),
        "shards": upstream_record(shard_manifest_path),
        "tokenizer_dir": raw_tok_dir,
        "tokenizer_sha256": tok_sha256,
        "config": cfg_rec,
        "hardware": probe_hardware(),
        "tracker": {
            "wandb_project": cfg["general"]["project"],
            "wandb_run": cfg["general"]["run"],
            "mode": wandb_mode,
        },
        "allow_dirty": bool(args.allow_dirty),
        "nanotron_commit": probe_nanotron_commit(nanotron_dir),
        "nanotron_patch_sha256": file_sha256(patch_path) if patch_path.is_file() else None,
        "train_requirements_sha256": file_sha256(req_path) if req_path.is_file() else None,
        "train_venv_packages": probe_train_venv_packages(train_venv),
    }
    write_manifest(run_dir / "manifest.json", manifest)

    if args.dry_run:
        print(
            f"dry-run: {run_dir} "
            f"(shape={args.shape}, vocab={cfg['model']['model_config']['vocab_size']}, "
            f"steps={cfg['tokens']['train_steps']}, lr={args.lr}, gpus={args.gpus})"
        )
        return 0

    torchrun = train_venv / "bin" / "torchrun"
    run_train = nanotron_dir / "run_train.py"
    if not torchrun.is_file():
        print(f"error: {torchrun} not found; run `bash train/setup_gpu.sh` first", file=sys.stderr)
        return 1
    if not run_train.is_file():
        print(f"error: {run_train} not found; run `bash train/setup_gpu.sh` first", file=sys.stderr)
        return 1

    env = os.environ.copy()
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    env["WANDB_DIR"] = str(run_dir.resolve())
    if wandb_mode == "offline":
        env["WANDB_MODE"] = "offline"

    cmd = [
        str(torchrun),
        f"--nproc_per_node={args.gpus}",
        str(run_train),
        "--config-file",
        str(config_path.resolve()),
    ]
    return _run_torchrun(cmd, env=env, log_path=run_dir / "train.log", cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
