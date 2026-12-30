"""Training-mix configs: validation and per-source token budgets."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import yaml

TOL = 1e-6


@dataclass
class Budget:
    stage: str
    source: str
    share: float
    tokens: float


def load_mix(path: str | Path, *, release: bool = False) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    validate(cfg, release=release)
    return cfg


def _finite(v) -> bool:
    """A real number that is not NaN or infinite; huge YAML integers and non-numbers are not."""
    try:
        return math.isfinite(v)
    except (TypeError, OverflowError):
        return False


def validate(cfg: dict, *, release: bool = False) -> None:
    sources = cfg.get("sources") or {}
    errors = []
    for name, src in sources.items():
        if not src.get("licence"):
            errors.append(f"source {name}: no licence recorded")
        if not (src.get("path") or src.get("hub")):
            errors.append(f"source {name}: needs a path or a hub id")
        if release and not src.get("verified", False):
            errors.append(f"source {name}: licence not verified (required under --release)")

    def check_shares(label: str, shares: dict) -> None:
        unknown = set(shares) - set(sources)
        if unknown:
            errors.append(f"{label}: unknown sources {sorted(unknown)}")
        if not all(_finite(v) for v in shares.values()):
            errors.append(f"{label}: share is not a finite number")
            return  # NaN compares False with everything, so the checks below would pass
        if any(v < 0 for v in shares.values()):
            errors.append(f"{label}: negative share")
        if abs(sum(shares.values()) - 1) > TOL:
            errors.append(f"{label}: shares sum to {sum(shares.values()):.4f}, not 1")

    stages = cfg.get("stages") or {}
    for name, st in stages.items():
        check_shares(f"stage {name}", st.get("shares", {}))
    fractions = {name: st.get("fraction_of_tokens", 0) for name, st in stages.items()}
    bad = sorted(name for name, f in fractions.items() if not _finite(f) or f < 0)
    if bad:
        errors.append(f"stages {bad}: fraction_of_tokens must be a finite number, at least 0")
    elif stages and abs(sum(fractions.values()) - 1) > TOL:
        errors.append("stage fraction_of_tokens must sum to 1")
    if "tokenizer_sample" in cfg:
        check_shares("tokenizer_sample", cfg["tokenizer_sample"].get("shares", {}))
    if errors:
        raise ValueError("invalid mix config:\n  " + "\n  ".join(errors))


def budgets(cfg: dict) -> list[Budget]:
    total = float(cfg["total_tokens"])
    out = []
    for stage, st in cfg["stages"].items():
        stage_tokens = total * st["fraction_of_tokens"]
        for src, share in st["shares"].items():
            out.append(Budget(stage, src, share, stage_tokens * share))
    return out


def romanian_share(shares: dict) -> float:
    return sum(v for k, v in shares.items() if k.startswith("ro_"))
