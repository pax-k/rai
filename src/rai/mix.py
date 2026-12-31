"""Training-mix configs: validation and per-source token budgets."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import yaml

TOL = 1e-6
DEFAULT_LICENCES_PATH = Path(__file__).resolve().parents[2] / "docs/inventory/licences.yaml"


def load_licence_register(path: str | Path | None = None) -> dict[str, dict]:
    """Load source entries from docs/inventory/licences.yaml (empty dict if file is absent)."""
    p = Path(path) if path is not None else DEFAULT_LICENCES_PATH
    if not p.is_file():
        return {}
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    sources = data.get("sources")
    return sources if isinstance(sources, dict) else {}


@dataclass
class Budget:
    stage: str
    source: str
    share: float
    tokens: float


def load_mix(path: str | Path, *, release: bool = False, licences_path: str | Path | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    validate(cfg, release=release, licences_path=licences_path)
    return cfg


def _finite(v) -> bool:
    """A real number that is not NaN or infinite; huge YAML integers and non-numbers are not."""
    try:
        return math.isfinite(v)
    except (TypeError, OverflowError):
        return False


def validate(cfg: dict, *, release: bool = False, licences_path: str | Path | None = None) -> None:
    sources = cfg.get("sources") or {}
    register = load_licence_register(licences_path)
    register_by_dataset = {
        str(entry["dataset"]): (rname, entry)
        for rname, entry in register.items()
        if isinstance(entry, dict) and entry.get("dataset")
    }
    errors = []
    for name, src in sources.items():
        if not src.get("licence"):
            errors.append(f"source {name}: no licence recorded")
        if not (src.get("path") or src.get("hub")):
            errors.append(f"source {name}: needs a path or a hub id")
        reg_entry = register.get(name)
        if reg_entry is None and src.get("hub") in register_by_dataset:
            _, reg_entry = register_by_dataset[src["hub"]]
        if reg_entry is not None:
            if src.get("verified", False) and not reg_entry.get("verified", False):
                errors.append(
                    f"source {name}: marked verified=true in mix config but verified=false in licence register"
                )
            if src.get("hub") and reg_entry.get("dataset") and src["hub"] != reg_entry["dataset"]:
                errors.append(
                    f"source {name}: hub {src['hub']!r} disagrees with licence register dataset {reg_entry['dataset']!r}"
                )
        if release:
            if not src.get("verified", False):
                errors.append(f"source {name}: licence not verified (required under --release)")
            elif reg_entry is not None and not reg_entry.get("verified", False):
                errors.append(f"source {name}: licence not verified in licence register (required under --release)")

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
