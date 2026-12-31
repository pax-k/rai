"""WSD cooldown decay branches & scaling-curve fitting on decayed checkpoints (roadmap M5, ADR 0004)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from rai.train_config import VALID_LR_DECAY_STYLES


@dataclass(frozen=True)
class CooldownSpec:
    parent_step: int
    decay_steps: int
    total_steps: int
    decay_fraction: float
    anneal_shards: str | None
    lr_decay_style: str = "1-sqrt"
    min_decay_lr_ratio: float = 0.0


def plan_cooldown_branch(
    parent_step: int,
    decay_fraction: float = 0.15,
    *,
    anneal_shards: str | None = None,
    lr_decay_style: str = "1-sqrt",
    min_decay_lr_ratio: float = 0.0,
) -> CooldownSpec:
    """Plan a 10–20% WSD decay branch from a stable-phase checkpoint (ADR 0004)."""
    if parent_step < 1:
        raise ValueError(f"parent_step must be >= 1, got {parent_step}")
    if not (0.05 <= decay_fraction <= 0.30):
        raise ValueError(f"decay_fraction should be in [0.05, 0.30], got {decay_fraction}")
    if lr_decay_style not in VALID_LR_DECAY_STYLES:
        raise ValueError(f"lr_decay_style must be one of {VALID_LR_DECAY_STYLES}, got {lr_decay_style!r}")
    if not math.isfinite(min_decay_lr_ratio) or not (0.0 <= min_decay_lr_ratio <= 1.0):
        raise ValueError(f"min_decay_lr_ratio must be finite and in [0.0, 1.0], got {min_decay_lr_ratio}")
    decay_steps = max(1, round(parent_step * decay_fraction))
    return CooldownSpec(
        parent_step=parent_step,
        decay_steps=decay_steps,
        total_steps=parent_step + decay_steps,
        decay_fraction=decay_fraction,
        anneal_shards=anneal_shards,
        lr_decay_style=lr_decay_style,
        min_decay_lr_ratio=min_decay_lr_ratio,
    )


@dataclass(frozen=True)
class ScalingPoint:
    compute_flop: float
    bpb: float
    decayed: bool = True
    label: str = ""


@dataclass(frozen=True)
class PowerLawFit:
    a: float
    alpha: float
    c0: float
    r_squared: float
    n_points: int

    def predict(self, compute_flop: float) -> float:
        if not math.isfinite(compute_flop) or compute_flop <= 0:
            raise ValueError(f"compute_flop must be finite and positive, got {compute_flop}")
        return self.c0 + self.a * (compute_flop ** (-self.alpha))


def fit_scaling_curve(points: list[ScalingPoint], *, c0: float = 0.0) -> PowerLawFit:
    """Fit bpb(C) = c0 + a * C^(-alpha) via OLS in log-log space strictly over decayed checkpoints."""
    if not math.isfinite(c0):
        raise ValueError(f"c0 must be finite, got {c0}")
    decayed = [p for p in points if p.decayed]
    if len(decayed) < 2:
        raise ValueError(f"need at least 2 decayed checkpoints to fit scaling curve, got {len(decayed)}")
    xs: list[float] = []
    ys: list[float] = []
    for p in decayed:
        if not (math.isfinite(p.compute_flop) and math.isfinite(p.bpb)):
            raise ValueError(f"scaling point must be finite: compute_flop={p.compute_flop}, bpb={p.bpb}")
        if p.compute_flop <= 0 or p.bpb <= c0:
            raise ValueError(f"invalid scaling point: compute_flop={p.compute_flop}, bpb={p.bpb}, c0={c0}")
        xs.append(math.log(p.compute_flop))
        ys.append(math.log(p.bpb - c0))

    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        raise ValueError("scaling points must span distinct compute budgets")
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    slope = sxy / sxx
    intercept = my - slope * mx

    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys, strict=True))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
    return PowerLawFit(
        a=math.exp(intercept),
        alpha=-slope,
        c0=c0,
        r_squared=r2,
        n_points=n,
    )
