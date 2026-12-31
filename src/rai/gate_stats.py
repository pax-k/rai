"""April Gate paired-bootstrap comparison with log-linear Neurograf interpolation (roadmap E9, ADR 0006)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

NEUROGRAF_560M_TOTAL_PARAMS = 586_000_000
NEUROGRAF_1500M_TOTAL_PARAMS = 1_516_000_000
APRIL_GATE_MARGIN_PTS = -3.0


@dataclass(frozen=True)
class GateResult:
    ours_mean: float
    ref_interpolated_mean: float
    diff_mean: float
    ci_low: float
    ci_high: float
    n_items: int
    n_resamples: int
    passed: bool


def interpolate_log_linear(
    score_small: float,
    score_large: float,
    target_params: float,
    small_params: float = NEUROGRAF_560M_TOTAL_PARAMS,
    large_params: float = NEUROGRAF_1500M_TOTAL_PARAMS,
) -> float:
    """Log-linear interpolation in total parameter count (ADR 0006)."""
    if target_params <= 0 or small_params <= 0 or large_params <= small_params:
        raise ValueError("parameter counts must be positive with small_params < large_params")
    w = (math.log(target_params) - math.log(small_params)) / (math.log(large_params) - math.log(small_params))
    return score_small + w * (score_large - score_small)


def _quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated quantile over a non-empty sorted list."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def paired_bootstrap_gate(
    ours_scores: list[float],
    ref_small_scores: list[float],
    ref_large_scores: list[float],
    target_params: float,
    *,
    small_params: float = NEUROGRAF_560M_TOTAL_PARAMS,
    large_params: float = NEUROGRAF_1500M_TOTAL_PARAMS,
    n_resamples: int = 10_000,
    seed: int = 1234,
    margin_pts: float = APRIL_GATE_MARGIN_PTS,
    scale: str = "pct",
) -> GateResult:
    """Paired bootstrap over items with log-linear interpolation inside each resample.

    `scale` must be `"pct"` (0–100 percentage points, default) or `"unit"` (0–1 fractions,
    automatically multiplied by 100 before comparing against `margin_pts`). When `scale="pct"`,
    unit-scale `[0, 1]` score arrays are rejected to prevent silently passing a `-3.0` pct-point gate.
    """
    n = len(ours_scores)
    if n == 0 or len(ref_small_scores) != n or len(ref_large_scores) != n:
        raise ValueError("all score arrays must be non-empty and of equal length")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if scale not in {"pct", "unit"}:
        raise ValueError(f"scale must be 'pct' or 'unit', got {scale!r}")

    all_vals = [*ours_scores, *ref_small_scores, *ref_large_scores]
    if any(not math.isfinite(v) for v in all_vals):
        raise ValueError("all scores must be finite numbers")

    if scale == "unit":
        if any(v < 0.0 or v > 1.0 for v in all_vals):
            raise ValueError("scale='unit' requires all scores in [0, 1]")
        ours_pct = [v * 100.0 for v in ours_scores]
        small_pct = [v * 100.0 for v in ref_small_scores]
        large_pct = [v * 100.0 for v in ref_large_scores]
    else:
        if any(v < 0.0 or v > 100.0 for v in all_vals):
            raise ValueError("scale='pct' requires all scores in [0, 100]")
        if all(0.0 <= v <= 1.0 for v in all_vals) and any(v > 0.0 for v in all_vals) and abs(margin_pts) > 1.0:
            raise ValueError(
                "scores appear to be in [0, 1] unit scale while scale='pct' (0–100) and margin_pts is in "
                "percentage points; pass scale='unit' or multiply scores by 100"
            )
        ours_pct = list(ours_scores)
        small_pct = list(ref_small_scores)
        large_pct = list(ref_large_scores)

    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        m_ours = sum(ours_pct[i] for i in idxs) / n
        m_small = sum(small_pct[i] for i in idxs) / n
        m_large = sum(large_pct[i] for i in idxs) / n
        m_ref = interpolate_log_linear(m_small, m_large, target_params, small_params, large_params)
        diffs.append(m_ours - m_ref)

    diffs.sort()
    ours_mean = sum(ours_pct) / n
    ref_mean = interpolate_log_linear(
        sum(small_pct) / n,
        sum(large_pct) / n,
        target_params,
        small_params,
        large_params,
    )
    ci_low = _quantile(diffs, 0.025)
    ci_high = _quantile(diffs, 0.975)
    return GateResult(
        ours_mean=ours_mean,
        ref_interpolated_mean=ref_mean,
        diff_mean=ours_mean - ref_mean,
        ci_low=ci_low,
        ci_high=ci_high,
        n_items=n,
        n_resamples=n_resamples,
        passed=ci_low > margin_pts,
    )


def render_gate_table(rows: list[tuple[str, GateResult]]) -> str:
    lines = [
        "# April Gate Comparison (E9)",
        "",
        "| Suite / Task | Ours (%) | Interp. Neurograf (%) | Diff (pts) | 95% CI | Gate (> −3 pts) |",
        "|---|---:|---:|---:|---|---|",
    ]
    for name, r in rows:
        verdict = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| {name} | {r.ours_mean:.2f} | {r.ref_interpolated_mean:.2f} | "
            f"{r.diff_mean:+.2f} | [{r.ci_low:+.2f}, {r.ci_high:+.2f}] | **{verdict}** |"
        )
    return "\n".join(lines) + "\n"
