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
) -> GateResult:
    """Paired bootstrap over items (in percentage points 0–100) with log-linear interpolation inside each resample."""
    n = len(ours_scores)
    if n == 0 or len(ref_small_scores) != n or len(ref_large_scores) != n:
        raise ValueError("all score arrays must be non-empty and of equal length")

    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        m_ours = sum(ours_scores[i] for i in idxs) / n
        m_small = sum(ref_small_scores[i] for i in idxs) / n
        m_large = sum(ref_large_scores[i] for i in idxs) / n
        m_ref = interpolate_log_linear(m_small, m_large, target_params, small_params, large_params)
        diffs.append(m_ours - m_ref)

    diffs.sort()
    lo_idx = int(0.025 * (n_resamples - 1))
    hi_idx = int(0.975 * (n_resamples - 1))
    ours_mean = sum(ours_scores) / n
    ref_mean = interpolate_log_linear(
        sum(ref_small_scores) / n,
        sum(ref_large_scores) / n,
        target_params,
        small_params,
        large_params,
    )
    ci_low = diffs[lo_idx]
    ci_high = diffs[hi_idx]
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
