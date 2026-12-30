"""Offline unit tests for the serving efficiency & KV-cache benchmark (E10, eval/efficiency.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.efficiency import (
    kv_cache_bytes,
    parse_swa_local_layers,
    run_efficiency,
    tokenizer_codesign_stats,
)


def test_kv_cache_bytes_dense_and_hybrid_swa():
    # 12 layers, 4 KV heads, head_dim=128, seq=8192, batch=1, bf16 (2 bytes):
    # 12 * 8192 * 2 * 4 * 128 * 2 = 201,326,592 bytes (192 MiB)
    dense = kv_cache_bytes(num_layers=12, num_kv_heads=4, head_dim=128, seq_len=8192, batch_size=1)
    assert dense == 12 * 8192 * 2 * 4 * 128 * 2

    # 3:1 SWA (9 local layers capped at W=256, 3 global layers at 8192):
    local_n = parse_swa_local_layers(12, "3:1")
    assert local_n == 9
    swa = kv_cache_bytes(
        num_layers=12,
        num_kv_heads=4,
        head_dim=128,
        seq_len=8192,
        batch_size=1,
        swa_window=256,
        swa_local_layers=local_n,
    )
    reduction = 1.0 - swa / dense
    assert 0.72 < reduction < 0.74  # ~72.7% KV reduction at 8k


def test_tokenizer_codesign_stats():
    stats = tokenizer_codesign_stats(ro_fertility=1.34, baseline_fertility=2.25, swa_window=256)
    assert 40.0 < stats["token_and_kv_reduction_pct"] < 41.0
    assert 64.0 < stats["prefill_quadratic_reduction_pct"] < 65.0
    assert 67.0 < stats["words_per_token_gain_pct"] < 68.5
    assert stats["swa_window_ro_words"] > stats["swa_window_baseline_words"]


def test_run_efficiency_analytic_writes_artifacts(tmp_path: Path):
    out = tmp_path / "eff_out"
    res = run_efficiency(
        shapes=["150m", "1b", "3b-deep", "8b"],
        seq_lens=[4096, 8192],
        batch_sizes=[1, 16],
        swa_ratio="3:1",
        swa_window=1024,
        out_dir=out,
    )
    assert res["stage"] == "serving_efficiency_benchmark"
    assert len(res["rows"]) == 4 * 2 * 2
    assert (out / "results.json").is_file()
    assert (out / "report.md").is_file()
    assert (out / "manifest.json").is_file()

    # Scaling check: batch=16 uses exactly 16x the KV cache of batch=1.
    b1 = next(r for r in res["rows"] if r["model"] == "1b" and r["batch_size"] == 1 and r["seq_len"] == 8192)
    b16 = next(r for r in res["rows"] if r["model"] == "1b" and r["batch_size"] == 16 and r["seq_len"] == 8192)
    assert b16["kv_cache_mb"] == pytest.approx(b1["kv_cache_mb"] * 16, rel=1e-3)


def test_run_efficiency_rejects_ambiguous_inputs():
    with pytest.raises(ValueError, match="exactly one"):
        run_efficiency(shapes=["150m"], model="dummy")
    with pytest.raises(ValueError, match="exactly one"):
        run_efficiency()
