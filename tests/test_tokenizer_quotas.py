"""Tests for per-source quota tokenizer sampling (roadmap T3)."""

from __future__ import annotations

import json
from pathlib import Path

from rai.tokenizer_sample import (
    QuotaSourceSpec,
    SampleStats,
    prepare_quota_parts,
    quota_common_budget,
    sample_texts_quota,
)


def test_quota_sampling_prevents_source_starvation(tmp_path: Path) -> None:
    # Make ro_web huge and maths smaller; sequential sampling would starve maths, quota sampling must not.
    files = {}
    for name, body in (
        ("ro_web", "România este o țară cu munți și câmpii și multe orașe frumoase. "),
        ("en_edu", "Mathematics and computer science provide formal foundations for algorithms. "),
        ("maths", "Theorem: for all integers n >= 1, the sum of 1..n equals n(n+1)/2. "),
    ):
        p = tmp_path / f"{name}.jsonl"
        p.write_text(
            "\n".join(json.dumps({"id": f"{name}_{i}", "text": body * 3}, ensure_ascii=False) for i in range(40)) + "\n",
            encoding="utf-8",
        )
        files[name] = str(p)

    specs = [
        QuotaSourceSpec("ro_web", [files["ro_web"]], quota=0.65, filter_romanian=False),
        QuotaSourceSpec("en_edu", [files["en_edu"]], quota=0.25, filter_romanian=False),
        QuotaSourceSpec("maths", [files["maths"]], quota=0.10, filter_romanian=False),
    ]
    parts = prepare_quota_parts(specs, workdir=tmp_path / "cache")
    budget = quota_common_budget(parts, max_chars=8000)
    assert budget > 0

    stats = SampleStats()
    texts = list(sample_texts_quota(parts, budget, stats, tolerance=0.05))
    assert len(texts) > 0
    total = sum(stats.chars.values())
    assert abs(stats.chars["ro_web"] / total - 0.65) <= 0.05
    assert abs(stats.chars["en_edu"] / total - 0.25) <= 0.05
    assert abs(stats.chars["maths"] / total - 0.10) <= 0.05
