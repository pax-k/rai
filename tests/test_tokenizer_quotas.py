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


def test_quotas_v2_config_and_train_cli_guards(tmp_path: Path) -> None:
    import importlib.util

    import pytest
    import yaml

    root = Path(__file__).resolve().parents[1]
    qcfg = yaml.safe_load((root / "configs/tokenizer/quotas-v2.yaml").read_text(encoding="utf-8"))
    assert qcfg["sources"]["ro_legal"]["paths"] == ["corpora/institutional/*.jsonl"]

    spec = importlib.util.spec_from_file_location("tok_train", root / "tokenizer/train.py")
    tok_train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tok_train)

    # Reject --ro-share / --other when --quota-config is used
    dummy_q = tmp_path / "q.yaml"
    ro_f = tmp_path / "ro.jsonl"
    ro_f.write_text(
        "\n".join(json.dumps({"id": f"r{i}", "text": "România are școli și universități bune. " * 4}) for i in range(15)) + "\n",
        encoding="utf-8",
    )
    dummy_q.write_text(
        yaml.safe_dump({"max_chars": 12345, "sources": {"ro_web": {"paths": [str(ro_f)], "quota": 1.0, "filter_romanian": False}}}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="--ro-share and --other"):
        tok_train.main(["--quota-config", str(dummy_q), "--ro-share", "0.5", "--no-heldout", "--out", str(tmp_path / "out")])

    out_dir = tmp_path / "tok_out"
    tok_train.main(["--quota-config", str(dummy_q), "--vocab-size", "400", "--no-heldout", "--quiet", "--out", str(out_dir)])
    manifest = json.loads((out_dir / "bpe-0k-ro100/manifest.json").read_text(encoding="utf-8"))
    assert manifest["max_chars"] == 12345
