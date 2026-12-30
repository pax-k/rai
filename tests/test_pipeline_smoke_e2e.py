"""Offline end-to-end smoke test of data/pipeline.py on configs/smoke.yaml (roadmap F2)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_smoke_end_to_end_offline(tmp_path: Path) -> None:
    cfg = yaml.safe_load((ROOT / "configs/smoke.yaml").read_text(encoding="utf-8"))
    out_dir = tmp_path / "smoke_out"
    cfg["output_dir"] = str(out_dir)
    cfg["workers"] = 1
    cfg["dedup"]["tasks"] = 1
    cfg["filters"]["tasks"] = 1
    for src in cfg["sources"]:
        src["path"] = str((ROOT / src["path"]).resolve())
    cfg_path = tmp_path / "smoke.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(ROOT / "data/pipeline.py"), str(cfg_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 and "SocketClient" in proc.stderr and "Operation not permitted" in proc.stderr:
        pytest.skip("datatrove LocalPipelineExecutor requires local IPC sockets (blocked by sandbox)")
    assert proc.returncode == 0, f"pipeline.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    manifests_dir = out_dir / "manifests"
    for stage in ("prepare", "dedup", "filter", "cap"):
        mf = manifests_dir / f"{stage}.json"
        assert mf.is_file(), f"missing stage manifest {mf}"
        data = json.loads(mf.read_text(encoding="utf-8"))
        assert data["stage"] == stage
        assert "run" in data

    assert list((out_dir / "capped").glob("*.parquet")), "expected capped parquet output"
