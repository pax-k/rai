"""Offline tests for Wave 4: export/ (Phase 3), S6 licence --release guard, and F3 RunLogger."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from export.run import run_export
from rai.export.config import load_export_config
from rai.export.verify import verify_export_dir
from rai.log import RunLogger
from rai.mix import load_mix


def test_export_smoke_run_and_verify(tmp_path: Path) -> None:
    cfg = load_export_config(ROOT / "configs/export/smoke.yaml")
    assert cfg.name == "rai-smoke-export"
    out = run_export(ROOT / "configs/export/smoke.yaml", out_override=tmp_path / "exp_out", dry_run=True)
    rep = verify_export_dir(out, expected_chat_template=ROOT / "src/rai/chat_template.jinja")
    assert rep.passed is True, f"verification failed: {rep.errors}"
    assert rep.checks["checksums"] is True
    assert rep.checks["chat_template_parity"] is True
    assert rep.checks["diacritic_roundtrip"] is True
    assert rep.checks["stop_tokens"] is True

    # Tamper with an exported file and confirm verify catches checksum mismatch
    (out / "server/TARGET.txt").write_text("tampered", encoding="utf-8")
    bad = verify_export_dir(out, expected_chat_template=ROOT / "src/rai/chat_template.jinja")
    assert bad.passed is False
    assert bad.checks["checksums"] is False


def test_mix_release_mode_rejects_unverified_sources() -> None:
    with pytest.raises(ValueError, match="licence not verified"):
        load_mix(ROOT / "configs/mix/prototype.yaml", release=True)


def test_run_logger_writes_stderr_and_jsonl(tmp_path: Path) -> None:
    buf = io.StringIO()
    logger = RunLogger("prepare", tmp_path / "run", stream=buf)
    logger.info("finished stage", docs=42, kept=40)
    assert "[INFO] prepare: finished stage (docs=42 kept=40)" in buf.getvalue()
    lines = (tmp_path / "run/events.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    ev = json.loads(lines[0])
    assert ev["stage"] == "prepare"
    assert ev["docs"] == 42
