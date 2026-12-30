"""Offline unit tests for multi-target export builders and structural verification."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from export.run import run_export
from rai.export.builders import build_browser_onnx, build_edge_gguf, build_server_safetensors
from rai.export.config import ExportConfig, ExportTarget, load_export_config
from rai.export.verify import verify_export_dir


def _make_fake_hf_dir(tmp_path: Path, *, tie_word_embeddings: bool = True) -> Path:
    src = tmp_path / "fake_hf"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps({"architectures": ["Qwen3ForCausalLM"], "tie_word_embeddings": tie_word_embeddings}),
        encoding="utf-8",
    )
    (src / "model.safetensors").write_bytes(b"\x08\x00\x00\x00\x00\x00\x00\x00{}")
    return src


def test_150m_export_config_loads() -> None:
    cfg = load_export_config(ROOT / "configs/export/150m-base.yaml")
    assert cfg.name == "rai-150m-base"
    assert [t.name for t in cfg.targets if t.enabled] == ["server-bf16", "gguf-q8", "gguf-q4km", "browser-q4"]


def test_server_safetensors_builder_and_verify(tmp_path: Path) -> None:
    src = _make_fake_hf_dir(tmp_path)
    cfg_path = tmp_path / "export.yaml"
    cfg_path.write_text(
        f"""
name: test-150m
source_model: {src}
tokenizer: {ROOT / "tokenizer/frozen/bpe-96k-ro70"}
chat_template: {ROOT / "src/rai/chat_template.jinja"}
output_dir: {tmp_path / "out"}
targets:
  - name: server
    format: server_safetensors
    quantization: bf16
    enabled: true
""",
        encoding="utf-8",
    )
    out = run_export(cfg_path, dry_run=False)
    rep = verify_export_dir(out, expected_chat_template=ROOT / "src/rai/chat_template.jinja")
    assert rep.passed is True, f"verify failed: {rep.errors}"
    assert rep.checks["target_formats"] is True


def test_edge_gguf_builder_emits_gguf_and_modelfile(tmp_path: Path) -> None:
    src = _make_fake_hf_dir(tmp_path)
    tdir = tmp_path / "gguf"
    tdir.mkdir()
    cfg = ExportConfig(
        name="rai-150m-base",
        source_model=str(src),
        tokenizer=str(ROOT / "tokenizer/frozen/bpe-96k-ro70"),
        chat_template=str(ROOT / "src/rai/chat_template.jinja"),
        output_dir=str(tmp_path / "out"),
        targets=(ExportTarget("gguf-q8", "edge_gguf", "q8_0", True),),
    )

    seen_cmds: list[list[str]] = []

    def fake_runner(cmd, **kwargs):
        seen_cmds.append(cmd)
        out_idx = cmd.index("--outfile") + 1
        Path(cmd[out_idx]).write_bytes(b"GGUF\x03\x00\x00\x00")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    emitted = build_edge_gguf(cfg, cfg.targets[0], tdir, source_dir=src, runner=fake_runner)
    names = {p.name for p in emitted}
    assert "rai-150m-base-gguf-q8-q8_0.gguf" in names
    assert "Modelfile" in names
    assert "FROM ./rai-150m-base-gguf-q8-q8_0.gguf" in (tdir / "Modelfile").read_text(encoding="utf-8")
    assert seen_cmds and '"qwen2"' in seen_cmds[0][2]


def test_browser_onnx_rejects_q8_on_tied_embeddings(tmp_path: Path) -> None:
    src = _make_fake_hf_dir(tmp_path, tie_word_embeddings=True)
    tdir = tmp_path / "onnx"
    tdir.mkdir()
    cfg = ExportConfig(
        name="rai-150m-base",
        source_model=str(src),
        tokenizer=str(ROOT / "tokenizer/frozen/bpe-96k-ro70"),
        chat_template=str(ROOT / "src/rai/chat_template.jinja"),
        output_dir=str(tmp_path / "out"),
        targets=(ExportTarget("browser-q8", "browser_onnx", "q8", True),),
    )
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        build_browser_onnx(cfg, cfg.targets[0], tdir, source_dir=src)


def test_server_safetensors_missing_weights_raises(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    tdir = tmp_path / "out"
    tdir.mkdir()
    cfg = ExportConfig("x", str(empty), "", "", str(tdir), (ExportTarget("s", "server_safetensors", "bf16"),))
    with pytest.raises(FileNotFoundError):
        build_server_safetensors(cfg, cfg.targets[0], tdir, source_dir=empty)
