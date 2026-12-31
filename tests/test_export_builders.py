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
from rai.export.builders import (
    _RAI_GGUF_PRE_SHIM,
    build_browser_onnx,
    build_edge_gguf,
    build_server_safetensors,
)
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


def test_gguf_pre_shim_patches_all_defining_classes_and_conversion_base(tmp_path: Path) -> None:
    conv_pkg = tmp_path / "conversion"
    conv_pkg.mkdir()
    (conv_pkg / "__init__.py").write_text("", encoding="utf-8")
    (conv_pkg / "base.py").write_text(
        """
class BaseConverter:
    def get_vocab_base_pre(self, tokenizer):
        raise NotImplementedError("unknown tokenizer in base")
""",
        encoding="utf-8",
    )
    fake_convert = tmp_path / "convert_hf_to_gguf.py"
    fake_convert.write_text(
        """
from conversion.base import BaseConverter

class InheritedOnly(BaseConverter):
    pass

class FirstConverter:
    def get_vocab_base_pre(self, tokenizer):
        raise NotImplementedError("first")

class SecondConverter:
    def get_vocab_base_pre(self, tokenizer):
        raise NotImplementedError("second")

class KnownConverter:
    def get_vocab_base_pre(self, tokenizer):
        return "llama-bpe"

def main():
    assert InheritedOnly().get_vocab_base_pre(None) == "qwen2"
    assert FirstConverter().get_vocab_base_pre(None) == "qwen2"
    assert SecondConverter().get_vocab_base_pre(None) == "qwen2"
    assert KnownConverter().get_vocab_base_pre(None) == "llama-bpe"
    print("SHIM_OK")
""",
        encoding="utf-8",
    )
    res = subprocess.run(
        [sys.executable, "-c", _RAI_GGUF_PRE_SHIM, str(fake_convert)],
        check=False,
        text=True,
        capture_output=True,
    )
    assert res.returncode == 0, f"shim failed: {res.stderr}"
    assert "SHIM_OK" in res.stdout


def test_edge_gguf_cleans_up_f16_tmp_on_quantize_failure(tmp_path: Path) -> None:
    src = _make_fake_hf_dir(tmp_path)
    tdir = tmp_path / "gguf"
    tdir.mkdir()
    cfg = ExportConfig(
        name="rai-150m-base",
        source_model=str(src),
        tokenizer=str(ROOT / "tokenizer/frozen/bpe-96k-ro70"),
        chat_template=str(ROOT / "src/rai/chat_template.jinja"),
        output_dir=str(tmp_path / "out"),
        targets=(ExportTarget("gguf-q4km", "edge_gguf", "q4_k_m", True),),
    )

    def failing_quant_runner(cmd, **kwargs):
        if "--outfile" in cmd:
            out_idx = cmd.index("--outfile") + 1
            Path(cmd[out_idx]).write_bytes(b"GGUF" + b"\x00" * 128)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="quantize boom")

    with pytest.raises(RuntimeError, match="llama-quantize failed"):
        build_edge_gguf(cfg, cfg.targets[0], tdir, source_dir=src, runner=failing_quant_runner)

    assert not list(tdir.glob("*-f16.gguf"))


def test_verify_export_dir_checks_chat_template_and_target_artifacts(tmp_path: Path) -> None:
    src = _make_fake_hf_dir(tmp_path)
    cfg_path = tmp_path / "export.yaml"
    cfg_path.write_text(
        f"""
name: test-verify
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

    # Missing expected chat template must fail verification.
    rep_missing_tpl = verify_export_dir(out, expected_chat_template=tmp_path / "nonexistent.jinja")
    assert rep_missing_tpl.passed is False
    assert rep_missing_tpl.checks["chat_template_parity"] is False

    # Missing server_safetensors/tokenizer.json must fail target_formats.
    (out / "server" / "tokenizer.json").unlink()
    rep_missing_tok = verify_export_dir(out, expected_chat_template=ROOT / "src/rai/chat_template.jinja")
    assert rep_missing_tok.passed is False
    assert rep_missing_tok.checks["target_formats"] is False

    # Check edge_gguf (tiny GGUF + missing Modelfile) and browser_onnx (missing genai_config.json).
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    (out / "gguf").mkdir()
    (out / "gguf" / "tiny.gguf").write_bytes(b"GGUF\x03\x00\x00\x00")
    (out / "onnx").mkdir()
    (out / "onnx" / "model.onnx").write_bytes(b"ONNX")
    manifest["targets"] = [
        {"name": "gguf", "format": "edge_gguf", "quantization": "q4_k_m", "enabled": True},
        {"name": "onnx", "format": "browser_onnx", "quantization": "q4", "enabled": True},
    ]
    manifest["files"] = {}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    rep_bad = verify_export_dir(out, expected_chat_template=ROOT / "src/rai/chat_template.jinja")
    assert rep_bad.passed is False
    assert any("too small" in e for e in rep_bad.errors)
    assert any("genai_config.json" in e for e in rep_bad.errors)

    # Now make GGUF non-trivial but still missing Modelfile, and add genai_config.json.
    (out / "gguf" / "tiny.gguf").write_bytes(b"GGUF" + b"\x00" * 128)
    (out / "onnx" / "genai_config.json").write_text("{}", encoding="utf-8")
    rep_no_mf = verify_export_dir(out, expected_chat_template=ROOT / "src/rai/chat_template.jinja")
    assert rep_no_mf.passed is False
    assert any("Modelfile" in e for e in rep_no_mf.errors)

    # Add Modelfile -> passes.
    (out / "gguf" / "Modelfile").write_text("FROM ./tiny.gguf\n", encoding="utf-8")
    rep_ok = verify_export_dir(out, expected_chat_template=ROOT / "src/rai/chat_template.jinja")
    assert rep_ok.passed is True, f"unexpected errors: {rep_ok.errors}"
