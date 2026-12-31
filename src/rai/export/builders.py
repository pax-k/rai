"""Real multi-target artifact builders for server safetensors, edge GGUF, and browser ONNX."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from rai.export.config import ExportConfig, ExportTarget

Runner = Callable[..., subprocess.CompletedProcess[str]]

SERVER_GLOBS = (
    "config.json",
    "generation_config.json",
    "*.safetensors",
    "*.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
)

GGUF_QUANT_MAP = {
    "f16": "f16",
    "bf16": "bf16",
    "q8_0": "Q8_0",
    "q8": "Q8_0",
    "q6_k": "Q6_K",
    "q4_k_m": "Q4_K_M",
    "q4": "Q4_K_M",
}


def resolve_source_model(source_model: str, *, revision: str | None = None) -> Path:
    """Return local model directory, downloading from Hugging Face Hub if needed."""
    local = Path(source_model)
    if local.is_dir():
        return local
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            f"Source model {source_model!r} is not a local directory and huggingface_hub is unavailable"
        ) from exc
    return Path(snapshot_download(repo_id=source_model, revision=revision))


def _load_model_config(source_dir: Path) -> dict:
    cfg_path = source_dir / "config.json"
    if not cfg_path.is_file():
        return {}
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def write_ollama_modelfile(gguf_filename: str, target_dir: Path, *, is_chat: bool = False) -> Path:
    """Emit a ready-to-use Ollama Modelfile alongside an exported GGUF."""
    lines = [
        f"FROM ./{gguf_filename}",
        "PARAMETER temperature 0.7",
        "PARAMETER top_p 0.9",
        "PARAMETER num_ctx 4096",
        'PARAMETER stop "<|im_end|>"',
        'PARAMETER stop "<|endoftext|>"',
    ]
    if is_chat:
        lines.append(
            'TEMPLATE """{{- if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{- end }}'
            '<|im_start|>user\n{{ .Prompt }}<|im_end|>\n<|im_start|>assistant\n"""'
        )
    mf = target_dir / "Modelfile"
    mf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mf


def build_server_safetensors(
    cfg: ExportConfig,
    target: ExportTarget,
    target_dir: Path,
    *,
    source_dir: Path,
    runner: Runner = subprocess.run,
) -> list[Path]:
    """Assemble verified HF safetensors bundle (bf16/fp16 copy, or optional FP8 via llm-compressor)."""
    quant = target.quantization.lower()
    if quant == "fp8":
        cmd = [
            sys.executable,
            "-m",
            "llmcompressor.transformers.oneshot",
            "--model",
            str(source_dir),
            "--output_dir",
            str(target_dir),
            "--scheme",
            "FP8_DYNAMIC",
        ]
        res = runner(cmd, check=False, text=True, capture_output=True)
        if res.returncode != 0:
            raise RuntimeError(
                "FP8 export requires `llmcompressor` (pip install llmcompressor). "
                f"Command failed ({res.returncode}): {res.stderr.strip()}"
            )
    else:
        copied = False
        for pattern in SERVER_GLOBS:
            for src in sorted(source_dir.glob(pattern)):
                if src.is_file():
                    shutil.copy2(src, target_dir / src.name)
                    copied = True
        if not copied:
            raise FileNotFoundError(f"No HF model files found in {source_dir} matching {SERVER_GLOBS}")

    tpl = Path(cfg.chat_template)
    if tpl.is_file() and not (target_dir / "chat_template.jinja").is_file():
        shutil.copy2(tpl, target_dir / "chat_template.jinja")

    if cfg.tokenizer and not (target_dir / "tokenizer.json").is_file():
        tok_src = Path(cfg.tokenizer)
        tok_file = tok_src / "tokenizer.json" if tok_src.is_dir() else tok_src
        if tok_file.is_file():
            shutil.copy2(tok_file, target_dir / "tokenizer.json")

    return sorted(p for p in target_dir.rglob("*") if p.is_file())


_RAI_GGUF_PRE_SHIM = """
import importlib.util, pathlib, sys
script_path = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(script_path.parent))
def _patch_mod(mod):
    patched = False
    for obj in vars(mod).values():
        if isinstance(obj, type) and "get_vocab_base_pre" in obj.__dict__:
            orig = obj.get_vocab_base_pre
            def _wrapped(self, tokenizer, _orig=orig):
                try:
                    return _orig(self, tokenizer)
                except NotImplementedError:
                    return "qwen2"
            obj.get_vocab_base_pre = _wrapped
            patched = True
    return patched
spec = importlib.util.spec_from_file_location("convert_hf_to_gguf", script_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
_patch_mod(mod)
try:
    import conversion.base as _cb
    _patch_mod(_cb)
except ImportError:
    pass
sys.argv = [str(script_path), *sys.argv[2:]]
mod.main()
""".strip()


def _gguf_convert_cmd(convert_script: Path, source_dir: Path, out_gguf: Path, outtype: str) -> list[str]:
    """Build convert_hf_to_gguf.py invocation with Rai's qwen2 pre-tokenizer fallback."""
    return [
        sys.executable,
        "-c",
        _RAI_GGUF_PRE_SHIM,
        str(convert_script),
        str(source_dir),
        "--outfile",
        str(out_gguf),
        "--outtype",
        outtype,
    ]


def build_edge_gguf(
    cfg: ExportConfig,
    target: ExportTarget,
    target_dir: Path,
    *,
    source_dir: Path,
    runner: Runner = subprocess.run,
) -> list[Path]:
    """Convert HF weights to GGUF via llama.cpp (with qwen2 pre-tokenizer fallback) and emit an Ollama Modelfile."""
    quant_key = target.quantization.lower()
    if quant_key not in GGUF_QUANT_MAP:
        raise ValueError(f"Unsupported GGUF quantization {target.quantization!r} (valid: {sorted(GGUF_QUANT_MAP)})")
    gguf_type = GGUF_QUANT_MAP[quant_key]

    llama_dir = os.environ.get("LLAMA_CPP_DIR")
    convert_script = (
        Path(llama_dir) / "convert_hf_to_gguf.py"
        if llama_dir
        else Path(shutil.which("convert_hf_to_gguf.py") or "convert_hf_to_gguf.py")
    )

    stem = f"{cfg.name}-{target.name}"
    if gguf_type in ("f16", "bf16", "Q8_0"):
        out_gguf = target_dir / f"{stem}-{gguf_type.lower()}.gguf"
        outtype = gguf_type.lower() if gguf_type in ("f16", "bf16") else "q8_0"
        cmd = _gguf_convert_cmd(convert_script, source_dir, out_gguf, outtype)
        res = runner(cmd, check=False, text=True, capture_output=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"llama.cpp convert_hf_to_gguf.py failed ({res.returncode}). "
                f"Set LLAMA_CPP_DIR to your llama.cpp checkout. stderr: {res.stderr.strip()}"
            )
    else:
        f16_tmp = target_dir / f"{stem}-f16.gguf"
        out_gguf = target_dir / f"{stem}-{gguf_type.lower()}.gguf"
        try:
            conv = runner(
                _gguf_convert_cmd(convert_script, source_dir, f16_tmp, "f16"),
                check=False,
                text=True,
                capture_output=True,
            )
            if conv.returncode != 0:
                raise RuntimeError(f"convert_hf_to_gguf.py failed ({conv.returncode}): {conv.stderr.strip()}")

            quant_bin = (
                str(Path(llama_dir) / "build/bin/llama-quantize")
                if llama_dir and (Path(llama_dir) / "build/bin/llama-quantize").is_file()
                else (shutil.which("llama-quantize") or "llama-quantize")
            )
            qres = runner([quant_bin, str(f16_tmp), str(out_gguf), gguf_type], check=False, text=True, capture_output=True)
            if qres.returncode != 0:
                raise RuntimeError(f"llama-quantize failed ({qres.returncode}): {qres.stderr.strip()}")
        finally:
            if f16_tmp.is_file():
                f16_tmp.unlink()

    is_chat = "instruct" in cfg.name.lower() or "chat" in cfg.name.lower()
    write_ollama_modelfile(out_gguf.name, target_dir, is_chat=is_chat)
    return sorted(p for p in target_dir.rglob("*") if p.is_file())


def build_browser_onnx(
    cfg: ExportConfig,
    target: ExportTarget,
    target_dir: Path,
    *,
    source_dir: Path,
    runner: Runner = subprocess.run,
) -> list[Path]:
    """Export WebGPU-safe ONNX (q4 MatMulNBits or fp16), guarding against QInt8 tied-embedding corruption."""
    quant = target.quantization.lower()
    model_cfg = _load_model_config(source_dir)
    if quant in ("q8", "qint8", "int8") and model_cfg.get("tie_word_embeddings", True):
        raise ValueError(
            "Refusing QInt8/q8 ONNX export for a tied-embedding model (`tie_word_embeddings: true`), "
            "which corrupts lm_head weights in Transformers.js. Use `q4` (MatMulNBits) or `fp16` instead."
        )

    precision = "int4" if quant in ("q4", "int4", "q4f16") else "fp16"
    cmd = [
        sys.executable,
        "-m",
        "onnxruntime_genai.models.builder",
        "-m",
        str(source_dir),
        "-o",
        str(target_dir),
        "-p",
        precision,
        "-e",
        "webgpu",
    ]
    res = runner(cmd, check=False, text=True, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"onnxruntime-genai model builder failed ({res.returncode}). "
            f"Install onnxruntime-genai (`uv pip install onnxruntime-genai`). stderr: {res.stderr.strip()}"
        )
    return sorted(p for p in target_dir.rglob("*") if p.is_file())


def build_target(
    cfg: ExportConfig,
    target: ExportTarget,
    target_dir: Path,
    *,
    source_dir: Path,
    runner: Runner = subprocess.run,
) -> list[Path]:
    """Dispatch an enabled ExportTarget to its concrete builder."""
    if target.format == "server_safetensors":
        return build_server_safetensors(cfg, target, target_dir, source_dir=source_dir, runner=runner)
    if target.format == "edge_gguf":
        return build_edge_gguf(cfg, target, target_dir, source_dir=source_dir, runner=runner)
    if target.format == "browser_onnx":
        return build_browser_onnx(cfg, target, target_dir, source_dir=source_dir, runner=runner)
    raise ValueError(f"Unsupported export format: {target.format!r}")
