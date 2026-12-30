"""Declarative export profile validation (public-release Phase 3)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

VALID_FORMATS = frozenset({"server_safetensors", "edge_gguf", "browser_onnx"})


@dataclass(frozen=True)
class ExportTarget:
    name: str
    format: str
    quantization: str
    enabled: bool = True


@dataclass(frozen=True)
class ExportConfig:
    name: str
    source_model: str
    tokenizer: str
    chat_template: str
    output_dir: str
    targets: tuple[ExportTarget, ...]


def load_export_config(path: str | Path) -> ExportConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("export config must be a YAML mapping")
    for req in ("name", "source_model", "tokenizer", "output_dir", "targets"):
        if not raw.get(req):
            raise ValueError(f"export config missing required field: {req}")

    targets: list[ExportTarget] = []
    seen: set[str] = set()
    for t in raw["targets"]:
        tname = str(t.get("name", "")).strip()
        fmt = str(t.get("format", "")).strip()
        quant = str(t.get("quantization", "none")).strip()
        if not tname or tname in seen:
            raise ValueError(f"invalid or duplicate target name: {tname!r}")
        if fmt not in VALID_FORMATS:
            raise ValueError(f"target {tname!r}: unsupported format {fmt!r} (valid: {sorted(VALID_FORMATS)})")
        seen.add(tname)
        targets.append(ExportTarget(name=tname, format=fmt, quantization=quant, enabled=bool(t.get("enabled", True))))

    if not any(t.enabled for t in targets):
        raise ValueError("export config must enable at least one target")

    return ExportConfig(
        name=str(raw["name"]),
        source_model=str(raw["source_model"]),
        tokenizer=str(raw["tokenizer"]),
        chat_template=str(raw.get("chat_template", "src/rai/chat_template.jinja")),
        output_dir=str(raw["output_dir"]),
        targets=tuple(targets),
    )
