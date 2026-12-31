"""Automated contract verification for exported artifacts (public-release Phase 3)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer

from rai.manifest import file_sha256
from rai.text import cedilla_count, normalize

DIACRITIC_PROBE_TEXTS = (
    "România are școli, universități și instituții publice moderne.",
    "Învățământul și știința se dezvoltă în București, Cluj-Napoca, Iași și Timișoara.",
)


@dataclass(frozen=True)
class VerificationReport:
    passed: bool
    checks: dict[str, bool]
    errors: list[str]


MIN_GGUF_BYTES = 64


def _verify_target_structure(root: Path, target: dict, errors: list[str]) -> bool:
    """Validate real exported target artifacts (skipped for dry-run TARGET.txt markers)."""
    tdir = root / str(target.get("name", ""))
    fmt = str(target.get("format", ""))
    if not tdir.is_dir():
        errors.append(f"target directory missing: {tdir.name}")
        return False

    if fmt == "server_safetensors":
        cfg_file = tdir / "config.json"
        if not cfg_file.is_file():
            errors.append(f"{tdir.name}: missing config.json")
            return False
        model_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        archs = model_cfg.get("architectures") or []
        if not archs:
            errors.append(f"{tdir.name}: config.json missing architectures")
            return False
        if not list(tdir.glob("*.safetensors")):
            errors.append(f"{tdir.name}: no .safetensors files found")
            return False
        if not (tdir / "tokenizer.json").is_file():
            errors.append(f"{tdir.name}: missing tokenizer.json")
            return False
        return True

    if fmt == "edge_gguf":
        ggufs = list(tdir.glob("*.gguf"))
        if not ggufs:
            errors.append(f"{tdir.name}: no .gguf files found")
            return False
        for g in ggufs:
            if g.stat().st_size < MIN_GGUF_BYTES:
                errors.append(f"{tdir.name}/{g.name}: GGUF file too small ({g.stat().st_size} bytes)")
                return False
            with g.open("rb") as fh:
                magic = fh.read(4)
            if magic != b"GGUF":
                errors.append(f"{tdir.name}/{g.name}: invalid GGUF magic header {magic!r}")
                return False
        if not (tdir / "Modelfile").is_file():
            errors.append(f"{tdir.name}: missing Modelfile")
            return False
        return True

    if fmt == "browser_onnx":
        onnx_files = list(tdir.rglob("*.onnx"))
        if not onnx_files:
            errors.append(f"{tdir.name}: no .onnx files found")
            return False
        if not (tdir / "genai_config.json").is_file():
            errors.append(f"{tdir.name}: missing genai_config.json")
            return False
        return True

    return True


def verify_export_dir(
    export_dir: str | Path,
    *,
    expected_chat_template: str | Path | None = None,
) -> VerificationReport:
    """Verify checksums, target formats, tokenizer diacritic round-trip, stop tokens, and chat template parity."""
    root = Path(export_dir)
    errors: list[str] = []
    checks: dict[str, bool] = {}

    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return VerificationReport(False, {"manifest_exists": False}, [f"missing {manifest_path}"])
    checks["manifest_exists"] = True
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Verify recorded artifact SHA-256 checksums
    checksums_ok = True
    for rel, expected_sha in (manifest.get("files") or {}).items():
        fp = root / rel
        if not fp.is_file():
            errors.append(f"missing exported file: {rel}")
            checksums_ok = False
        elif file_sha256(fp) != expected_sha:
            errors.append(f"sha256 mismatch for {rel}")
            checksums_ok = False
    checks["checksums"] = checksums_ok

    # 2. Target format structural checks (when not a dry-run)
    if not manifest.get("dry_run", False):
        targets_ok = True
        for target in manifest.get("targets") or []:
            if not _verify_target_structure(root, target, errors):
                targets_ok = False
        checks["target_formats"] = targets_ok

    # 3. Chat template parity
    if expected_chat_template is not None:
        exp_path = Path(expected_chat_template)
        if not exp_path.is_file():
            errors.append(f"expected chat template not found: {exp_path}")
            checks["chat_template_parity"] = False
        else:
            exp_text = exp_path.read_text(encoding="utf-8")
            actual_tpl = root / "chat_template.jinja"
            if not actual_tpl.is_file() or actual_tpl.read_text(encoding="utf-8") != exp_text:
                errors.append("chat_template.jinja missing or differs from canonical template")
                checks["chat_template_parity"] = False
            else:
                checks["chat_template_parity"] = True

    # 4. Tokenizer UTF-8 / Romanian comma-below diacritic round-trip + stop token check
    tok_path = root / "tokenizer.json"
    if tok_path.is_file():
        tok = Tokenizer.from_file(str(tok_path))
        rt_ok = True
        for text in DIACRITIC_PROBE_TEXTS:
            decoded = tok.decode(tok.encode(text, add_special_tokens=False).ids)
            if normalize(decoded) != text or cedilla_count(decoded) > 0:
                errors.append(f"diacritic round-trip failed for: {text!r} -> {decoded!r}")
                rt_ok = False
        checks["diacritic_roundtrip"] = rt_ok

        eos_ok = any(tok.token_to_id(t) is not None for t in ("<|im_end|>", "<|endoftext|>", "</s>"))
        if not eos_ok:
            errors.append("no recognised stop token (<|im_end|>, <|endoftext|>, </s>) in tokenizer")
        checks["stop_tokens"] = eos_ok
    else:
        checks["diacritic_roundtrip"] = False
        checks["stop_tokens"] = False
        errors.append("missing tokenizer.json in export directory")

    return VerificationReport(passed=not errors, checks=checks, errors=errors)
