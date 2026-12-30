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


def verify_export_dir(
    export_dir: str | Path,
    *,
    expected_chat_template: str | Path | None = None,
) -> VerificationReport:
    """Verify checksums, tokenizer diacritic round-trip, stop tokens, and chat template parity."""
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

    # 2. Chat template parity
    if expected_chat_template is not None:
        exp_text = Path(expected_chat_template).read_text(encoding="utf-8")
        actual_tpl = root / "chat_template.jinja"
        if not actual_tpl.is_file() or actual_tpl.read_text(encoding="utf-8") != exp_text:
            errors.append("chat_template.jinja missing or differs from canonical template")
            checks["chat_template_parity"] = False
        else:
            checks["chat_template_parity"] = True

    # 3. Tokenizer UTF-8 / Romanian comma-below diacritic round-trip + stop token check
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
