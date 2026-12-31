"""Freeze the chosen tokenizer candidate into tokenizer/frozen/<name>/ (ADR 0002, T3).

Validates the candidate against the Experiment 2 BPB decision report (`reports/exp2/bpb.json`)
and the tokenizer compression gate (`reports/tokenizer/gate.json`), verifies pinned special
token IDs (0..127) and `AutoTokenizer.from_pretrained` parity, normalises
`tokenizer_config.json` for Transformers 4.x/vLLM + 5.x compatibility (removing
`TokenizersBackend` lock-in), copies the artifacts into `tokenizer/frozen/<name>/`,
writes `FROZEN.json`, and prints `FROZEN_SHA256=<sha256>`.

    uv run python tokenizer/freeze.py \
        --candidate artifacts/tokenizers/bpe-64k-ro70 \
        --status provisional \
        --exp2 reports/exp2/bpb.json \
        --gate reports/tokenizer/gate.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from tokenizers import Tokenizer

from rai.manifest import file_sha256, rel_path, run_record
from rai.tokenization import (
    check_special_ids,
    check_tokenizer_dir,
    normalize_tokenizer_config_for_compat,
    special_tokens,
)

REQUIRED_CANDIDATE_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "manifest.json",
)

PROBE_TEXT = "Ștefan a plătit 1234 lei în 2026, cu <think> în text."
PROBE_MESSAGES = [{"role": "user", "content": "Salut, ce mai faci?"}]


class FreezeError(Exception):
    """Raised when a tokenizer candidate fails a freeze precondition or validation check."""


def _load_json(path: Path, label: str) -> dict:
    if not path.is_file():
        raise FreezeError(f"{label} not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise FreezeError(f"could not read {label} ({path}): {e}") from e
    if not isinstance(data, dict):
        raise FreezeError(f"{label} must be a JSON object: {path}")
    return data


def resolve_candidate(candidate: str, candidates_root: Path = Path("artifacts/tokenizers")) -> tuple[str, Path]:
    """Resolve a candidate path or canonical name to `(canonical_name, directory_path)`."""
    as_path = Path(candidate)
    if as_path.is_dir():
        return as_path.name, as_path
    under_root = candidates_root / candidate
    if under_root.is_dir():
        return under_root.name, under_root
    raise FreezeError(f"candidate directory not found: {candidate} (also checked {under_root})")


def find_gate_entry(gate: dict, candidate_name: str, candidate_path: Path | None = None) -> tuple[str, dict] | None:
    """Find a candidate entry in `gate['tokenizers']` by exact key or canonical basename."""
    tokenizers = gate.get("tokenizers")
    if not isinstance(tokenizers, dict):
        return None
    exact_keys: list[str] = []
    if candidate_path is not None:
        exact_keys.append(str(candidate_path))
        exact_keys.append(rel_path(candidate_path))
    exact_keys.append(candidate_name)
    for key in exact_keys:
        if key in tokenizers and isinstance(tokenizers[key], dict):
            return key, tokenizers[key]
    matches = [
        (k, v)
        for k, v in tokenizers.items()
        if isinstance(v, dict) and Path(k).name == candidate_name
    ]
    if not matches:
        return None
    cand_matches = [(k, v) for k, v in matches if v.get("role") == "candidate"]
    return cand_matches[0] if cand_matches else matches[0]


def _existing_frozen_dirs(out_root: Path) -> list[Path]:
    if not out_root.is_dir():
        return []
    return sorted(p for p in out_root.iterdir() if p.is_dir() and not p.name.startswith("."))


def _verify_hf_parity(src_dir: Path, dst_dir: Path) -> None:
    from transformers import AutoTokenizer

    src_hf = AutoTokenizer.from_pretrained(str(src_dir))
    dst_hf = AutoTokenizer.from_pretrained(str(dst_dir))
    if src_hf.encode(PROBE_TEXT, add_special_tokens=False) != dst_hf.encode(PROBE_TEXT, add_special_tokens=False):
        raise FreezeError("AutoTokenizer encoding changed after tokenizer_config.json compatibility rewrite")
    src_chat = src_hf.apply_chat_template(PROBE_MESSAGES, tokenize=False, add_generation_prompt=True)
    dst_chat = dst_hf.apply_chat_template(PROBE_MESSAGES, tokenize=False, add_generation_prompt=True)
    if src_chat != dst_chat:
        raise FreezeError("AutoTokenizer chat template rendering changed after compatibility rewrite")


def freeze_tokenizer(
    candidate: str,
    *,
    status: str = "provisional",
    exp2_path: Path = Path("reports/exp2/bpb.json"),
    gate_path: Path = Path("reports/tokenizer/gate.json"),
    out_root: Path = Path("tokenizer/frozen"),
    candidates_root: Path = Path("artifacts/tokenizers"),
    replace: bool = False,
    allow_split: bool = False,
    run_argv: list[str] | None = None,
) -> tuple[Path, dict]:
    """Validate and freeze `candidate` into `out_root / <canonical_name>`."""
    if status not in ("provisional", "final"):
        raise FreezeError(f"invalid status {status!r}; expected 'provisional' or 'final'")

    cand_name, cand_dir = resolve_candidate(candidate, candidates_root=candidates_root)
    exp2 = _load_json(exp2_path, "exp2 report")
    gate = _load_json(gate_path, "gate report")

    if exp2.get("for_report") is False:
        raise FreezeError(f"exp2 report {exp2_path} is marked for_report=false")
    not_for_gate = gate.get("not_for_gate")
    if not_for_gate:
        raise FreezeError(f"gate report {gate_path} is marked not_for_gate: {not_for_gate}")

    choice = exp2.get("choice")
    if not isinstance(choice, dict) or not choice.get("candidate"):
        raise FreezeError(f"exp2 report {exp2_path} does not name choice.candidate")
    chosen_name = Path(str(choice["candidate"])).name
    if cand_name != chosen_name:
        raise FreezeError(f"candidate {cand_name!r} does not match exp2 choice {chosen_name!r}")

    gate_match = find_gate_entry(gate, cand_name, cand_dir)
    if gate_match is None:
        raise FreezeError(f"candidate {cand_name!r} not found in gate report {gate_path}")
    _, gate_entry = gate_match
    if gate_entry.get("pass") is not True:
        reasons = gate_entry.get("fail_reasons") or []
        suffix = f" ({'; '.join(reasons)})" if reasons else ""
        raise FreezeError(f"candidate {cand_name!r} did not pass the tokenizer gate{suffix}")

    needs_ratification = bool(choice.get("needs_team_ratification", exp2.get("needs_team_ratification", False)))
    if needs_ratification and not allow_split:
        raise FreezeError(
            "exp2 domains split and require team ratification; "
            "rerun with --allow-split / --ratified after ratification"
        )

    existing = _existing_frozen_dirs(out_root)
    if existing and not replace:
        names = ", ".join(p.name for p in existing)
        raise FreezeError(f"{out_root} already contains frozen tokenizer(s) ({names}); pass --replace to replace")

    missing = [name for name in REQUIRED_CANDIDATE_FILES if not (cand_dir / name).is_file()]
    if missing:
        raise FreezeError(f"candidate {cand_dir} is missing required file(s): {', '.join(missing)}")

    try:
        tok = Tokenizer.from_file(str(cand_dir / "tokenizer.json"))
        check_special_ids(tok)
        check_tokenizer_dir(cand_dir, require_compat=False)
    except Exception as e:
        raise FreezeError(f"source candidate validation failed: {e}") from e

    # Record git/environment state BEFORE creating tmp_dir inside the repo so git.dirty is accurate.
    run = run_record(argv=run_argv)

    out_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_root / f".{cand_name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    try:
        for fname in ("tokenizer.json", "chat_template.jinja", "manifest.json"):
            shutil.copy2(cand_dir / fname, tmp_dir / fname)

        raw_cfg = json.loads((cand_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        compat_cfg = normalize_tokenizer_config_for_compat(raw_cfg)
        (tmp_dir / "tokenizer_config.json").write_text(
            json.dumps(compat_cfg, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        try:
            check_tokenizer_dir(tmp_dir, require_compat=True)
        except Exception as e:
            raise FreezeError(f"frozen tokenizer validation failed: {e}") from e
        _verify_hf_parity(cand_dir, tmp_dir)

        tok_sha = file_sha256(tmp_dir / "tokenizer.json")
        frozen = {
            "name": cand_name,
            "status": status,
            "tokenizer_json_sha256": tok_sha,
            "vocab_size": tok.get_vocab_size(),
            "special_tokens": {t: i for i, t in enumerate(special_tokens())},
            "gate_path": rel_path(gate_path),
            "gate_sha256": file_sha256(gate_path),
            "exp2_path": rel_path(exp2_path),
            "exp2_sha256": file_sha256(exp2_path),
            "ratified_split": bool(needs_ratification and allow_split),
            "files": {fname: file_sha256(tmp_dir / fname) for fname in REQUIRED_CANDIDATE_FILES},
            "run": run,
        }
        (tmp_dir / "FROZEN.json").write_text(
            json.dumps(frozen, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        target_dir = out_root / cand_name
        if replace:
            for old in existing:
                shutil.rmtree(old)
        os.replace(tmp_dir, target_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return target_dir, frozen


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", required=True, help="Candidate path or canonical name (e.g. bpe-64k-ro70)")
    ap.add_argument("--status", choices=("provisional", "final"), default="provisional", help="Freeze status")
    ap.add_argument("--exp2", type=Path, default=Path("reports/exp2/bpb.json"), help="Experiment 2 BPB report JSON")
    ap.add_argument("--gate", type=Path, default=Path("reports/tokenizer/gate.json"), help="Tokenizer gate report JSON")
    ap.add_argument("--out-root", type=Path, default=Path("tokenizer/frozen"), help="Root dir for frozen tokenizer")
    ap.add_argument(
        "--candidates-root",
        type=Path,
        default=Path("artifacts/tokenizers"),
        help="Directory searched when --candidate is a canonical name",
    )
    ap.add_argument("--replace", action="store_true", help="Replace any existing frozen tokenizer in --out-root")
    ap.add_argument(
        "--allow-split",
        "--ratified",
        action="store_true",
        dest="allow_split",
        help="Allow freezing a split-domain Exp 2 decision after team ratification",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_argv = sys.argv if argv is None else [sys.argv[0], *argv]
    try:
        _, frozen = freeze_tokenizer(
            args.candidate,
            status=args.status,
            exp2_path=args.exp2,
            gate_path=args.gate,
            out_root=args.out_root,
            candidates_root=args.candidates_root,
            replace=args.replace,
            allow_split=args.allow_split,
            run_argv=run_argv,
        )
    except FreezeError as e:
        sys.exit(f"error: {e}")
    print(f"FROZEN_SHA256={frozen['tokenizer_json_sha256']}")


if __name__ == "__main__":
    main()
