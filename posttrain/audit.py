"""CLI: read-only, content-minimizing Romanian SFT dataset audit (interop with sft-quality-toolkit).

Exit codes (matching `sft-quality-toolkit/DESIGN.md`):
    0  no errors (and no warnings when --fail-on-warning is set)
    1  quality/schema/overlap findings reported
    2  CLI, configuration, or I/O error
    3  unexpected tool defect

Usage:
    uv run python posttrain/audit.py TRAIN.jsonl [--eval EVAL.jsonl] [--blind-index G4.blind_index.json]
    uv run python posttrain/audit.py PILOT.jsonl --pilot-rubric --near-dedup --fail-on-warning
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
import traceback
from pathlib import Path
from typing import TextIO

from rai.posttrain.quality import (
    MAX_FINDINGS_PER_CODE,
    MAX_LINE_BYTES,
    TOOLKIT_QUALITY_VERSION,
    PilotRubricConfig,
    QualityConfigError,
    audit_sft_jsonl,
)


def _stream_is_input(stream: TextIO, paths: list[Path]) -> bool:
    try:
        out_stat = os.fstat(stream.fileno())
    except (OSError, ValueError):
        return False
    for path in paths:
        try:
            if stat.S_ISREG(out_stat.st_mode) and os.path.samestat(out_stat, path.stat()):
                return True
        except (OSError, ValueError):
            continue
    return False


def _path_is_input(target: Path, inputs: list[Path]) -> bool:
    for inp in inputs:
        try:
            if target.exists() and inp.exists() and target.samefile(inp):
                return True
        except OSError:
            continue
    return False


def main(argv: list[str] | None = None) -> int:
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")  # noqa: SIM115

    ap = argparse.ArgumentParser(
        description="Read-only, content-minimizing Romanian SFT dataset audit (stdlib-only engine)."
    )
    ap.add_argument("train", type=Path, help="UTF-8 JSONL training file")
    ap.add_argument("--eval", dest="evaluation", type=Path, default=None, help="Optional held-out evaluation JSONL")
    ap.add_argument(
        "--blind-index",
        action="append",
        default=[],
        type=Path,
        metavar="PATH",
        help="Opaque G4 .blind_index.json file for private eval overlap checks (repeatable)",
    )
    ap.add_argument("--messages-key", default="messages", help="Top-level conversation list field (default: messages)")
    ap.add_argument(
        "--require-field",
        action="append",
        default=[],
        metavar="NAME",
        help="Require a non-empty top-level field (repeatable)",
    )
    ap.add_argument(
        "--strict-three-role",
        action="store_true",
        help="Restrict roles to system/user/assistant with strict alternation (v0.1.2 compatibility)",
    )
    ap.add_argument("--no-pii", action="store_true", help="Disable read-only Romanian PII screening")
    ap.add_argument("--pii-as-error", action="store_true", help="Report Romanian PII hits as errors instead of warnings")
    ap.add_argument(
        "--min-diacritic-rate",
        type=float,
        default=0.01,
        help="Minimum Romanian diacritic rate before warning (set < 0 to disable; default: 0.01)",
    )
    ap.add_argument(
        "--min-diacritic-letters",
        type=int,
        default=80,
        help="Minimum alphabetic characters required before checking diacritic rate (default: 80)",
    )
    ap.add_argument(
        "--blind-salt",
        default="",
        help="Optional secret salt matching salted .blind_index.json files",
    )
    ap.add_argument("--pilot-rubric", action="store_true", help="Enforce Karina Issue #2 pilot metadata & review rubric")
    ap.add_argument("--allow-fixtures", action="store_true", help="Allow synthetic_software_fixture under --pilot-rubric")
    ap.add_argument("--min-reviewers", type=int, default=1, help="Minimum reviewers for accepted status under --pilot-rubric")
    ap.add_argument("--near-dedup", action="store_true", help="Enable pure-Python MinHashLSH near-duplicate flagging")
    ap.add_argument("--near-dedup-threshold", type=float, default=0.8, help="MinHash Jaccard threshold (default: 0.8)")
    ap.add_argument("--decontam-n", type=int, default=13, help="Word n-gram size for cross-split overlap (default: 13)")
    ap.add_argument("--decontam-min-words", type=int, default=6, help="Min words for short-item overlap (default: 6)")
    ap.add_argument("--fail-on-warning", action="store_true", help="Return exit 1 also for warnings")
    ap.add_argument("--max-findings-per-code", type=int, default=MAX_FINDINGS_PER_CODE, metavar="N")
    ap.add_argument("--max-line-bytes", type=int, default=MAX_LINE_BYTES, metavar="N")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON report output path (default: stdout)")
    ap.add_argument("--version", action="version", version=TOOLKIT_QUALITY_VERSION)
    args = ap.parse_args(argv)

    input_paths = [p for p in (args.train, args.evaluation, *args.blind_index) if p is not None]
    if _stream_is_input(sys.stderr, input_paths):
        return 2

    try:
        if args.out is not None and _path_is_input(args.out, input_paths):
            raise QualityConfigError("--out cannot point to an input file.")
        if args.out is None:
            if sys.stdout is None:
                raise QualityConfigError("standard output is closed.")
            if _stream_is_input(sys.stdout, input_paths):
                raise QualityConfigError("standard output is redirected to an input file.")

        rubric_cfg = (
            PilotRubricConfig(
                allow_fixtures=args.allow_fixtures,
                min_reviewers_for_accepted=args.min_reviewers,
            )
            if args.pilot_rubric
            else None
        )

        min_diacritic_rate = None if args.min_diacritic_rate < 0 else args.min_diacritic_rate

        result = audit_sft_jsonl(
            args.train,
            args.evaluation,
            blind_indexes=args.blind_index,
            blind_salt=args.blind_salt,
            messages_key=args.messages_key,
            required_fields=args.require_field,
            strict_three_role=args.strict_three_role,
            check_pii=not args.no_pii,
            pii_as_error=args.pii_as_error,
            min_diacritic_rate=min_diacritic_rate,
            min_diacritic_letters=args.min_diacritic_letters,
            near_dedup=args.near_dedup,
            near_dedup_threshold=args.near_dedup_threshold,
            decontam_n=args.decontam_n,
            decontam_min_words=args.decontam_min_words,
            pilot_rubric=rubric_cfg,
            max_findings_per_code=args.max_findings_per_code,
            max_line_bytes=args.max_line_bytes,
        )
        report = json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True, allow_nan=False)
    except (OSError, QualityConfigError) as exc:
        print(f"Audit could not run: {exc}", file=sys.stderr)
        return 2
    except MemoryError:
        print("Audit could not run: out of memory.", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 3

    try:
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(report + "\n", encoding="utf-8")
        else:
            print(report, flush=True)
    except OSError as exc:
        print(f"Report could not be written: {exc}", file=sys.stderr)
        return 2

    summary = result["summary"]
    return int(bool(summary["errors"] or (args.fail_on_warning and summary["warnings"])))


if __name__ == "__main__":
    raise SystemExit(main())
