"""CLI: build an opaque, raw-text-free blind decontamination index (.blind_index.json) for G4 eval sets.

Allows G4 / evaluation maintainers to publish hashed exact-conversation, normalized-prompt, and
exact + diacritic-folded word n-gram digests so contributors and training pipelines can check
for benchmark contamination without accessing raw private test items.

Usage:
    uv run python posttrain/build_decontam_index.py \
        --input eval/private/ro_gsm8k.jsonl \
        --text-keys question answer \
        --n 13 --min-words 6 \
        --out outputs/decontam/ro_gsm8k.blind_index.json
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

from rai.posttrain.quality import BlindDecontamIndex, QualityConfigError


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build an opaque blind decontamination index from eval JSONL files.")
    ap.add_argument(
        "--input",
        dest="inputs",
        action="append",
        required=True,
        metavar="PATH_OR_GLOB",
        help="Input evaluation JSONL path or glob pattern (repeatable)",
    )
    ap.add_argument(
        "--text-keys",
        nargs="+",
        default=None,
        help="JSON keys to concatenate for non-chat benchmark items (default: all string fields)",
    )
    ap.add_argument("--messages-key", default="messages", help="Chat messages key if items are conversations")
    ap.add_argument("--source-name", default=None, help="Optional source label stored in index metadata")
    ap.add_argument("--n", type=int, default=13, help="Word n-gram size (default: 13)")
    ap.add_argument("--min-words", type=int, default=6, help="Minimum words for short-item hashing (default: 6)")
    ap.add_argument("--salt", default="", help="Optional secret salt (leave empty for public community G4 index)")
    ap.add_argument("--out", type=Path, required=True, help="Output .blind_index.json path")
    args = ap.parse_args(argv)

    matched: list[Path] = []
    for pat in args.inputs:
        hits = sorted(glob.glob(pat, recursive=True))
        if not hits and Path(pat).is_file():
            hits = [pat]
        if not hits:
            print(f"No files matched input: {pat}", file=sys.stderr)
            return 2
        matched.extend(Path(h) for h in hits)

    try:
        idx = BlindDecontamIndex(n=args.n, min_words=args.min_words, salt=args.salt)
        for path in matched:
            idx.add_jsonl(
                path,
                text_keys=args.text_keys,
                messages_key=args.messages_key,
                source_name=args.source_name or path.stem,
            )
        idx.save(args.out)
    except (OSError, ValueError, QualityConfigError) as exc:
        print(f"Failed to build blind index: {exc}", file=sys.stderr)
        return 2

    summary = {
        "output": str(args.out),
        "n": idx.n,
        "min_words": idx.min_words,
        "salt_id": idx.salt_id,
        "sources": idx.sources,
        "conversation_hashes": len(idx.conversation_hashes),
        "prompt_hashes": len(idx.prompt_hashes),
        "exact_ngram_buckets": {str(k): len(v) for k, v in sorted(idx.exact_ngrams.items())},
        "folded_ngram_buckets": {str(k): len(v) for k, v in sorted(idx.folded_ngrams.items())},
    }
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
