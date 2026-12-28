"""Tokenize a document stream into raw nanotron token shards (roadmap M2, spec 003).

    uv run python train/tokenize.py \
        --stream outputs/streams/exp2 \
        --tokenizer artifacts/tokenizers/bpe-64k-ro70 \
        --out outputs/shards/exp2/bpe-64k-ro70

Writes <out>/tokens.ds (<u2 for vocab_size <= 65536, else <u4) and <out>/manifest.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    # Running `python train/tokenize.py` puts `train/` on sys.path[0], which shadows stdlib `tokenize`
    # (imported by linecache -> inspect -> numpy). Drop that entry before importing rai.shards.
    here = str(Path(__file__).resolve().parent)
    sys.path = [p for p in sys.path if p != here]

    from rai.shards import ShardError, write_shards

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stream", type=Path, required=True, help="stream directory containing stream-*.parquet")
    ap.add_argument("--tokenizer", type=Path, required=True, help="tokenizer directory containing tokenizer.json")
    ap.add_argument("--out", type=Path, required=True, help="output shard directory")
    ap.add_argument("--max-docs", type=int, default=None, help="tokenize only the first N documents (smoke runs)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing --out")
    args = ap.parse_args(argv)
    if args.out.exists() and not args.overwrite:
        print(f"error: {args.out} exists; pass --overwrite to replace it", file=sys.stderr)
        return 1
    try:
        m = write_shards(args.stream, args.tokenizer, args.out, max_docs=args.max_docs)
    except (ShardError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(
        f"{m['docs']:,} docs, {m['tokens']:,} tokens "
        f"(vocab={m['vocab_size']}, {m['token_size_in_bytes']}B/tok) -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
