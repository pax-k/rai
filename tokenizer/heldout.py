"""Build the tokenizer's held-out set (ADR 0002; specs/001-tokenizer-candidates).

    uv run python tokenizer/heldout.py configs/tokenizer/heldout.yaml

Domains with `commit: true` (Wikipedia, Wikisource) go to eval/tokenizer/, the rest to
artifacts/heldout/; each directory gets a manifest.json. Fails if a domain has no licence or fewer
than min_chars characters.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from rai.tokenizer_sample import HeldoutError, build_heldout


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--out-public", type=Path, default=Path("eval/tokenizer"))
    ap.add_argument("--out-private", type=Path, default=Path("artifacts/heldout"))
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    try:
        summary = build_heldout(cfg, args.out_public, args.out_private)
    except (HeldoutError, FileNotFoundError) as e:
        sys.exit(f"error: {e}")
    for domain, e in summary.items():
        print(f"{domain:6} {e['docs']:>7,} docs {e['chars']:>12,} chars -> {e['path']}")


if __name__ == "__main__":
    main()
