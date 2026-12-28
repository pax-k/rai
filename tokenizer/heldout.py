"""Build the tokenizer's held-out set (ADR 0002; specs/001-tokenizer-candidates).

    uv run python tokenizer/heldout.py configs/tokenizer/heldout.yaml

Domains with `commit: true` (Wikipedia, Wikisource) go to eval/tokenizer/, the rest to
artifacts/heldout/; both directories get the same manifest.json, describing every domain. Nothing is
written if a domain has no source, licence or files, a glob that matches nothing, a duplicate ID or fewer than min_chars
characters. Texts are normalised and CNP-masked; url and title are kept for attribution.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from rai.manifest import config_record, run_record
from rai.tokenizer_sample import HeldoutError, build_heldout


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--out-public", type=Path, default=Path("eval/tokenizer"))
    ap.add_argument("--out-private", type=Path, default=Path("artifacts/heldout"))
    args = ap.parse_args(argv)
    try:
        cfg = yaml.safe_load(args.config.read_text())
        run = run_record(config=config_record(args.config))
        summary = build_heldout(cfg, args.out_public, args.out_private, run=run)
    except (OSError, yaml.YAMLError, HeldoutError) as e:
        sys.exit(f"error: {e}")
    for domain, e in summary.items():
        print(f"{domain:6} {e['docs']:>7,} docs {e['chars']:>12,} chars -> {e['path']}")


if __name__ == "__main__":
    main()
