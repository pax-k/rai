"""Validate a training-mix config and print token budgets per source.

    uv run python data/mix.py configs/mix/prototype.yaml

When a source has `available_tokens`, also prints how many times it is
repeated (epochs); about 4 is the useful limit.
"""

from __future__ import annotations

import argparse
from collections import defaultdict

from rai.mix import budgets, load_mix, romanian_share


def fmt(n: float) -> str:
    return f"{n / 1e9:.2f}B"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--release", action="store_true", help="Fail if any source has verified: false (roadmap S6)")
    args = ap.parse_args(argv)
    cfg = load_mix(args.config, release=args.release)

    print(f"total: {fmt(float(cfg['total_tokens']))} tokens\n")
    for stage, st in cfg["stages"].items():
        print(f"stage {stage}: {st['fraction_of_tokens']:.0%} of tokens, "
              f"{romanian_share(st['shares']):.0%} Romanian")
    if "tokenizer_sample" in cfg:
        print(f"tokenizer sample: {romanian_share(cfg['tokenizer_sample']['shares']):.1%} Romanian")

    per_source: dict[str, float] = defaultdict(float)
    print("\n| stage | source | share | tokens |\n|---|---|---:|---:|")
    for b in budgets(cfg):
        per_source[b.source] += b.tokens
        print(f"| {b.stage} | {b.source} | {b.share:.0%} | {fmt(b.tokens)} |")

    print("\n| source | tokens | available | epochs | licence verified |\n|---|---:|---:|---:|---|")
    for name, tokens in per_source.items():
        src = cfg["sources"][name]
        avail = src.get("available_tokens")
        epochs = f"{tokens / float(avail):.1f}" if avail else "?"
        warn = " ⚠" if avail and tokens / float(avail) > 4 else ""
        print(f"| {name} | {fmt(tokens)} | {fmt(float(avail)) if avail else '?'} | {epochs}{warn} "
              f"| {'yes' if src.get('verified') else 'no'} |")


if __name__ == "__main__":
    main()
