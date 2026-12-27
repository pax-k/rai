"""Tokenizer gate report: characters per token per domain, against the baselines (ADR 0002, ADR 0006).

Each --tokenizer is a local dir/tokenizer.json; each --baseline or --reference may also be a Hugging
Face model id (gated ones such as meta-llama/Meta-Llama-3-8B need `hf auth login`).

    uv run python tokenizer/chars_per_token.py \
        --domain "wiki=eval/tokenizer/wiki.jsonl" "books=eval/tokenizer/books.jsonl" \
                 "legal=artifacts/heldout/legal.jsonl" "web=artifacts/heldout/web.jsonl" \
                 "en=artifacts/heldout/en.jsonl" \
        --tokenizer artifacts/tokenizers/bpe-*-ro* \
        --json reports/tokenizer/gate.json --markdown reports/tokenizer/gate.md

wiki, legal and books form the curated set the gate is measured on; other domains are reported, not
gated. Literal special-token strings in the texts are encoded as ordinary text by every tokenizer.
Texts are normalised (NFC, cedilla -> comma-below) before scoring, so the comparison is fair to every
tokenizer. Exit 2 if a baseline cannot be loaded.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rai.io import iter_texts
from rai.text import normalize
from rai.tokenizer_gate import GATE, gate_report, render_markdown

BASELINES = ["meta-llama/Meta-Llama-3-8B", "google/gemma-3-4b-pt", "utter-project/EuroLLM-9B"]


def load(name: str):
    from tokenizers import Tokenizer

    p = Path(name)
    if p.is_file():
        return Tokenizer.from_file(str(p))
    if (p / "tokenizer.json").is_file():
        return Tokenizer.from_file(str(p / "tokenizer.json"))
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name).backend_tokenizer


def load_all(names: list[str], role: str) -> dict:
    out = {}
    for n in names:
        try:
            out[n] = load(n)
        except Exception as e:  # noqa: BLE001 - any load failure stops the report
            sys.stderr.write(
                f"error: cannot load {role} tokenizer {n!r} ({type(e).__name__}: {e}).\n"
                "For a gated Hugging Face model, run `hf auth login` and accept its licence on the Hub.\n"
            )
            sys.exit(2)
    return out


def parse_domains(specs: list[str], texts: list[str] | None, max_docs: int | None) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for s in specs:
        name, sep, pattern = s.partition("=")
        if not sep or not name or not pattern:
            sys.exit(f"error: --domain expects NAME=GLOB, got {s!r}")
        groups.setdefault(name, []).append(pattern)
    if texts:
        groups.setdefault("all", []).extend(texts)
    if not groups:
        sys.exit("error: give --domain NAME=GLOB or --texts")
    return {d: [normalize(t) for t in iter_texts(p)][:max_docs] for d, p in groups.items()}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", nargs="+", default=[], help="NAME=GLOB, repeatable")
    ap.add_argument("--texts", nargs="+", default=None, help="one domain named 'all'")
    ap.add_argument("--tokenizer", nargs="+", required=True, help="candidates")
    ap.add_argument("--baseline", nargs="*", default=BASELINES)
    ap.add_argument("--reference", nargs="*", default=[], help="reported, not gated (e.g. Neurograf's 80k)")
    ap.add_argument("--gate", type=float, default=GATE)
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--max-docs", type=int, default=None)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--markdown", type=Path, default=None)
    args = ap.parse_args(argv)

    domains = parse_domains(args.domain, args.texts, args.max_docs)
    candidates = load_all(args.tokenizer, "candidate")
    baselines = load_all(args.baseline, "baseline")
    references = load_all(args.reference, "reference")
    report = gate_report(candidates, baselines, references, domains, args.gate, args.resamples)
    report["inputs"] = {"domains": args.domain, "texts": args.texts, "max_docs": args.max_docs}
    md = render_markdown(report)
    print(md)
    for path, content in ((args.json, json.dumps(report, indent=2, ensure_ascii=False)), (args.markdown, md)):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content + ("\n" if not content.endswith("\n") else ""))


if __name__ == "__main__":
    main()
