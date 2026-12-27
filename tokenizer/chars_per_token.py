"""Compare tokenizers on Romanian text: characters per token, round trip, diacritics.

Each --tokenizer is a local dir/tokenizer.json or a Hugging Face model id
(gated ones such as meta-llama/Meta-Llama-3-8B need `hf auth login`).

    uv run python tokenizer/chars_per_token.py \
        --texts "eval/tokenizer/wiki/*.txt" "eval/tokenizer/legal/*.txt" "eval/tokenizer/books/*.txt" \
        --tokenizer artifacts/tokenizers/bpe-64k artifacts/tokenizers/bpe-96k \
                    meta-llama/Meta-Llama-3-8B google/gemma-3-4b-pt utter-project/EuroLLM-9B

These three baselines and three registers are the April gate's tokenizer
condition (ADR 0006); web text is measured separately and not gated.

Our tokenizers normalise (NFC, cedilla -> comma-below), so texts are
normalised before scoring to keep the comparison fair to every tokenizer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rollm.io import iter_texts
from rollm.text import RO_DIACRITICS, normalize


def load(name: str):
    from tokenizers import Tokenizer

    p = Path(name)
    if p.is_file():
        return Tokenizer.from_file(str(p))
    if (p / "tokenizer.json").is_file():
        return Tokenizer.from_file(str(p / "tokenizer.json"))
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name).backend_tokenizer


def score(tok, texts: list[str]) -> dict:
    chars = nbytes = ntok = roundtrip_fail = 0
    dia_in = dia_out = 0
    for t in texts:
        enc = tok.encode(t, add_special_tokens=False)
        dec = tok.decode(enc.ids, skip_special_tokens=True)
        chars += len(t)
        nbytes += len(t.encode("utf-8"))
        ntok += len(enc.ids)
        roundtrip_fail += dec != t
        dia_in += sum(c in RO_DIACRITICS for c in t)
        dia_out += sum(c in RO_DIACRITICS for c in dec)
    return {
        "docs": len(texts),
        "tokens": ntok,
        "chars_per_token": chars / ntok if ntok else 0.0,
        "bytes_per_token": nbytes / ntok if ntok else 0.0,
        "roundtrip_failures": roundtrip_fail,
        "diacritics_kept": dia_out / dia_in if dia_in else 1.0,
        "vocab_size": tok.get_vocab_size(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", nargs="+", required=True)
    ap.add_argument("--tokenizer", nargs="+", required=True)
    ap.add_argument("--max-docs", type=int, default=None)
    ap.add_argument("--json", type=Path, default=None, help="also write results here")
    args = ap.parse_args()

    texts = [normalize(t) for t in iter_texts(args.texts)][: args.max_docs]
    rows = {name: score(load(name), texts) for name in args.tokenizer}

    base = max(rows.values(), key=lambda r: r["tokens"])["tokens"]
    print(f"{len(texts)} docs, {sum(map(len, texts)):,} chars\n")
    print("| tokenizer | vocab | chars/token | bytes/token | tokens vs worst | round-trip fails | diacritics kept |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, r in sorted(rows.items(), key=lambda kv: -kv[1]["chars_per_token"]):
        print(
            f"| {name} | {r['vocab_size']:,} | {r['chars_per_token']:.3f} | {r['bytes_per_token']:.3f} "
            f"| {r['tokens'] / base - 1:+.1%} | {r['roundtrip_failures']} | {r['diacritics_kept']:.4f} |"
        )
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
