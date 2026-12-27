"""Train a byte-level BPE tokenizer for Romanian (ADR 0002).

Keeps case and every diacritic; NFC + cedilla -> comma-below; single digits.
The 128 special tokens and the chat template live in rollm.tokenization.
The training sample is mixed by characters: --ro-share of Romanian text, the
rest from --other files (English, code and maths), so the vocabulary matches the
model's data mix.

    uv run python tokenizer/train.py \
        --ro "outputs/sample/filtered/**/*.parquet" \
        --other "corpora/en/*.parquet" \
        --vocab-size 64000 96000 128000 \
        --max-chars 2e9 --out artifacts/tokenizers
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Iterator
from pathlib import Path

from tokenizers import pre_tokenizers, trainers

from rollm.io import iter_texts
from rollm.tokenization import build_tokenizer, save_hf, special_tokens


def take_chars(texts: Iterator[str], budget: int) -> Iterator[str]:
    used = 0
    for t in texts:
        if used >= budget:
            return
        yield t
        used += len(t)


def mixed_sample(ro: list[str], other: list[str] | None, ro_share: float, max_chars: int):
    ro_budget = int(max_chars * (ro_share if other else 1.0))
    ro_iter = take_chars(iter_texts(ro), ro_budget)
    if not other:
        yield from ro_iter
        return
    other_iter = take_chars(iter_texts(other), max_chars - ro_budget)
    # Interleave so a truncated run still sees both.
    for a, b in itertools.zip_longest(ro_iter, other_iter):
        if a is not None:
            yield a
        if b is not None:
            yield b


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ro", nargs="+", required=True, help="Romanian files/globs")
    ap.add_argument("--other", nargs="*", default=None, help="non-Romanian files/globs")
    ap.add_argument("--ro-share", type=float, default=0.475, help="Romanian share by characters")
    ap.add_argument("--vocab-size", type=int, nargs="+", default=[64000])
    ap.add_argument("--max-chars", type=float, default=1e9)
    ap.add_argument("--min-frequency", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path("artifacts/tokenizers"))
    args = ap.parse_args()

    for vs in args.vocab_size:
        tok = build_tokenizer()
        trainer = trainers.BpeTrainer(
            vocab_size=vs,
            min_frequency=args.min_frequency,
            special_tokens=special_tokens(),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=True,
        )
        sample = mixed_sample(args.ro, args.other, args.ro_share, int(args.max_chars))
        tok.train_from_iterator(sample, trainer=trainer)

        out = args.out / f"bpe-{vs // 1000}k"
        out.mkdir(parents=True, exist_ok=True)
        tok.save(str(out / "tokenizer.json"))
        save_hf(tok, out)
        (out / "train_args.json").write_text(
            json.dumps({k: str(v) for k, v in vars(args).items()} | {"vocab_size": vs}, indent=2)
        )
        print(f"saved {out} ({tok.get_vocab_size()} tokens)")


if __name__ == "__main__":
    main()
