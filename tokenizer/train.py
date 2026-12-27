"""Train byte-level BPE tokenizer candidates for Romanian (ADR 0002; specs/001-tokenizer-candidates).

Keeps case and every diacritic; NFC + cedilla -> comma-below; single digits.
The 128 special tokens and the chat template live in rai.tokenization.
The training sample is mixed by characters: --ro-share of Romanian text, the
rest from --other files (English, code and maths), so the vocabulary matches the
model's data mix. The Romanian part passes a script, language-ID and stop-word
filter, and held-out text (--heldout) is kept out of both parts.

One candidate per (vocabulary size, Romanian share), named bpe-<size>k-ro<share>,
each with a manifest.json:

    uv run python tokenizer/train.py \
        --ro "outputs/sample/capped/**/*.parquet" \
        --other "corpora/other/*.parquet" \
        --vocab-size 64000 96000 128000 --ro-share 0.475 0.7 \
        --heldout eval/tokenizer artifacts/heldout \
        --max-chars 2e9 --out artifacts/tokenizers
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from tokenizers import pre_tokenizers, trainers

from rai.io import expand
from rai.tokenization import N_SPECIAL, build_tokenizer, save_hf, special_tokens
from rai.tokenizer_sample import (
    FilterSettings,
    HeldoutExcluder,
    SampleError,
    SampleStats,
    build_sample,
    file_sha256,
    git_commit,
    heldout_texts,
)


def candidate_name(vocab_size: int, ro_share: float) -> str:
    return f"bpe-{vocab_size // 1000}k-ro{round(ro_share * 100)}"


def check_special_ids(tok) -> None:
    for i, t in enumerate(special_tokens()):
        if tok.token_to_id(t) != i:
            raise SystemExit(f"error: special token {t} has ID {tok.token_to_id(t)}, expected {i}")


def train_one(args, vs: int, share: float, settings: FilterSettings, excluder, hashes: dict) -> Path:
    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vs,
        min_frequency=args.min_frequency,
        special_tokens=special_tokens(),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=not args.quiet,
    )
    stats = SampleStats()
    sample = build_sample(args.ro, args.other, share, int(args.max_chars), settings, excluder, stats)
    tok.train_from_iterator(sample, trainer=trainer)
    check_special_ids(tok)

    out = args.out / candidate_name(vs, share)
    out.mkdir(parents=True, exist_ok=True)
    tok.save(str(out / "tokenizer.json"))
    save_hf(tok, out)
    manifest = {
        "name": out.name,
        "vocab_size": tok.get_vocab_size(),
        "vocab_size_requested": vs,
        "ro_share": share,
        "min_frequency": args.min_frequency,
        "max_chars": int(args.max_chars),
        "seed": None,  # BPE training is deterministic for a fixed input order
        "commit": git_commit(),
        "sources": hashes,
        "chars": dict(stats.chars),
        "filter": {"settings": asdict(settings), "counts": dict(stats.filter)},
        "heldout": {"dirs": [str(d) for d in args.heldout], "dropped": stats.heldout_dropped},
        "special_tokens": N_SPECIAL,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"saved {out} ({tok.get_vocab_size()} tokens; {dict(stats.chars)}; filter {dict(stats.filter)})")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ro", nargs="+", required=True, help="Romanian files/globs (filtered)")
    ap.add_argument("--other", nargs="*", default=None, help="non-Romanian files/globs")
    ap.add_argument("--ro-share", type=float, nargs="+", default=[0.475], help="Romanian share(s) by characters")
    ap.add_argument("--vocab-size", type=int, nargs="+", default=[64000])
    ap.add_argument("--heldout", type=Path, nargs="*", default=[], help="held-out dirs (*.jsonl) kept out of the sample")
    ap.add_argument("--max-non-latin", type=float, default=FilterSettings.max_non_latin)
    ap.add_argument("--min-lid-score", type=float, default=FilterSettings.min_lid_score)
    ap.add_argument("--min-stop-share", type=float, default=FilterSettings.min_stop_share)
    ap.add_argument("--max-chars", type=float, default=1e9)
    ap.add_argument("--min-frequency", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path("artifacts/tokenizers"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    settings = FilterSettings(args.max_non_latin, args.min_lid_score, args.min_stop_share)
    held = heldout_texts(args.heldout)
    if args.heldout and not held:
        sys.exit(f"error: no held-out texts found in {[str(d) for d in args.heldout]}")
    excluder = HeldoutExcluder(held) if held else None
    hashes = {
        "ro": {p: file_sha256(p) for p in expand(args.ro)},
        "other": {p: file_sha256(p) for p in expand(args.other)} if args.other else {},
    }
    # Without --other the sample is Romanian only, whatever --ro-share says.
    shares = args.ro_share if args.other else [1.0]
    for share in dict.fromkeys(shares):
        for vs in args.vocab_size:
            try:
                train_one(args, vs, share, settings, excluder, hashes)
            except SampleError as e:
                sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
