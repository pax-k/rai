"""Train byte-level BPE tokenizer candidates for Romanian (ADR 0002; specs/001-tokenizer-candidates).

Keeps case and every diacritic; NFC + cedilla -> comma-below; single digits.
The 128 special tokens and the chat template live in rai.tokenization.
The training sample is mixed by characters: --ro-share of Romanian text, the
rest from --other files (English, code and maths), so the vocabulary matches the
model's data mix. The Romanian part passes a script, language-ID and function-word
filter, and held-out text (--heldout) is kept out of both parts. The files are
read and filtered once; every candidate draws from that cache.

One candidate per (vocabulary size, Romanian share), named bpe-<size>k-ro<share>,
each with a manifest.json. All shares use one character budget: --max-chars, or
less if a share could not fill it from the files (the manifest records the budget).

    uv run python tokenizer/train.py \
        --ro "outputs/sample/capped/*.parquet" \
        --other "corpora/other/*/train.parquet" \
        --vocab-size 64000 96000 128000 --ro-share 0.475 0.7 \
        --heldout eval/tokenizer artifacts/heldout \
        --max-chars 2e9 --out artifacts/tokenizers

For the local sample run, which has no capped stage, --ro is outputs/sample/filtered/*.parquet
(configs/tokenizer/heldout-sample.yaml). Without --other the sample is Romanian only and the candidate is named ...-ro100;
--ro-share is then an error. --no-heldout trains without held-out exclusion (for
smoke runs only; the manifest records it).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import yaml
from tokenizers import Tokenizer, pre_tokenizers, trainers

from rai.manifest import run_record
from rai.tokenization import N_SPECIAL, build_tokenizer, save_hf, special_tokens
from rai.tokenization import check_special_ids as _check_special_ids
from rai.tokenizer_sample import (
    FilterSettings,
    HeldoutError,
    HeldoutExcluder,
    Parts,
    QuotaParts,
    QuotaSourceSpec,
    SampleError,
    SampleStats,
    common_budget,
    expand_each,
    file_sha256,
    git_commit,
    heldout_texts,
    prepare_parts,
    prepare_quota_parts,
    quota_common_budget,
    sample_texts,
    sample_texts_quota,
    sibling_manifest,
)


def candidate_name(vocab_size: int, ro_share: float) -> str:
    return f"bpe-{vocab_size // 1000}k-ro{round(ro_share * 100)}"


def check_special_ids(tok: Tokenizer) -> None:
    """Exit if any of the 128 special tokens does not hold its pinned ID (INV-001)."""
    try:
        _check_special_ids(tok)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from e


def source_record(paths: list[str]) -> dict:
    """{path: {sha256, licence, verified, dataset}} from each file and the manifest.json beside it."""
    out = {}
    for p in paths:
        m = sibling_manifest(p) or {}
        out[p] = {"sha256": file_sha256(p), "licence": m.get("licence", "per source, see ADR 0001"),
                  "verified": m.get("verified", False), "dataset": m.get("dataset") or m.get("source")}
    return out


def train_one(args, vs: int, share: float, budget: int, parts: Parts, settings: FilterSettings,
              heldout: dict, sources: dict) -> Path:
    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vs,
        min_frequency=args.min_frequency,
        special_tokens=special_tokens(),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=not args.quiet,
    )
    stats = SampleStats()
    tok.train_from_iterator(sample_texts(parts, share, budget, stats), trainer=trainer)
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
        "budget_chars": budget,
        "seed": None,  # BPE training is deterministic for a fixed input order
        "commit": git_commit(),
        "sources": sources,
        "chars": dict(stats.chars),
        "chars_by_source": dict(stats.by_source),
        "skipped_overshoot": stats.skipped_overshoot,
        "filter": {"settings": asdict(settings), "ro": parts.ro.as_dict(),
                   "other": parts.other.as_dict() if parts.other else None},
        "heldout": heldout,
        "special_tokens": N_SPECIAL,
        "run": run_record(argv=args.run_argv),  # spec 002
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"saved {out} ({tok.get_vocab_size()} tokens; {dict(stats.chars)})")
    return out


def train_one_quota(
    args,
    vs: int,
    budget: int,
    parts: QuotaParts,
    settings: FilterSettings,
    heldout: dict,
    sources: dict,
    ro_share: float,
    max_chars: int,
) -> Path:
    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vs,
        min_frequency=args.min_frequency,
        special_tokens=special_tokens(),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=not args.quiet,
    )
    stats = SampleStats()
    tok.train_from_iterator(sample_texts_quota(parts, budget, stats), trainer=trainer)
    check_special_ids(tok)

    out = args.out / candidate_name(vs, ro_share)
    out.mkdir(parents=True, exist_ok=True)
    tok.save(str(out / "tokenizer.json"))
    save_hf(tok, out)
    manifest = {
        "name": out.name,
        "vocab_size": tok.get_vocab_size(),
        "vocab_size_requested": vs,
        "ro_share": ro_share,
        "quota_mode": True,
        "quotas": {s.name: s.quota for s in parts.specs},
        "min_frequency": args.min_frequency,
        "max_chars": max_chars,
        "budget_chars": budget,
        "seed": None,
        "commit": git_commit(),
        "sources": sources,
        "chars": dict(stats.chars),
        "chars_by_source": dict(stats.by_source),
        "skipped_overshoot": stats.skipped_overshoot,
        "filter": {"settings": asdict(settings), "by_source": {k: v.as_dict() for k, v in parts.stats.items()}},
        "heldout": heldout,
        "special_tokens": N_SPECIAL,
        "run": run_record(argv=args.run_argv),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"saved {out} ({tok.get_vocab_size()} tokens; {dict(stats.chars)})")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ro", nargs="+", default=None, help="Romanian files/globs (filtered)")
    ap.add_argument("--other", nargs="*", default=None, help="non-Romanian files/globs")
    ap.add_argument("--quota-config", type=Path, default=None, help="YAML config with explicit per-source quotas (T3)")
    ap.add_argument("--ro-share", type=float, nargs="+", default=None, help="Romanian share(s) by characters (default 0.475)")
    ap.add_argument("--vocab-size", type=int, nargs="+", default=[64000])
    ap.add_argument("--heldout", type=Path, nargs="*", default=None, help="held-out dirs kept out of the sample")
    ap.add_argument("--no-heldout", action="store_true", help="train without held-out exclusion (smoke runs)")
    ap.add_argument("--max-non-latin", type=float, default=FilterSettings.max_non_latin)
    ap.add_argument("--min-lid-score", type=float, default=FilterSettings.min_lid_score)
    ap.add_argument("--min-stop-share", type=float, default=FilterSettings.min_stop_share)
    ap.add_argument("--min-words-for-stop", type=int, default=FilterSettings.min_words_for_stop)
    ap.add_argument("--max-chars", type=float, default=1e9)
    ap.add_argument("--min-frequency", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path("artifacts/tokenizers"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    args.run_argv = sys.argv if argv is None else [sys.argv[0], *argv]

    if bool(args.quota_config) == bool(args.ro):
        sys.exit("error: give either --ro or --quota-config (not both)")
    if args.quota_config and (args.ro_share or args.other):
        sys.exit("error: --ro-share and --other cannot be used with --quota-config")
    if args.max_chars <= 0:
        sys.exit("error: --max-chars must be positive")
    if bool(args.heldout) == args.no_heldout:
        sys.exit("error: give --heldout DIR... (or --no-heldout for a smoke run)")

    settings = FilterSettings(args.max_non_latin, args.min_lid_score, args.min_stop_share, args.min_words_for_stop)
    try:
        if args.no_heldout:
            held, held_record = [], {"disabled": True}
        else:
            held, dirs = heldout_texts(args.heldout)
            if not held:
                sys.exit(f"error: no held-out texts found in {[str(d) for d in args.heldout]}")
            held_record = {"dirs": dirs}
    except (FileNotFoundError, HeldoutError) as e:
        sys.exit(f"error: {e}")

    if args.quota_config:
        qcfg = yaml.safe_load(args.quota_config.read_text(encoding="utf-8"))
        max_chars = int(float(qcfg.get("max_chars", args.max_chars)))
        specs: list[QuotaSourceSpec] = []
        sources: dict[str, dict] = {}
        try:
            for sname, scfg in (qcfg.get("sources") or {}).items():
                files = expand_each(list(scfg["paths"]))
                specs.append(
                    QuotaSourceSpec(
                        name=sname,
                        patterns=files,
                        quota=float(scfg["quota"]),
                        filter_romanian=bool(scfg.get("filter_romanian", False)),
                    )
                )
                sources[sname] = source_record(files)
        except (FileNotFoundError, KeyError, TypeError, ValueError) as e:
            sys.exit(f"error: invalid quota config: {e}")
        ro_share = sum(s.quota for s in specs if s.name.startswith("ro_") or s.filter_romanian)
        args.out.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=".sample-cache-", dir=args.out))
        try:
            qparts = prepare_quota_parts(specs, settings, HeldoutExcluder(held) if held else None, work)
            budget = quota_common_budget(qparts, max_chars)
            if budget < max_chars:
                print(f"note: budget lowered from {max_chars:,} to {budget:,} characters so every source quota fits")
            for vs in dict.fromkeys(args.vocab_size):
                train_one_quota(args, vs, budget, qparts, settings, held_record, sources, ro_share, max_chars)
        except SampleError as e:
            sys.exit(f"error: {e}")
        finally:
            shutil.rmtree(work, ignore_errors=True)
        return

    if args.other:
        shares = args.ro_share or [0.475]
    elif args.ro_share:
        sys.exit("error: --ro-share needs --other (without it the sample is Romanian only)")
    else:
        shares = [1.0]
    if any(not 0 < s <= 1 for s in shares):
        sys.exit("error: --ro-share values must be in (0, 1]")
    pairs = list(dict.fromkeys((vs, s) for s in shares for vs in args.vocab_size))
    names = [candidate_name(vs, s) for vs, s in pairs]
    if len(set(names)) != len(names):
        sys.exit(f"error: two candidates would share a directory name: {names}")

    try:
        ro_files = expand_each(args.ro)
        other_files = expand_each(args.other) if args.other else []
    except FileNotFoundError as e:
        sys.exit(f"error: {e}")
    sources = {"ro": source_record(ro_files), "other": source_record(other_files)}

    args.out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".sample-cache-", dir=args.out))  # one per run: runs may share --out
    try:
        parts = prepare_parts(ro_files, other_files or None, settings, HeldoutExcluder(held) if held else None, work)
        budget = common_budget(parts, shares, int(args.max_chars))
        if budget < int(args.max_chars):
            print(f"note: budget lowered from {int(args.max_chars):,} to {budget:,} characters so every share fits")
        for vs, share in pairs:
            try:
                train_one(args, vs, share, budget, parts, settings, held_record, sources)
            except SampleError as e:
                sys.exit(f"error: {e}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
