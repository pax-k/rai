"""Cross-source overlap after MinHash dedup (experiment 1).

Reads kept (deduped/) and removed (removed/dedup/) documents, groups them by
MinHash cluster, and reports how much of each source is duplicated by
another source. Characters stand in for tokens until the tokenizer is frozen.

    uv run python data/overlap.py outputs/sample
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from rai.tokenization import encode_raw_batch


def load(folder: Path, kept: bool, tok: Tokenizer | None = None) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(str(folder / "**/*.parquet"), recursive=True)):
        t = pq.read_table(path).to_pylist()
        texts = [r.get("text") or "" for r in t]
        tok_counts = [len(ids) + 1 for ids in encode_raw_batch(tok, texts)] if tok is not None and kept else [0] * len(t)
        for r, ntok in zip(t, tok_counts, strict=True):
            meta = r.get("metadata") or {}
            if isinstance(meta, str):
                meta = json.loads(meta)
            meta = {**r, **meta}
            rows.append({
                "source": meta.get("source", "?"),
                "cluster": meta.get("minhash_cluster_id", -1),
                "chars": len(r.get("text") or ""),
                "tokens": ntok,
                "kept": kept,
            })
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("--tokenizer", type=Path, default=None, help="Optional tokenizer dir or tokenizer.json for unique token counts (S4)")
    args = ap.parse_args(argv)
    out = args.output_dir

    tok: Tokenizer | None = None
    if args.tokenizer:
        tok_path = args.tokenizer / "tokenizer.json" if args.tokenizer.is_dir() else args.tokenizer
        tok = Tokenizer.from_file(str(tok_path))

    rows = load(out / "deduped", True, tok) + load(out / "removed/dedup", False, None)
    if not rows:
        raise SystemExit(f"no dedup outputs under {out}")

    clusters: dict[int, set[str]] = defaultdict(set)
    for r in rows:
        if r["cluster"] != -1:
            clusters[r["cluster"]].add(r["source"])

    docs, chars, kept_chars, kept_tokens, cross_chars = Counter(), Counter(), Counter(), Counter(), Counter()
    pair = Counter()
    for r in rows:
        s = r["source"]
        docs[s] += 1
        chars[s] += r["chars"]
        if r["kept"]:
            kept_chars[s] += r["chars"]
            kept_tokens[s] += r["tokens"]
        if r["cluster"] != -1 and len(clusters[r["cluster"]]) > 1:
            cross_chars[s] += r["chars"]
    for srcs in clusters.values():
        for a, b in itertools.combinations(sorted(srcs), 2):
            pair[(a, b)] += 1

    total, total_kept = sum(chars.values()), sum(kept_chars.values())
    lines = [
        f"# Cross-source overlap ({out})",
        "",
        (
            f"Before dedup: {total:,} chars. After: {total_kept:,} chars "
            f"({1 - total_kept / total:.1%} removed)."
        ),
        "",
        "| source | docs | chars before | chars kept | removed | in a cross-source cluster |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in sorted(docs):
        lines.append(
            f"| {s} | {docs[s]:,} | {chars[s]:,} | {kept_chars[s]:,} "
            f"| {1 - kept_chars[s] / chars[s]:.1%} | {cross_chars[s] / chars[s]:.1%} |"
        )
    if tok is not None:
        total_toks = sum(kept_tokens.values())
        lines += [
            "",
            f"Unique kept tokens ({args.tokenizer}): **{total_toks:,}**",
            "",
            "```yaml",
            "# Paste into configs/mix/prototype.yaml (available_tokens)",
            f"total_unique_ro_tokens: {total_toks}",
            "by_source:",
            *[f"  {s}: {kept_tokens[s]}" for s in sorted(docs)],
            "```",
        ]
    if pair:
        lines += ["", "| pair | shared clusters |", "|---|---:|"]
        lines += [f"| {a} × {b} | {n:,} |" for (a, b), n in pair.most_common()]

    report = "\n".join(lines) + "\n"
    (out / "overlap.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
