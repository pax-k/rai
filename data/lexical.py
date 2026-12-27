"""Per-source lexical report: Heaps fits, residual spread, degenerate and punctuation-heavy mass.

Reads the prepared documents (prepared/ by default) and, for each source, fits
Heaps' law on its own blocks (rollm.text.fit_heaps: 100+ words, weighted by
words), then reports the spread of residuals within a fixed length window and
the word mass flagged by LexicalAnnotator. Neurograf, Sections 2.3, 2.6 and 2.7:
sources differ in K as well as in slope, so one pooled fit is misleading, and
residuals are only comparable between blocks of similar length.

    uv run python data/lexical.py outputs/sample
    uv run python data/lexical.py outputs/sample --stage deduped --json outputs/sample/lexical.json
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from rollm.text import fit_heaps, heaps_surplus

WINDOW = (1000, 4000)  # words; residuals compared only inside this length window


def load(folder: Path) -> list[dict]:
    """Metadata of every document under `folder` (the text column is not read)."""
    rows = []
    for path in sorted(glob.glob(str(folder / "**/*.parquet"), recursive=True)):
        for r in pq.read_table(path, columns=["metadata"]).to_pylist():
            meta = r.get("metadata") or {}
            if isinstance(meta, str):
                meta = json.loads(meta)
            rows.append(meta)
    return rows


def report(rows: list[dict], window: tuple[int, int] = WINDOW, min_words: int = 100) -> dict[str, dict]:
    """One entry per source: fit, residual sd in `window`, flagged word mass."""
    by_source: dict[str, list[dict]] = defaultdict(list)
    for m in rows:
        if "words" in m and "unique_words" in m:
            by_source[str(m.get("source", "?"))].append(m)

    out = {}
    for source, docs in sorted(by_source.items()):
        mass = sum(d["words"] for d in docs)
        entry: dict = {
            "docs": len(docs),
            "words": mass,
            "degenerate_mass": sum(d["words"] for d in docs if d.get("degenerate_vocab")) / mass if mass else 0.0,
            "punct_dominated_mass": sum(d["words"] for d in docs if d.get("punct_dominated")) / mass if mass else 0.0,
        }
        try:
            fit = fit_heaps([(d["unique_words"], d["words"]) for d in docs], min_words=min_words)
        except ValueError as e:  # too few long blocks, or fixed-size chunks with no spread in length
            entry["fit"] = None
            entry["fit_error"] = str(e)
        else:
            entry["fit"] = fit._asdict()
            lo, hi = window
            res = [
                heaps_surplus(d["unique_words"], d["words"], fit.k, fit.beta)
                for d in docs
                if lo <= d["words"] <= hi
            ]
            res = [r for r in res if not math.isnan(r)]
            entry["window_docs"] = len(res)
            if len(res) >= 2:
                mean = sum(res) / len(res)
                entry["residual_sd"] = math.sqrt(sum((r - mean) ** 2 for r in res) / (len(res) - 1))
        out[source] = entry
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output_dir", type=Path)
    # Word counts are taken in prepare; the line filter changes the text afterwards, so filtered/ and
    # capped/ would carry stale counts.
    ap.add_argument("--stage", default="prepared", choices=["prepared", "deduped"], help="subfolder to read")
    ap.add_argument("--json", type=Path, default=None, help="also write the report here")
    args = ap.parse_args()

    rows = load(args.output_dir / args.stage)
    if not rows:
        raise SystemExit(f"no parquet files under {args.output_dir / args.stage}")
    rep = report(rows)

    print("| source | docs | K | beta | R² | residual sd (1k–4k words) | degenerate mass | punctuation-heavy mass |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for source, e in rep.items():
        f = e["fit"]
        fit_cols = f"{f['k']:.2f} | {f['beta']:.3f} | {f['r2']:.3f}" if f else "– | – | –"
        sd = f"{e['residual_sd']:.3f}" if "residual_sd" in e else "–"
        print(
            f"| {source} | {e['docs']:,} | {fit_cols} | {sd} "
            f"| {e['degenerate_mass']:.1%} | {e['punct_dominated_mass']:.1%} |"
        )
    if args.json:
        args.json.write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
