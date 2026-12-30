"""CLI: Benchmark Romanian diacritic restorers on gold text with stripped diacritics (D5).

Measures DER, WDER, CER, raw non-diacritic edit rate, throughput (chars/sec), and paired
bootstrap 95% CIs across documents, writing `results.json`, `report.md`, and `manifest.json`.

Usage:
    uv run python tools/bench_restore.py --input eval/tokenizer/wiki.jsonl --max-docs 20 --restorers identity
    uv run python tools/bench_restore.py --input eval/tokenizer/wiki.jsonl --restorers identity seq2seq:<hf-model>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rai.io import iter_texts
from rai.manifest import run_record, write_manifest
from rai.restore import (
    DocRestorationScore,
    aggregate_scores,
    build_restorer,
    inject_diacritic_noise,
    paired_bootstrap_der,
    restore_safe,
    score_restoration,
)


def run_benchmark(
    inputs: list[str],
    restorer_specs: list[str],
    *,
    text_key: str = "text",
    max_docs: int | None = None,
    max_chars: int | None = 2000,
    drop_prob: float = 1.0,
    noise_mode: str = "all",
    seed: int = 42,
    out_dir: str | Path | None = None,
) -> dict:
    """Evaluate one or more restorers on gold documents with synthetic diacritic stripping."""
    docs: list[str] = []
    for text in iter_texts(inputs, text_key=text_key):
        clipped = text[:max_chars] if max_chars else text
        if clipped.strip():
            docs.append(clipped)
        if max_docs is not None and len(docs) >= max_docs:
            break
    if not docs:
        raise ValueError(f"no documents loaded from {inputs}")

    noisy_docs = [
        inject_diacritic_noise(doc, drop_prob=drop_prob, seed=seed + idx, mode=noise_mode)
        for idx, doc in enumerate(docs)
    ]

    per_restorer_scores: dict[str, list[DocRestorationScore]] = {}
    summaries: dict[str, dict] = {}
    for spec in restorer_specs:
        restorer = build_restorer(spec)
        if hasattr(restorer, "_load"):
            restorer._load()
        scores: list[DocRestorationScore] = []
        for gold, noisy in zip(docs, noisy_docs, strict=True):
            inv, elapsed = restore_safe(restorer, noisy)
            scores.append(
                score_restoration(
                    gold,
                    inv.text,
                    existing_diacritic_edits=inv.existing_diacritic_edits,
                    non_diacritic_edits=inv.non_diacritic_edits,
                    elapsed_s=elapsed,
                )
            )
        per_restorer_scores[restorer.name] = scores
        summaries[restorer.name] = aggregate_scores(scores)

    names = list(per_restorer_scores)
    comparisons: dict[str, dict] = {}
    if len(names) >= 2:
        baseline = names[0]
        for other in names[1:]:
            comparisons[f"{other}_vs_{baseline}"] = paired_bootstrap_der(
                per_restorer_scores[other],
                per_restorer_scores[baseline],
                seed=seed,
            )

    result = {
        "stage": "diacritic_restore_benchmark",
        "inputs": inputs,
        "docs": len(docs),
        "drop_prob": drop_prob,
        "noise_mode": noise_mode,
        "seed": seed,
        "restorers": summaries,
        "paired_bootstrap_der": comparisons,
    }

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        lines = [
            "# Diacritic Restoration Benchmark (D5)",
            "",
            f"- **Docs:** {len(docs)} | **Noise:** `{noise_mode}` (`drop_prob={drop_prob}`, `seed={seed}`)",
            "",
            "| Restorer | DER | WDER | Sent Acc | CER | Non-diac edit rate | chars/sec |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, st in summaries.items():
            cps = f"{st['chars_per_sec']:,.1f}" if st["chars_per_sec"] is not None else "—"
            lines.append(
                f"| `{name}` | {st['der']:.4%} | {st['wder']:.4%} | {st['sentence_accuracy']:.2%} | "
                f"{st['cer']:.4%} | {st['non_diacritic_edit_rate']:.4%} | {cps} |"
            )
        (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        write_manifest(
            out / "manifest.json",
            {**result, "run": run_record(config={"resolved": result}, seed=seed)},
        )

    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark Romanian diacritic restorers (D5).")
    ap.add_argument("--input", nargs="+", required=True, help="Gold .jsonl/.parquet/.txt path(s) or glob(s)")
    ap.add_argument(
        "--restorers",
        nargs="+",
        default=["identity"],
        help="Restorer specs: identity, upb, tagger:<hf-id>, seq2seq:<hf-id> (e.g. seq2seq:klusai/diacritics-byt5-small-ro)",
    )
    ap.add_argument("--text-key", default="text")
    ap.add_argument("--max-docs", type=int, default=100)
    ap.add_argument("--max-chars", type=int, default=2000)
    ap.add_argument("--drop-prob", type=float, default=1.0)
    ap.add_argument("--noise-mode", choices=("all", "cedilla_only", "word"), default="all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="Optional output directory for results.json, report.md, manifest.json")
    args = ap.parse_args(argv)

    res = run_benchmark(
        args.input,
        args.restorers,
        text_key=args.text_key,
        max_docs=args.max_docs,
        max_chars=args.max_chars,
        drop_prob=args.drop_prob,
        noise_mode=args.noise_mode,
        seed=args.seed,
        out_dir=args.out,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
