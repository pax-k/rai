"""Export Rai BPB baseline / Exp 2 reports into normalized JSON for rai-llm/rai-eval-results.

Usage:
    uv run python eval/export_leaderboard.py \
        --baselines reports/baselines/neurograf_bpb.json \
        --out outputs/eval_publish
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

MODEL_META = {
    "neurograf-560m": {"display": "Neurograf-560M-Base", "params": "560M", "key": "neurograf_560m_bpb"},
    "neurograf-1.5b": {"display": "Neurograf-1.5B-Base", "params": "1.5B", "key": "neurograf_1_5b_bpb"},
}


def rows_from_neurograf_baseline(report: dict) -> list[dict]:
    """Convert `reports/baselines/neurograf_bpb.json` into normalized leaderboard rows."""
    domains = report.get("domains") or {}
    decision = list(report.get("decision_domains") or ["web", "wiki", "legal_ws_collapsed"])
    commit = str(((report.get("run") or {}).get("git") or {}).get("commit") or "unknown")[:10]
    window = report.get("window")
    stride = report.get("stride")

    rows: list[dict] = []
    for model_id, meta in MODEL_META.items():
        if model_id not in (report.get("models") or {}):
            continue
        bpb_key = meta["key"]
        domain_scores: dict[str, float] = {}
        for dom_name, dom_data in domains.items():
            val = dom_data.get(bpb_key)
            if isinstance(val, (int, float)):
                domain_scores[dom_name] = round(float(val), 4)
        dec_vals = [domain_scores[d] for d in decision if d in domain_scores]
        dec_mean = round(sum(dec_vals) / len(dec_vals), 4) if dec_vals else None
        rows.append(
            {
                "model": meta["display"],
                "suite": "ro_bpb",
                "metric": "bpb",
                "lower_is_better": True,
                "params": meta["params"],
                "score": dec_mean,
                "domains": domain_scores,
                "decision_domains": decision,
                "window": window,
                "stride": stride,
                "commit": commit,
            }
        )
    return rows


def export_eval_bundle(
    *,
    baselines_path: Path,
    out_dir: Path,
    tokenizer_reports_dir: Path | None = None,
) -> Path:
    """Write normalized leaderboard JSON + copy public baseline & tokenizer reports into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report = json.loads(baselines_path.read_text(encoding="utf-8"))
    rows = rows_from_neurograf_baseline(report)

    lb_dir = out_dir / "leaderboard"
    lb_dir.mkdir(parents=True, exist_ok=True)
    lb_file = lb_dir / "ro_bpb_baselines.json"
    lb_file.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    base_dir = out_dir / "baselines"
    base_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(baselines_path, base_dir / baselines_path.name)
    md_path = baselines_path.with_suffix(".md")
    if md_path.is_file():
        shutil.copy2(md_path, base_dir / md_path.name)

    if tokenizer_reports_dir is not None and tokenizer_reports_dir.is_dir():
        tok_out = out_dir / "tokenizer"
        tok_out.mkdir(parents=True, exist_ok=True)
        for fname in ("gate.json", "gate.md", "one_pager.md"):
            src = tokenizer_reports_dir / fname
            if src.is_file():
                shutil.copy2(src, tok_out / fname)

    return lb_file


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export normalized eval results for rai-llm/rai-eval-results.")
    ap.add_argument("--baselines", type=Path, default=Path("reports/baselines/neurograf_bpb.json"))
    ap.add_argument("--tokenizer-reports", type=Path, default=Path("reports/tokenizer"))
    ap.add_argument("--out", type=Path, default=Path("outputs/eval_publish"))
    args = ap.parse_args(argv)
    lb_file = export_eval_bundle(
        baselines_path=args.baselines,
        out_dir=args.out,
        tokenizer_reports_dir=args.tokenizer_reports,
    )
    print(f"exported {lb_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
