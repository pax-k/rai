"""Export Rai BPB baseline / Exp 2 reports into normalized JSON for rai-llm/rai-eval-results.

Usage:
    uv run python eval/export_leaderboard.py \
        --baselines reports/baselines/neurograf_bpb.json \
        --exp2 reports/exp2/bpb.json \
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

EXP2_PARAMS = {
    "bpe-64k-ro70": "150M (207M total)",
    "bpe-96k-ro70": "150M (240M total)",
    "bpe-128k-ro70": "150M (273M total)",
}


def _require_for_report(report: dict, label: str) -> None:
    """Refuse to publish truncated / `--limit` evaluation reports."""
    if report.get("for_report") is False:
        raise ValueError(f"{label} has for_report=false; refusing to export to leaderboard")
    for model_id, info in (report.get("models") or {}).items():
        if isinstance(info, dict) and info.get("for_report") is False:
            raise ValueError(f"{label} model {model_id!r} has for_report=false; refusing to export")
    for arm_id, info in (report.get("arms") or {}).items():
        if isinstance(info, dict) and info.get("for_report") is False:
            raise ValueError(f"{label} arm {arm_id!r} has for_report=false; refusing to export")


def _extract_window_stride(report: dict, arm_info: dict | None = None) -> tuple[int | None, int | None]:
    """Read window/stride from arm or report metadata without fabricating defaults."""
    for src in (arm_info or {}, report, report.get("settings") or {}):
        w = src.get("window")
        s = src.get("stride")
        if isinstance(w, int) and isinstance(s, int):
            return w, s
    w = report.get("window")
    s = report.get("stride")
    return (w if isinstance(w, int) else None), (s if isinstance(s, int) else None)


def rows_from_neurograf_baseline(report: dict) -> list[dict]:
    """Convert `reports/baselines/neurograf_bpb.json` into normalized leaderboard rows."""
    _require_for_report(report, "baselines")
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


def rows_from_exp2(report: dict) -> list[dict]:
    """Convert `reports/exp2/bpb.json` into normalized leaderboard rows (one per vocabulary arm)."""
    _require_for_report(report, "exp2")
    arms = report.get("arms") or {}
    decision = list(report.get("decision_domains") or ["web", "wiki", "legal_ws_collapsed"])
    commit = str(((report.get("run") or {}).get("git") or {}).get("commit") or "unknown")[:10]
    chosen = (report.get("choice") or {}).get("candidate")

    rows: list[dict] = []
    for cand, info in arms.items():
        bpb_map = info.get("bpb") or {}
        domain_scores = {
            dom: round(float(val), 4) for dom, val in bpb_map.items() if isinstance(val, (int, float))
        }
        dec_vals = [domain_scores[d] for d in decision if d in domain_scores]
        dec_mean = round(sum(dec_vals) / len(dec_vals), 4) if dec_vals else None
        window, stride = _extract_window_stride(report, info)
        rows.append(
            {
                "model": f"Rai-150M-{cand}" + (" (provisional choice)" if cand == chosen else ""),
                "suite": "ro_bpb",
                "metric": "bpb",
                "lower_is_better": True,
                "params": EXP2_PARAMS.get(cand, "150M"),
                "vocab_size": info.get("vocab_size"),
                "num_seeds": info.get("num_seeds"),
                "score": dec_mean,
                "domains": domain_scores,
                "decision_domains": decision,
                "window": window,
                "stride": stride,
                "commit": commit,
            }
        )
    return rows


def rows_from_exp3(report: dict, *, dedup_exp2: bool = False) -> list[dict]:
    """Convert `reports/exp3/bpb.json` (Romanian share ablation) into normalized leaderboard rows."""
    _require_for_report(report, "exp3")
    arms = report.get("arms") or {}
    decision = list(report.get("decision_domains") or ["web", "wiki", "legal_ws_collapsed"])
    commit = str(((report.get("run") or {}).get("git") or {}).get("commit") or "unknown")[:10]
    chosen = (report.get("choice") or {}).get("candidate")

    rows: list[dict] = []
    for cand, info in arms.items():
        if dedup_exp2 and cand.startswith("ro40"):
            continue  # ro40 is already represented by Rai-150M-bpe-96k-ro70 when --exp2 is included
        bpb_map = info.get("bpb") or {}
        domain_scores = {
            dom: round(float(val), 4) for dom, val in bpb_map.items() if isinstance(val, (int, float))
        }
        dec_vals = [domain_scores[d] for d in decision if d in domain_scores]
        dec_mean = round(sum(dec_vals) / len(dec_vals), 4) if dec_vals else None
        window, stride = _extract_window_stride(report, info)
        rows.append(
            {
                "model": f"Rai-150M-{cand}" + (" (Exp 3 winner)" if cand == chosen else ""),
                "suite": "ro_bpb",
                "metric": "bpb",
                "lower_is_better": True,
                "params": "150M (240M total)",
                "vocab_size": info.get("vocab_size"),
                "num_seeds": info.get("num_seeds"),
                "score": dec_mean,
                "domains": domain_scores,
                "decision_domains": decision,
                "window": window,
                "stride": stride,
                "commit": commit,
            }
        )
    return rows


def rows_from_exp9(report: dict, *, dedup_baseline: bool = True) -> list[dict]:
    """Convert `reports/exp9/bpb.json` (recipe ablation) into normalized leaderboard rows."""
    _require_for_report(report, "exp9")
    arms = report.get("arms") or {}
    decision = list(report.get("decision_domains") or ["web", "wiki", "legal_ws_collapsed"])
    commit = str(((report.get("run") or {}).get("git") or {}).get("commit") or "unknown")[:10]

    rows: list[dict] = []
    for cand, info in arms.items():
        if dedup_baseline and cand.startswith("baseline"):
            continue
        bpb_map = info.get("bpb") or {}
        domain_scores = {
            dom: round(float(val), 4) for dom, val in bpb_map.items() if isinstance(val, (int, float))
        }
        dec_vals = [domain_scores[d] for d in decision if d in domain_scores]
        dec_mean = round(sum(dec_vals) / len(dec_vals), 4) if dec_vals else None
        window, stride = _extract_window_stride(report, info)
        rows.append(
            {
                "model": f"Rai-150M-exp9-{cand}",
                "suite": "ro_bpb",
                "metric": "bpb",
                "lower_is_better": True,
                "params": "150M (240M total)",
                "vocab_size": info.get("vocab_size"),
                "num_seeds": info.get("num_seeds"),
                "score": dec_mean,
                "domains": domain_scores,
                "decision_domains": decision,
                "window": window,
                "stride": stride,
                "commit": commit,
            }
        )
    return rows


def row_from_bpb_scores(scores_path: Path, *, display: str, params: str) -> dict:
    """Convert a single `eval/bpb.py` `scores.json` into a normalized leaderboard row."""
    data = json.loads(scores_path.read_text(encoding="utf-8"))
    if data.get("for_report") is False:
        raise ValueError(f"{scores_path} has for_report=false; refusing to export to leaderboard")
    domains_raw = data.get("domains") or {}
    decision = ["web", "wiki", "legal_ws_collapsed"]
    domain_scores: dict[str, float] = {}
    for dom_name, dom_data in domains_raw.items():
        val = dom_data.get("bpb") if isinstance(dom_data, dict) else None
        if isinstance(val, (int, float)):
            domain_scores[dom_name] = round(float(val), 4)
    dec_vals = [domain_scores[d] for d in decision if d in domain_scores]
    dec_mean = round(sum(dec_vals) / len(dec_vals), 4) if dec_vals else None
    commit = str(((data.get("run") or {}).get("git") or {}).get("commit") or "unknown")[:10]
    return {
        "model": display,
        "suite": "ro_bpb",
        "metric": "bpb",
        "lower_is_better": True,
        "params": params,
        "score": dec_mean,
        "domains": domain_scores,
        "decision_domains": decision,
        "window": data.get("window"),
        "stride": data.get("stride"),
        "commit": commit,
    }


def export_eval_bundle(
    *,
    baselines_path: Path,
    out_dir: Path,
    exp2_path: Path | None = None,
    exp3_path: Path | None = None,
    exp9_path: Path | None = None,
    extra_bpb: list[tuple[str, str, Path]] | None = None,
    tokenizer_reports_dir: Path | None = None,
) -> Path:
    """Write normalized leaderboard JSON + copy public baseline, Exp 2/3/9 & tokenizer reports into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report = json.loads(baselines_path.read_text(encoding="utf-8"))
    rows = rows_from_neurograf_baseline(report)

    for display, params, path in extra_bpb or []:
        if path.is_file():
            rows.append(row_from_bpb_scores(path, display=display, params=params))

    has_exp2 = exp2_path is not None and exp2_path.is_file()
    if has_exp2:
        exp2_report = json.loads(exp2_path.read_text(encoding="utf-8"))
        rows.extend(rows_from_exp2(exp2_report))
        exp2_dir = out_dir / "exp2"
        exp2_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exp2_path, exp2_dir / exp2_path.name)
        exp2_md = exp2_path.with_suffix(".md")
        if exp2_md.is_file():
            shutil.copy2(exp2_md, exp2_dir / exp2_md.name)

    if exp3_path is not None and exp3_path.is_file():
        exp3_report = json.loads(exp3_path.read_text(encoding="utf-8"))
        rows.extend(rows_from_exp3(exp3_report, dedup_exp2=has_exp2))
        exp3_dir = out_dir / "exp3"
        exp3_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exp3_path, exp3_dir / exp3_path.name)
        exp3_md = exp3_path.with_suffix(".md")
        if exp3_md.is_file():
            shutil.copy2(exp3_md, exp3_dir / exp3_md.name)

    if exp9_path is not None and exp9_path.is_file():
        exp9_report = json.loads(exp9_path.read_text(encoding="utf-8"))
        rows.extend(rows_from_exp9(exp9_report, dedup_baseline=has_exp2))
        exp9_dir = out_dir / "exp9"
        exp9_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exp9_path, exp9_dir / exp9_path.name)
        exp9_md = exp9_path.with_suffix(".md")
        if exp9_md.is_file():
            shutil.copy2(exp9_md, exp9_dir / exp9_md.name)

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


def _parse_extra_bpb(specs: list[str]) -> list[tuple[str, str, Path]]:
    parsed: list[tuple[str, str, Path]] = []
    for spec in specs:
        parts = spec.split("::", 2)
        if len(parts) != 3:
            raise ValueError(f"--extra-bpb expects DISPLAY::PARAMS::PATH, got {spec!r}")
        parsed.append((parts[0], parts[1], Path(parts[2])))
    return parsed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export normalized eval results for rai-llm/rai-eval-results.")
    ap.add_argument("--baselines", type=Path, default=Path("reports/baselines/neurograf_bpb.json"))
    ap.add_argument("--exp2", type=Path, default=None, help="optional reports/exp2/bpb.json to include")
    ap.add_argument("--exp3", type=Path, default=None, help="optional reports/exp3/bpb.json to include")
    ap.add_argument("--exp9", type=Path, default=None, help="optional reports/exp9/bpb.json to include")
    ap.add_argument(
        "--extra-bpb",
        action="append",
        default=[],
        help="extra eval/bpb.py scores.json as DISPLAY::PARAMS::PATH (repeatable)",
    )
    ap.add_argument("--tokenizer-reports", type=Path, default=Path("reports/tokenizer"))
    ap.add_argument("--out", type=Path, default=Path("outputs/eval_publish"))
    args = ap.parse_args(argv)
    lb_file = export_eval_bundle(
        baselines_path=args.baselines,
        out_dir=args.out,
        exp2_path=args.exp2,
        exp3_path=args.exp3,
        exp9_path=args.exp9,
        extra_bpb=_parse_extra_bpb(args.extra_bpb),
        tokenizer_reports_dir=args.tokenizer_reports,
    )
    print(f"exported {lb_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
