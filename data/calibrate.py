"""Gold-set threshold calibration helper for Romanian data filters (roadmap D1, ADR 0001).

Measures precision, recall, and F1 per filter rule on a labelled JSONL gold set
(`id`, `text`, `keep`: bool, optional `slice`: str).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from rai.text import line_reject_reason


def evaluate_line_filter(gold_rows: list[dict]) -> dict:
    """Measure precision/recall of rai.text.line_reject_reason against labelled gold rows."""
    tp = fp = fn = tn = 0
    by_slice: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
    for row in gold_rows:
        text = str(row["text"])
        gold_keep = bool(row["keep"])
        lines = text.splitlines() or [text]
        kept_lines = [ln for ln in lines if line_reject_reason(ln) is None]
        pred_keep = bool(kept_lines)
        sl = str(row.get("slice", "all"))
        if pred_keep and gold_keep:
            tp += 1
            by_slice[sl]["tp"] += 1
        elif pred_keep and not gold_keep:
            fp += 1
            by_slice[sl]["fp"] += 1
        elif not pred_keep and gold_keep:
            fn += 1
            by_slice[sl]["fn"] += 1
        else:
            tn += 1
            by_slice[sl]["tn"] += 1

    def _metrics(c_tp: int, c_fp: int, c_fn: int, c_tn: int) -> dict:
        prec = c_tp / (c_tp + c_fp) if (c_tp + c_fp) else 0.0
        rec = c_tp / (c_tp + c_fn) if (c_tp + c_fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        return {"tp": c_tp, "fp": c_fp, "fn": c_fn, "tn": c_tn, "precision": prec, "recall": rec, "f1": f1}

    return {
        "overall": _metrics(tp, fp, fn, tn),
        "by_slice": {k: _metrics(v["tp"], v["fp"], v["fn"], v["tn"]) for k, v in sorted(by_slice.items())},
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gold_jsonl", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    rows = [json.loads(ln) for ln in args.gold_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    report = evaluate_line_filter(rows)
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
