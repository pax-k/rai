"""Native Romanian evaluation helpers: extraction, numerical normalisation & breakdowns (roadmap E4, E6)."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass

from rai.text import normalize

_ANSWER_MARKER_RE = re.compile(
    r"(?:####|răspuns(?:ul)?(?:\s+final)?\s*[:=]|answer\s*[:=]|\\boxed\{)\s*([^\n\}]+)",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:[.\s]\d{3})+|\d+)(?:[.,]\d+)?")
_UNIT_SUFFIX_RE = re.compile(
    r"\s*(?:lei|ron|eur|euro|km|m|cm|mm|kg|g|l|ml|ore|ora|minute|min|secunde|sec|ani|zile|%)\b\.?$",
    re.IGNORECASE,
)


def extract_answer(text: str) -> str:
    """Extract the final answer span from a Romanian math/QA response."""
    clean = normalize(text).strip()
    matches = _ANSWER_MARKER_RE.findall(clean)
    if matches:
        return matches[-1].strip().rstrip(".")
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    return lines[-1].rstrip(".") if lines else ""


def normalize_ro_number(raw: str) -> str:
    """Normalize Romanian numerical formatting (decimal comma, thousands dot/space, trailing units, ş/ţ)."""
    s = normalize(raw).strip()
    s = _UNIT_SUFFIX_RE.sub("", s).strip()
    s = s.replace("\u00a0", " ").replace(" ", "")
    # Romanian thousands dot + decimal comma: 1.234,50 -> 1234.50
    if re.fullmatch(r"[-+]?\d{1,3}(?:\.\d{3})+,\d+", s):
        s = s.replace(".", "").replace(",", ".")
    # Romanian decimal comma without thousands separator: 12,5 -> 12.5
    elif re.fullmatch(r"[-+]?\d+,\d+", s):
        s = s.replace(",", ".")
    # Romanian thousands dot (integer): 1.000 or 12.345.678 -> 1000
    elif re.fullmatch(r"[-+]?\d{1,3}(?:\.\d{3})+", s):
        s = s.replace(".", "")
    return s


def compare_numeric_answer(pred: str, gold: str, rel_tol: float = 1e-6) -> dict[str, bool]:
    """Dual strict + format-normalised comparison for RoMath / ro_gsm8k (ADR 0003)."""
    ext_pred = extract_answer(pred)
    ext_gold = extract_answer(gold)
    strict = ext_pred == ext_gold

    norm_pred = normalize_ro_number(ext_pred)
    norm_gold = normalize_ro_number(ext_gold)
    if norm_pred == norm_gold:
        return {"strict": strict, "format_normalized": True}

    try:
        fp = float(norm_pred)
        fg = float(norm_gold)
        num_ok = math.isclose(fp, fg, rel_tol=rel_tol, abs_tol=1e-9)
    except ValueError:
        num_ok = False
    return {"strict": strict, "format_normalized": num_ok}


@dataclass(frozen=True)
class WwtbmItem:
    id: str
    topic: str
    romanian_context: bool
    correct: bool


def wwtbm_breakdown(items: list[WwtbmItem]) -> dict:
    """Compute Global, Romanian-context, non-Romanian-context, and per-topic WWTBM-Ro accuracies."""
    if not items:
        raise ValueError("items must be non-empty")
    ro_items = [x for x in items if x.romanian_context]
    non_ro = [x for x in items if not x.romanian_context]
    by_topic: dict[str, list[WwtbmItem]] = defaultdict(list)
    for x in items:
        by_topic[x.topic].append(x)

    def _acc(xs: list[WwtbmItem]) -> float | None:
        return (sum(int(x.correct) for x in xs) / len(xs)) if xs else None

    return {
        "n": len(items),
        "global_acc": _acc(items),
        "romanian_context_acc": _acc(ro_items),
        "non_romanian_context_acc": _acc(non_ro),
        "by_topic": {t: {"n": len(xs), "acc": _acc(xs)} for t, xs in sorted(by_topic.items())},
    }
