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
    r"\s*(?:(?:lei|ron|eur|euro|km|m|cm|mm|kg|g|l|ml|ore|ora|minute|min|secunde|sec|ani|zile)\b|%)\.?$",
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


def _to_float_or_none(raw: str) -> float | None:
    """Parse normalized Romanian number or fall back to the last numeric span via `_NUMBER_RE`."""
    norm = normalize_ro_number(raw)
    try:
        return float(norm)
    except ValueError:
        nums = _NUMBER_RE.findall(normalize(raw))
        if not nums:
            return None
        try:
            return float(normalize_ro_number(nums[-1]))
        except ValueError:
            return None


def compare_numeric_answer(pred: str, gold: str, rel_tol: float = 1e-6) -> dict[str, bool]:
    """Dual strict + format-normalised comparison for RoMath / ro_gsm8k (ADR 0003)."""
    ext_pred = extract_answer(pred)
    ext_gold = extract_answer(gold)
    strict = ext_pred == ext_gold

    norm_pred = normalize_ro_number(ext_pred)
    norm_gold = normalize_ro_number(ext_gold)
    if norm_pred == norm_gold:
        return {"strict": strict, "format_normalized": True}

    fp = _to_float_or_none(ext_pred)
    fg = _to_float_or_none(ext_gold)
    num_ok = (fp is not None and fg is not None) and math.isclose(fp, fg, rel_tol=rel_tol, abs_tol=1e-9)
    return {"strict": strict, "format_normalized": num_ok}


def process_numeric_results(doc: dict, results: list[str]) -> dict[str, float]:
    """lm-evaluation-harness `process_results` hook for RoMath / ro_gsm8k (dual strict + normalized)."""
    pred = str(results[0]) if results else ""
    gold = str(doc.get("answer", ""))
    cmp = compare_numeric_answer(pred, gold)
    return {
        "exact_match_strict": float(cmp["strict"]),
        "exact_match_normalized": float(cmp["format_normalized"]),
    }


def score_mc_item(choices: list[str], loglikelihoods: list[float], answer_idx: int) -> dict[str, float]:
    """Score a multiple-choice item with raw LL, UTF-8 byte-normalised LL, and preference flip rate (ADR 0003)."""
    if not choices or len(choices) != len(loglikelihoods):
        raise ValueError("choices and loglikelihoods must be non-empty and of equal length")
    if not (0 <= answer_idx < len(choices)):
        raise ValueError(f"answer_idx {answer_idx} out of range for {len(choices)} choices")

    raw_pred = max(range(len(choices)), key=lambda i: loglikelihoods[i])
    byte_lls = [ll / max(1, len(c.encode("utf-8"))) for c, ll in zip(choices, loglikelihoods, strict=True)]
    byte_pred = max(range(len(choices)), key=lambda i: byte_lls[i])
    return {
        "acc": float(raw_pred == answer_idx),
        "acc_norm_bytes": float(byte_pred == answer_idx),
        "preference_flip_rate": float(raw_pred != byte_pred),
    }


def process_mc_results(doc: dict, results: list[tuple[float, bool] | float]) -> dict[str, float]:
    """lm-evaluation-harness `process_results` hook for UTF-8 byte-normalised Romanian MC tasks."""
    if "choices" in doc and isinstance(doc["choices"], list):
        choices = [str(c) for c in doc["choices"]]
        answer_idx = int(doc.get("answer_idx", 0))
    elif "good" in doc and "bad" in doc:
        choices = [str(doc["good"]), str(doc["bad"])]
        answer_idx = 0
    else:
        raise ValueError("MC document must contain either 'choices' or ('good', 'bad')")

    lls = [float(r[0]) if isinstance(r, (tuple, list)) else float(r) for r in results]
    return score_mc_item(choices, lls, answer_idx)


def score_mc_dataset(items: list[dict], loglikelihoods: list[list[float]]) -> dict[str, float | int]:
    """Aggregate raw accuracy, UTF-8 byte-normalised accuracy, and preference flip rate over a dataset."""
    if not items or len(items) != len(loglikelihoods):
        raise ValueError("items and loglikelihoods must be non-empty and of equal length")
    acc_sum = 0.0
    byte_sum = 0.0
    flip_sum = 0.0
    for doc, lls in zip(items, loglikelihoods, strict=True):
        res = process_mc_results(doc, lls)
        acc_sum += res["acc"]
        byte_sum += res["acc_norm_bytes"]
        flip_sum += res["preference_flip_rate"]
    n = len(items)
    return {
        "n": n,
        "acc": acc_sum / n,
        "acc_norm_bytes": byte_sum / n,
        "preference_flip_rate": flip_sum / n,
    }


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
