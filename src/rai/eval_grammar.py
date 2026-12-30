"""Romanian grammar minimal pairs validator and scorer (roadmap E3, ADR 0003).

Validates NFC normalization, comma-below diacritics (no legacy cedilla ş/ţ), unique IDs,
phenomenon tags, and counterbalanced pair integrity. Scores raw log-likelihood accuracy,
byte-normalised log-likelihood accuracy, and the preference flip rate between the two.
"""

from __future__ import annotations

import json
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from rai.text import cedilla_count

REQUIRED_KEYS = ("id", "phenomenon", "pair_group", "good", "bad", "counterbalanced_id")


@dataclass(frozen=True)
class GrammarPair:
    id: str
    phenomenon: str
    pair_group: str
    good: str
    bad: str
    counterbalanced_id: str


def load_grammar_pairs(path: str | Path) -> list[GrammarPair]:
    p = Path(path)
    pairs: list[GrammarPair] = []
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = [k for k in REQUIRED_KEYS if not isinstance(row.get(k), str) or not row[k].strip()]
        if missing:
            raise ValueError(f"{p}:{lineno}: missing or empty keys {missing}")
        pairs.append(
            GrammarPair(
                id=row["id"].strip(),
                phenomenon=row["phenomenon"].strip(),
                pair_group=row["pair_group"].strip(),
                good=row["good"],
                bad=row["bad"],
                counterbalanced_id=row["counterbalanced_id"].strip(),
            )
        )
    return pairs


def validate_grammar_pairs(pairs: list[GrammarPair]) -> list[str]:
    """Return a list of validation errors (empty list means valid)."""
    errors: list[str] = []
    if not pairs:
        return ["dataset is empty"]

    by_id: dict[str, GrammarPair] = {}
    groups: dict[str, list[GrammarPair]] = defaultdict(list)

    for pair in pairs:
        if pair.id in by_id:
            errors.append(f"duplicate id: {pair.id}")
        by_id[pair.id] = pair
        groups[pair.pair_group].append(pair)

        if pair.good == pair.bad:
            errors.append(f"{pair.id}: good and bad sentences are identical")

        for field_name, text in (("good", pair.good), ("bad", pair.bad)):
            if unicodedata.normalize("NFC", text) != text:
                errors.append(f"{pair.id}.{field_name}: not NFC normalized")
            if cedilla_count(text) > 0:
                errors.append(f"{pair.id}.{field_name}: contains legacy cedilla ş/ţ instead of comma-below ș/ț")

    for pair in pairs:
        mate = by_id.get(pair.counterbalanced_id)
        if mate is None:
            errors.append(f"{pair.id}: counterbalanced_id {pair.counterbalanced_id!r} not found")
        elif mate.id == pair.id:
            errors.append(f"{pair.id}: counterbalanced_id points to itself")
        elif mate.counterbalanced_id != pair.id:
            errors.append(f"{pair.id}: asymmetric counterbalanced link with {mate.id}")
        elif mate.pair_group != pair.pair_group:
            errors.append(f"{pair.id}: counterbalanced mate {mate.id} in different pair_group")
        elif mate.phenomenon != pair.phenomenon:
            errors.append(f"{pair.id}: counterbalanced mate {mate.id} has different phenomenon")

    for group, members in groups.items():
        if len(members) != 2:
            errors.append(f"pair_group {group!r} has {len(members)} items, expected 2")

    return errors


def score_grammar_pairs(
    pairs: list[GrammarPair],
    loglikelihoods: dict[str, tuple[float, float]],
) -> dict:
    """Score (ll_good, ll_bad) per pair ID.

    Returns overall and per-phenomenon raw accuracy, byte-normalised accuracy,
    and preference flip rate (fraction of items where raw vs byte-normalised disagree).
    """
    if not pairs:
        raise ValueError("pairs must be non-empty")

    raw_correct = 0
    byte_correct = 0
    flips = 0
    by_phenom: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "raw": 0, "byte": 0, "flips": 0})
    per_item: list[dict] = []

    for p in pairs:
        if p.id not in loglikelihoods:
            raise KeyError(f"missing loglikelihoods for {p.id}")
        ll_good, ll_bad = loglikelihoods[p.id]
        good_bytes = max(1, len(p.good.encode("utf-8")))
        bad_bytes = max(1, len(p.bad.encode("utf-8")))
        bll_good = ll_good / good_bytes
        bll_bad = ll_bad / bad_bytes

        raw_ok = ll_good > ll_bad
        byte_ok = bll_good > bll_bad
        flipped = raw_ok != byte_ok

        raw_correct += int(raw_ok)
        byte_correct += int(byte_ok)
        flips += int(flipped)

        st = by_phenom[p.phenomenon]
        st["n"] += 1
        st["raw"] += int(raw_ok)
        st["byte"] += int(byte_ok)
        st["flips"] += int(flipped)

        per_item.append(
            {
                "id": p.id,
                "phenomenon": p.phenomenon,
                "ll_good": ll_good,
                "ll_bad": ll_bad,
                "bll_good": bll_good,
                "bll_bad": bll_bad,
                "raw_correct": raw_ok,
                "byte_correct": byte_ok,
                "flipped": flipped,
            }
        )

    n = len(pairs)
    phenomena_summary = {
        k: {
            "n": v["n"],
            "acc_raw": v["raw"] / v["n"],
            "acc_norm_bytes": v["byte"] / v["n"],
            "preference_flip_rate": v["flips"] / v["n"],
        }
        for k, v in sorted(by_phenom.items())
    }
    return {
        "n": n,
        "acc_raw": raw_correct / n,
        "acc_norm_bytes": byte_correct / n,
        "preference_flip_rate": flips / n,
        "by_phenomenon": phenomena_summary,
        "items": per_item,
    }
