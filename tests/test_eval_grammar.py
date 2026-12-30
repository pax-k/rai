"""Tests for Romanian grammar minimal pairs (roadmap E3, ADR 0003)."""

from __future__ import annotations

from pathlib import Path

from rai.eval_grammar import (
    GrammarPair,
    load_grammar_pairs,
    score_grammar_pairs,
    validate_grammar_pairs,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "eval/tasks/ro_grammar_pairs/data.jsonl"


def test_ro_grammar_pairs_dataset_is_valid_and_has_100_items() -> None:
    pairs = load_grammar_pairs(DATA_PATH)
    assert len(pairs) == 100
    errors = validate_grammar_pairs(pairs)
    assert errors == [], f"validation errors: {errors}"
    phenomena = {p.phenomenon for p in pairs}
    assert len(phenomena) >= 6


def test_validator_catches_cedilla_and_asymmetric_pairs() -> None:
    bad_pairs = [
        GrammarPair("p1", "test", "g1", "Aceasta este o şcoală.", "Aceasta este o scoala.", "p2"),
        GrammarPair("p2", "test", "g1", "Școala este mare.", "Scoala este mare.", "p999"),
    ]
    errors = validate_grammar_pairs(bad_pairs)
    assert any("cedilla" in e for e in errors)
    assert any("not found" in e for e in errors)


def test_negative_control_swapping_good_bad_inverts_accuracy() -> None:
    pairs = load_grammar_pairs(DATA_PATH)[:10]
    ll_good_wins = {p.id: (-10.0, -20.0) for p in pairs}
    ll_bad_wins = {p.id: (-20.0, -10.0) for p in pairs}

    s1 = score_grammar_pairs(pairs, ll_good_wins)
    s2 = score_grammar_pairs(pairs, ll_bad_wins)
    assert s1["acc_raw"] == 1.0
    assert s2["acc_raw"] == 0.0


def test_preference_flip_rate_detects_length_bias() -> None:
    # good is longer in bytes than bad; raw LL favors bad, byte-normalised LL favors good.
    p = GrammarPair("p1", "test", "g1", "O propoziție mult mai lungă cu diacritice.", "Scurt.", "p2")
    p2 = GrammarPair("p2", "test", "g1", "Altă propoziție.", "Altă propoziție greșită.", "p1")
    scores = score_grammar_pairs([p, p2], {"p1": (-12.0, -10.0), "p2": (-5.0, -15.0)})
    assert scores["acc_raw"] == 0.5
    assert scores["acc_norm_bytes"] == 1.0
    assert scores["preference_flip_rate"] == 0.5
