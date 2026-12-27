import copy

import pytest

from rollm.mix import budgets, load_mix, romanian_share, validate

CFG = "configs/mix/prototype.yaml"


def test_prototype_mix_is_valid():
    cfg = load_mix(CFG)
    assert romanian_share(cfg["stages"]["main"]["shares"]) == pytest.approx(0.40)
    assert 0.45 <= romanian_share(cfg["tokenizer_sample"]["shares"]) <= 0.50
    # Code and maths are in the mix from the start.
    assert cfg["stages"]["main"]["shares"]["code"] > 0
    assert cfg["stages"]["main"]["shares"]["maths"] > 0


def test_budgets_add_up():
    cfg = load_mix(CFG)
    assert sum(b.tokens for b in budgets(cfg)) == pytest.approx(float(cfg["total_tokens"]))


def test_rejects_bad_shares_and_missing_licence():
    cfg = load_mix(CFG)
    bad = copy.deepcopy(cfg)
    bad["stages"]["main"]["shares"]["code"] += 0.1
    with pytest.raises(ValueError, match="sum to"):
        validate(bad)
    bad = copy.deepcopy(cfg)
    bad["sources"]["code"]["licence"] = ""
    with pytest.raises(ValueError, match="licence"):
        validate(bad)
