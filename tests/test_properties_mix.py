"""Property tests for rai.mix: config validation, token budgets and the Romanian share."""

import copy
import math

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from rai.mix import budgets, load_mix, romanian_share, validate

# The documented tolerance, fixed here rather than imported so that a change to rai.mix.TOL is caught.
TOL = 1e-6

CFG = "configs/mix/prototype.yaml"

RO_CHARS = "ăâîșțĂÂÎȘȚ" + "\u015f\u0163\u015e\u0162" + "st\u0326\u0327a\u0306i\u0302" + "0123456789.,;:-_ /()\n"
ro_text = st.text(alphabet=st.sampled_from(list(RO_CHARS) + list("abcdefghijklmnopqrstuvwxyz")), min_size=1, max_size=20)


def _weights(n: int):
    """n non-negative integers with a positive sum (zeros included), turned into shares by dividing by their sum."""
    return st.lists(
        st.one_of(st.just(0), st.integers(min_value=1, max_value=1000)), min_size=n, max_size=n
    ).filter(lambda ws: sum(ws) > 0)


def _normalise(ws: list[int]) -> list[float]:
    total = sum(ws)
    return [w / total for w in ws]


@st.composite
def source_names(draw):
    names = draw(
        st.lists(
            st.one_of(ro_text.map(lambda s: "ro_" + s), ro_text.map(lambda s: "x" + s)),
            min_size=1,
            max_size=6,
            unique=True,
        )
    )
    return names


@st.composite
def source_entry(draw):
    licence = draw(ro_text)
    kind = draw(st.sampled_from(["path", "hub", "both"]))
    src = {"licence": licence, "verified": draw(st.booleans())}
    if kind in ("path", "both"):
        src["path"] = "outputs/" + draw(ro_text)
    if kind in ("hub", "both"):
        src["hub"] = "Org/" + draw(ro_text)
    return src


@st.composite
def shares_over(draw, names: list[str]):
    used = draw(st.lists(st.sampled_from(names), min_size=1, max_size=len(names), unique=True))
    ws = draw(_weights(len(used)))
    return dict(zip(used, _normalise(ws), strict=True))


@st.composite
def valid_configs(draw):
    names = draw(source_names())
    sources = {n: draw(source_entry()) for n in names}
    stage_names = draw(st.lists(ro_text, min_size=1, max_size=4, unique=True))
    fracs = _normalise(draw(_weights(len(stage_names))))
    stages = {
        s: {"fraction_of_tokens": f, "shares": draw(shares_over(names))}
        for s, f in zip(stage_names, fracs, strict=True)
    }
    cfg = {
        "total_tokens": draw(st.integers(min_value=1, max_value=10**12)),
        "sources": sources,
        "stages": stages,
    }
    if draw(st.booleans()):
        cfg["tokenizer_sample"] = {"shares": draw(shares_over(names))}
    return cfg


@st.composite
def config_and_share_location(draw):
    """A valid config plus the path to one share dict inside it."""
    cfg = draw(valid_configs())
    locs = [("stages", s) for s in cfg["stages"]]
    if "tokenizer_sample" in cfg:
        locs.append(("tokenizer_sample", None))
    loc = draw(st.sampled_from(locs))
    return cfg, loc


def _shares_at(cfg: dict, loc) -> dict:
    kind, stage = loc
    return cfg["stages"][stage]["shares"] if kind == "stages" else cfg["tokenizer_sample"]["shares"]


@settings(max_examples=100, deadline=None)
@given(valid_configs())
def test_valid_configs_are_accepted(cfg):
    """Every config whose sources carry a licence and a location, and whose shares and fractions sum to 1, validates."""
    validate(cfg)


@settings(max_examples=100, deadline=None)
@given(valid_configs())
def test_budgets_sum_to_total_and_match_fraction_times_share(cfg):
    """Budgets cover every stage share exactly once, each is total*fraction*share, and they sum to total_tokens."""
    out = budgets(cfg)
    total = float(cfg["total_tokens"])
    expected = {
        (s, src): total * stg["fraction_of_tokens"] * share
        for s, stg in cfg["stages"].items()
        for src, share in stg["shares"].items()
    }
    assert len(out) == len(expected)
    got = {(b.stage, b.source): b for b in out}
    assert set(got) == set(expected)
    for key, b in got.items():
        assert b.share == cfg["stages"][key[0]]["shares"][key[1]]
        assert b.tokens == pytest.approx(expected[key], rel=1e-9)
        assert b.tokens >= 0
    assert math.fsum(b.tokens for b in out) == pytest.approx(total, rel=1e-9)


beyond_tol = st.one_of(st.floats(min_value=1.5 * TOL, max_value=4 * TOL), st.floats(min_value=4 * TOL, max_value=5.0))


@settings(max_examples=100, deadline=None)
@given(config_and_share_location(), beyond_tol, st.booleans(), st.data())
def test_share_perturbed_beyond_tolerance_is_rejected(cl, delta, up, data):
    """Moving any one share by more than the tolerance (and keeping it non-negative) is rejected."""
    cfg, loc = cl
    shares = _shares_at(cfg, loc)
    key = data.draw(st.sampled_from(sorted(shares)))
    new = shares[key] + delta if up else shares[key] - delta
    assume(new >= 0)
    shares[key] = new
    with pytest.raises(ValueError, match="sum to"):
        validate(cfg)


@settings(max_examples=100, deadline=None)
@given(config_and_share_location(), st.floats(min_value=0, max_value=TOL / 2), st.booleans(), st.data())
def test_share_perturbed_within_half_tolerance_is_accepted(cl, delta, up, data):
    """Moving any one share by at most half the tolerance (and keeping it non-negative) still validates."""
    cfg, loc = cl
    shares = _shares_at(cfg, loc)
    key = data.draw(st.sampled_from(sorted(shares)))
    new = shares[key] + delta if up else shares[key] - delta
    assume(new >= 0)
    shares[key] = new
    validate(cfg)


@settings(max_examples=80, deadline=None)
@given(config_and_share_location(), st.data())
def test_zero_share_with_mass_moved_elsewhere_is_accepted(cl, data):
    """Setting any share to exactly 0 and moving its mass to another share of the same dict still validates."""
    cfg, loc = cl
    shares = _shares_at(cfg, loc)
    assume(len(shares) >= 2)
    key, other = data.draw(st.permutations(sorted(shares)))[:2]
    shares[other] += shares[key]
    shares[key] = 0.0
    validate(cfg)
    if loc[0] == "stages":
        zero = [b for b in budgets(cfg) if (b.stage, b.source) == (loc[1], key)]
        assert len(zero) == 1 and zero[0].tokens == 0


@settings(max_examples=80, deadline=None)
@given(config_and_share_location(), st.floats(min_value=1e-9, max_value=10.0), st.data())
def test_negative_share_is_rejected(cl, neg, data):
    """Any negative share is rejected, even when the shares still sum to 1."""
    cfg, loc = cl
    shares = _shares_at(cfg, loc)
    key = data.draw(st.sampled_from(sorted(shares)))
    # Make one share negative and add the difference to another, so the sum stays 1 and only the sign is wrong.
    others = [k for k in shares if k != key]
    if others:
        shares[others[0]] += shares[key] + neg
        shares[key] = -neg
    else:
        shares[key] = -neg
    with pytest.raises(ValueError, match="negative share"):
        validate(cfg)


@settings(max_examples=80, deadline=None)
@given(config_and_share_location(), ro_text)
def test_unknown_source_is_rejected(cl, extra):
    """A share keyed by a name that is not a declared source is rejected, whatever its value."""
    cfg, loc = cl
    name = "unknown_" + extra
    assume(name not in cfg["sources"])
    shares = _shares_at(cfg, loc)
    key = min(shares)
    shares[name] = shares.pop(key)
    with pytest.raises(ValueError, match="unknown sources"):
        validate(cfg)


@settings(max_examples=80, deadline=None)
@given(valid_configs(), st.data(), st.sampled_from(["", None, "drop"]))
def test_source_without_licence_is_rejected(cfg, data, empty):
    """A source whose licence is empty, null or missing is rejected."""
    name = data.draw(st.sampled_from(sorted(cfg["sources"])))
    if empty == "drop":
        del cfg["sources"][name]["licence"]
    else:
        cfg["sources"][name]["licence"] = empty
    with pytest.raises(ValueError, match="licence"):
        validate(cfg)


@settings(max_examples=80, deadline=None)
@given(valid_configs(), st.data(), st.sampled_from(["", None, "drop"]))
def test_source_without_path_or_hub_is_rejected(cfg, data, empty):
    """A source with neither a path nor a hub id is rejected."""
    name = data.draw(st.sampled_from(sorted(cfg["sources"])))
    src = cfg["sources"][name]
    for field in ("path", "hub"):
        if empty == "drop":
            src.pop(field, None)
        else:
            src[field] = empty
    with pytest.raises(ValueError, match="path or a hub"):
        validate(cfg)


@settings(max_examples=80, deadline=None)
@given(valid_configs(), beyond_tol, st.booleans(), st.data())
def test_stage_fractions_off_by_more_than_tolerance_are_rejected(cfg, delta, up, data):
    """Stage fractions that do not sum to 1 within the tolerance are rejected."""
    stage = data.draw(st.sampled_from(sorted(cfg["stages"])))
    f = cfg["stages"][stage]["fraction_of_tokens"]
    new = f + delta if up else f - delta
    assume(new >= 0)
    cfg["stages"][stage]["fraction_of_tokens"] = new
    with pytest.raises(ValueError, match="fraction_of_tokens"):
        validate(cfg)


KEY_PREFIXES = ["ro_", "xro_", "RO_", "Ro_", "rO_", "ro", "ro-", "r_o", "_ro_", " ro_", "ro\u0326_", ""]
share_keys = st.builds(lambda p, body: p + body, st.sampled_from(KEY_PREFIXES), st.text(alphabet=RO_CHARS, max_size=8))
share_dicts = st.dictionaries(share_keys, st.floats(min_value=0, max_value=1, allow_nan=False), max_size=10)


@settings(max_examples=80, deadline=None)
@given(share_dicts)
def test_romanian_share_counts_exactly_the_ro_prefixed_keys(shares):
    """romanian_share equals the sum of values whose key starts with the exact, case-sensitive prefix 'ro_'."""
    oracle = math.fsum(v for k, v in shares.items() if len(k) >= 3 and k[0] == "r" and k[1] == "o" and k[2] == "_")
    assert romanian_share(shares) == pytest.approx(oracle, abs=1e-12)


@settings(max_examples=100, deadline=None)
@given(st.text(alphabet=RO_CHARS, max_size=8), st.sampled_from([p for p in KEY_PREFIXES if p != "ro_"]),
       st.floats(min_value=1e-6, max_value=1))
def test_key_with_a_near_miss_prefix_is_not_romanian(body, prefix, v):
    """A key that merely contains 'ro_', or starts with a differently cased or spelled prefix, adds nothing."""
    key = prefix + body
    assume(not key.startswith("ro_"))
    assert romanian_share({key: v}) == 0
    assert romanian_share({key: v, "ro_" + body: 0.25}) == pytest.approx(0.25)


@settings(max_examples=100, deadline=None)
@given(share_dicts, share_dicts)
def test_romanian_share_is_additive_over_disjoint_dicts(a, b):
    """For share dicts with disjoint keys, the Romanian share of their union is the sum of their Romanian shares."""
    b = {k: v for k, v in b.items() if k not in a}
    assert romanian_share({**a, **b}) == pytest.approx(romanian_share(a) + romanian_share(b), abs=1e-12)


@settings(max_examples=50, deadline=None)
@given(config_and_share_location())
def test_nan_share_is_rejected(cl):
    """A share that is NaN is always rejected."""
    cfg, loc = cl
    shares = _shares_at(cfg, loc)
    shares[min(shares)] = float("nan")
    with pytest.raises(ValueError):
        validate(cfg)


@settings(max_examples=50, deadline=None)
@given(valid_configs(), st.data())
def test_nan_fraction_is_rejected(cfg, data):
    """A stage whose fraction_of_tokens is NaN is always rejected."""
    stage = data.draw(st.sampled_from(sorted(cfg["stages"])))
    cfg["stages"][stage]["fraction_of_tokens"] = float("nan")
    with pytest.raises(ValueError):
        validate(cfg)


@settings(max_examples=50, deadline=None)
@given(valid_configs(), st.floats(min_value=1e-3, max_value=10.0), st.data())
def test_negative_fraction_is_rejected(cfg, neg, data):
    """A negative fraction_of_tokens is rejected, even when the fractions still sum to 1."""
    if len(cfg["stages"]) < 2:
        cfg["stages"]["extra_ș"] = {"fraction_of_tokens": 0.0, "shares": dict(next(iter(cfg["stages"].values()))["shares"])}
    key, other = data.draw(st.permutations(sorted(cfg["stages"])))[:2]
    cfg["stages"][other]["fraction_of_tokens"] += cfg["stages"][key]["fraction_of_tokens"] + neg
    cfg["stages"][key]["fraction_of_tokens"] = -neg
    with pytest.raises(ValueError):
        validate(cfg)


@settings(max_examples=50, deadline=None)
@given(st.data())
def test_prototype_config_validates_and_survives_reordering(data):
    """The real prototype config validates, and reordering its share keys does not change validity or budgets."""
    cfg = load_mix(CFG)
    shuffled = copy.deepcopy(cfg)
    for stg in shuffled["stages"].values():
        stg["shares"] = dict(data.draw(st.permutations(list(stg["shares"].items()))))
    if "tokenizer_sample" in shuffled:
        ts = shuffled["tokenizer_sample"]
        ts["shares"] = dict(data.draw(st.permutations(list(ts["shares"].items()))))
    shuffled["sources"] = dict(data.draw(st.permutations(list(shuffled["sources"].items()))))
    shuffled["stages"] = dict(data.draw(st.permutations(list(shuffled["stages"].items()))))
    validate(shuffled)
    a = {(b.stage, b.source): b.tokens for b in budgets(cfg)}
    c = {(b.stage, b.source): b.tokens for b in budgets(shuffled)}
    assert a.keys() == c.keys()
    for k, v in a.items():
        assert v == pytest.approx(c[k], rel=1e-12)


def test_huge_integer_fraction_is_a_config_error():
    """A YAML integer too large for a float is reported as an invalid config, not an OverflowError."""
    cfg = {"sources": {"a": {"licence": "x", "path": "p"}}, "stages": {"s": {"fraction_of_tokens": 10**400, "shares": {"a": 1}}}}
    with pytest.raises(ValueError, match="finite"):
        validate(cfg)
