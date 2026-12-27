"""Property tests for the lexical signals (rai.text) and the domain cap (rai.steps)."""

import math
import os
import subprocess
import sys
from fractions import Fraction

import numpy as np
import pytest
from datatrove.data import Document
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from rai.steps import DomainCap, stable_fraction
from rai.text import fit_heaps, heaps_surplus, is_degenerate_vocab, punctuation_stats, word_counts

# --- Strategies -------------------------------------------------------------
LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZăâîșțĂÂÎȘȚ\u015f\u0163\u015e\u0162"
COMBINING = ["s\u0326", "t\u0326", "S\u0326", "s\u0327", "t\u0327", "T\u0327", "a\u0306", "A\u0306", "a\u0302", "i\u0302"]
PUNCT = ".,;:!?-–„”\"'()…"
DIGITS = "0123456789"
SPACES = [" ", "\n", "\t", "  ", "\u00a0"]

piece = st.one_of(
    st.sampled_from(LETTERS),
    st.sampled_from(COMBINING),
    st.sampled_from(PUNCT),
    st.sampled_from(DIGITS),
    st.sampled_from(SPACES),
)
ro_text = st.lists(piece, max_size=80).map("".join)
ro_word = st.text(alphabet="abcdeăâîșțşţ", min_size=1, max_size=6)


def oracle_words(text):
    """Runs of alphabetic characters, case folded: a hand-written scanner, no regex."""
    words, cur = [], []
    for ch in text.casefold():
        if ch.isalpha():
            cur.append(ch)
        elif cur:
            words.append("".join(cur))
            cur = []
    if cur:
        words.append("".join(cur))
    return words


def docs_of(domain_ids, meta=None):
    return [Document(text="x", id=i, metadata={"domain": d, **(meta or {})}) for d, i in domain_ids]


# --- word_counts ----------------------------------------------------------
@given(ro_text)
@settings(max_examples=300)
def test_word_counts_match_a_hand_written_scanner(text):
    """(distinct, total) words equal those of an independent letter-run scanner, with 0 <= distinct <= total."""
    unique, total = word_counts(text)
    words = oracle_words(text)
    assert (unique, total) == (len(set(words)), len(words))
    assert 0 <= unique <= total


@given(ro_text)
@settings(max_examples=200)
def test_word_counts_ignore_case(text):
    """Upper- or lower-casing a text never changes its word counts."""
    assert word_counts(text) == word_counts(text.upper()) == word_counts(text.lower())


@given(st.lists(ro_word, min_size=1, max_size=30), st.integers(1, 5))
@settings(max_examples=200)
def test_repeating_a_text_multiplies_words_but_not_vocabulary(words, n):
    """Repeating a text n times multiplies total words by n and leaves distinct words unchanged."""
    text = " ".join(words)
    unique, total = word_counts(text)
    assert word_counts(" ".join([text] * n)) == (unique, n * total)


# --- fit_heaps and heaps_surplus -----------------------------------------
heaps_case = st.tuples(
    st.floats(0.5, 10.0),
    st.floats(0.4, 0.95),
    st.lists(st.integers(100, 200_000), min_size=3, max_size=12, unique=True),
)


@given(heaps_case)
@settings(max_examples=200, deadline=None)
def test_fit_heaps_recovers_exact_curves(case):
    """On data lying on unique = round(k * total**beta), the fit recovers k and beta, r2 is about 1."""
    k, beta, totals = case
    assume(max(totals) / min(totals) >= 10)
    assume(k * min(totals) ** beta >= 50)  # rounding to integers then moves log10(unique) by under 0.005
    pairs = [(round(k * t**beta), t) for t in totals]
    fit = fit_heaps(pairs)
    assert fit.docs == len(pairs)
    assert fit.beta == pytest.approx(beta, abs=0.02)
    assert fit.k == pytest.approx(k, rel=0.15)
    assert fit.r2 > 0.999
    assert all(abs(heaps_surplus(u, t, fit.k, fit.beta)) < 0.01 for u, t in pairs)


@given(heaps_case, st.lists(st.tuples(st.integers(1, 99), st.integers(0, 99)), max_size=10))
@settings(max_examples=150, deadline=None)
def test_fit_heaps_ignores_short_documents(case, short):
    """Adding documents under min_words never changes the fit."""
    k, beta, totals = case
    assume(max(totals) / min(totals) >= 2)
    pairs = [(max(1, round(k * t**beta)), t) for t in totals]
    extra = [(min(u, t), t) for t, u in short]
    assert fit_heaps(pairs + extra) == fit_heaps(extra + pairs)
    assert fit_heaps(pairs + extra) == fit_heaps(pairs)


@given(heaps_case, st.integers(2, 4))
@settings(max_examples=150, deadline=None)
def test_fit_heaps_is_unchanged_by_duplicating_every_document(case, n):
    """Repeating the whole set of documents n times leaves k, beta and r2 unchanged."""
    k, beta, totals = case
    assume(max(totals) / min(totals) >= 2)
    pairs = [(max(1, round(k * t**beta * (1.1 if i % 2 else 0.9))), t) for i, t in enumerate(totals)]
    a, b = fit_heaps(pairs), fit_heaps(pairs * n)
    assert b.docs == n * a.docs
    assert b.k == pytest.approx(a.k, rel=1e-9)
    assert b.beta == pytest.approx(a.beta, rel=1e-9, abs=1e-12)
    assert b.r2 == pytest.approx(a.r2, rel=1e-9, abs=1e-12)


@given(
    st.lists(st.tuples(st.integers(100, 100_000), st.floats(0.05, 1.0)), min_size=3, max_size=15),
    st.floats(0.5, 10.0),
    st.floats(0.4, 0.95),
)
@settings(max_examples=200, deadline=None)
def test_fit_heaps_matches_a_word_weighted_least_squares_oracle(docs, k, beta):
    """On noisy points, k, beta and r2 equal those of numpy's least squares weighted by each document's words."""
    pairs = [(max(1, min(t, round(k * t**beta * noise * 3))), t) for t, noise in docs]
    t = np.array([tt for _, tt in pairs], dtype=float)
    x, y = np.log10(t), np.log10([u for u, _ in pairs])
    assume(np.ptp(x) > 0.05)
    slope, intercept = np.polyfit(x, y, 1, w=np.sqrt(t))  # polyfit squares w, so each point weighs t
    ybar = np.average(y, weights=t)
    ss_tot = float(np.sum(t * (y - ybar) ** 2))
    assume(ss_tot > 1e-9)
    r2 = 1 - float(np.sum(t * (y - intercept - slope * x) ** 2)) / ss_tot
    fit = fit_heaps(pairs)
    assert fit.beta == pytest.approx(slope, rel=1e-6, abs=1e-8)
    assert math.log10(fit.k) == pytest.approx(intercept, rel=1e-6, abs=1e-8)
    assert fit.r2 == pytest.approx(r2, rel=1e-6, abs=1e-8)


def test_fit_heaps_lets_long_documents_outweigh_short_ones():
    """A 100,000-word document pulls the line far more than a 100-word one with the same offset."""
    base = [(round(2 * t**0.6), t) for t in (300, 1_000, 3_000, 10_000)]
    long_off = fit_heaps(base + [(round(2 * 100_000**0.6 * 3), 100_000), (round(2 * 100**0.6), 100)])
    short_off = fit_heaps(base + [(round(2 * 100_000**0.6), 100_000), (round(2 * 100**0.6 * 3), 100)])
    # Unweighted, raising the 100-word point by log10(3) moves beta down by as much as raising the
    # 100,000-word point moves it up; weighted by words, the long document's move dominates.
    assert long_off.beta - 0.6 > 3 * abs(short_off.beta - 0.6)


@given(st.integers(-5, 10**6), st.integers(-5, 10**6), st.floats(0.1, 50.0), st.floats(0.1, 1.0))
@settings(max_examples=300)
def test_heaps_surplus_is_log_distance_to_the_curve(unique, total, k, beta):
    """Surplus is NaN without words, else log10(unique) - log10(k * total**beta), positive above the curve."""
    s = heaps_surplus(unique, total, k, beta)
    if unique <= 0 or total <= 0:
        assert math.isnan(s)
        return
    expected = math.log(unique) / math.log(10) - math.log(k) / math.log(10) - beta * math.log(total) / math.log(10)
    assert s == pytest.approx(expected, abs=1e-9)
    predicted = k * total**beta
    if unique > predicted * (1 + 1e-9):
        assert s > 0
    elif unique < predicted * (1 - 1e-9):
        assert s < 0
    assert heaps_surplus(unique + 1, total, k, beta) > s  # more distinct words, larger surplus


# --- is_degenerate_vocab and punctuation_stats ----------------------------
@given(st.integers(0, 5000), st.integers(0, 5000), st.floats(0.01, 1.0), st.integers(1, 2000))
@settings(max_examples=300)
def test_degenerate_vocab_needs_length_and_is_monotone(unique, total, max_ratio, min_words):
    """Never degenerate under min_words or with all-distinct words, and a smaller vocabulary stays degenerate."""
    unique = min(unique, total)
    deg = is_degenerate_vocab(unique, total, max_ratio, min_words)
    if total < min_words:
        assert deg is False
    assert not is_degenerate_vocab(total, total, max_ratio, min_words)
    if deg and unique > 0:
        assert is_degenerate_vocab(unique - 1, total, max_ratio, min_words)


@given(st.integers(1, 5000), st.data(), st.integers(1, 100), st.integers(1, 100), st.integers(1, 2000))
@settings(max_examples=300)
def test_degenerate_vocab_is_exactly_low_ratio_at_length(total, data, num, den, min_words):
    """With max_ratio = num/den, a block is degenerate exactly when total >= min_words and unique/total < num/den."""
    unique = data.draw(st.integers(0, total))
    max_ratio = num / den
    exact = Fraction(unique, total)
    assume(abs(exact - Fraction(max_ratio)) > Fraction(1, 10**9))  # stay clear of float rounding at the threshold
    expected = total >= min_words and exact < Fraction(max_ratio)
    assert is_degenerate_vocab(unique, total, max_ratio, min_words) is expected


def test_degenerate_vocab_boundaries_and_defaults():
    """Exactly min_words words with a low ratio is degenerate; one fewer is not; the defaults are 0.15 and 500."""
    assert is_degenerate_vocab(1, 200, 0.15, 200) is True
    assert is_degenerate_vocab(1, 199, 0.15, 200) is False
    assert is_degenerate_vocab(74, 500) is True  # 0.148
    assert is_degenerate_vocab(76, 500) is False  # 0.152
    assert is_degenerate_vocab(10, 499) is False
    assert is_degenerate_vocab(0, 500) is True


@given(ro_text, ro_text)
@settings(max_examples=300)
def test_punctuation_stats_count_known_marks_and_add_up(a, b):
    """Punctuation counts the known marks, visible counts non-space characters, and both add over concatenation."""
    punct, visible = punctuation_stats(a)
    assert punct == sum(ch in PUNCT for ch in a)
    assert visible == len("".join(a.split()))
    assert 0 <= punct <= visible
    pb, vb = punctuation_stats(b)
    assert punctuation_stats(a + " \n" + b) == (punct + pb, visible + vb)


# --- stable_fraction ------------------------------------------------------
@given(st.text(max_size=40))
@settings(max_examples=300)
def test_stable_fraction_is_in_unit_interval_and_deterministic(key):
    """stable_fraction gives the same value in [0, 1) on every call for a key in this process."""
    f = stable_fraction(key)
    assert 0.0 <= f < 1.0
    assert stable_fraction(key) == f
    assert stable_fraction("".join(list(key))) == f  # an equal but distinct string object


PINNED = {  # blake2b(key.encode("utf-8"), digest_size=8) as a big-endian integer, from the BLAKE2 spec via hashlib
    "": 16476032584258269876,
    "a": 4681665781835383343,
    "știri.ro/1": 4901193740856902049,
    "doc#42": 14032214376904760466,
}


def test_stable_fraction_matches_pinned_values():
    """For known keys stable_fraction is the pinned 64-bit BLAKE2b value over 2**64, in any process."""
    for key, n in PINNED.items():
        assert stable_fraction(key) == n / 2**64


def test_stable_fraction_is_the_same_in_another_process():
    """A child process with a different string-hash seed computes the same fractions."""
    keys = ["", "a", "știri.ro/1", "ăâîșț ş ţ", "doc#7"]
    code = "import sys; from rai.steps import stable_fraction; print([stable_fraction(k) for k in sys.argv[1:]])"
    env = {**os.environ, "PYTHONHASHSEED": "12345"}
    out = subprocess.run([sys.executable, "-c", code, *keys], env=env, capture_output=True, text=True, check=True)
    env["PYTHONHASHSEED"] = "54321"
    out2 = subprocess.run([sys.executable, "-c", code, *keys], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == out2.stdout.strip() == repr([stable_fraction(k) for k in keys])


@given(st.text(alphabet="abcșț-_", max_size=8))
@settings(max_examples=20, deadline=None)
def test_stable_fraction_is_roughly_uniform(prefix):
    """Over 2,000 consecutive ids the fractions average about 0.5 and fill every tenth of [0, 1)."""
    fs = [stable_fraction(f"{prefix}{i}") for i in range(2000)]
    assert sum(fs) / len(fs) == pytest.approx(0.5, abs=0.04)
    deciles = [sum(int(f * 10) == d for f in fs) for d in range(10)]
    assert min(deciles) > 120  # expected 200 each


# --- DomainCap ------------------------------------------------------------
domains = st.sampled_from(["big.ro", "mare.ro", "știri.ro", "mic.ro", ""])
cap_case = st.tuples(
    st.dictionaries(st.sampled_from(["big.ro", "mare.ro", "știri.ro", "mic.ro"]), st.integers(1, 10**7), min_size=1),
    st.integers(-10, 10**6),
    st.lists(st.tuples(st.one_of(domains, st.none()), st.text(max_size=6)), max_size=60),
)


def make_docs(entries):
    out = []
    for n, (domain, sid) in enumerate(entries):
        meta = {} if domain is None else {"domain": domain}
        out.append(Document(text="x", id=f"{sid}#{n}", metadata=meta))
    return out


@given(cap_case)
@settings(max_examples=200, deadline=None)
def test_domain_cap_keeps_unknown_small_and_unconstrained_domains(case):
    """Documents with no or an unlisted domain, or of a domain at or under the cap, are always kept."""
    domain_chars, max_chars, entries = case
    docs = make_docs(entries)
    kept = {d.id for d in DomainCap(domain_chars, max_chars).run(iter(docs))}
    for d in docs:
        dom = d.metadata.get("domain", "")
        if max_chars <= 0 or dom not in domain_chars or domain_chars[dom] <= max_chars:
            assert d.id in kept


@given(cap_case)
@settings(max_examples=150, deadline=None)
def test_domain_cap_never_drops_exempt_sources(case):
    """Documents of an exempt source are all kept, whatever their domain."""
    domain_chars, max_chars, entries = case
    docs = make_docs(entries)
    for d in docs:
        d.metadata["source"] = "portal"
    cap = DomainCap(domain_chars, max_chars, exempt_sources=["portal"])
    assert [d.id for d in cap.run(iter(docs))] == [d.id for d in docs]


@given(cap_case, st.data())
@settings(max_examples=150, deadline=None)
def test_domain_cap_decides_each_document_alone(case, data):
    """The kept documents are an in-order subset, the same on a rerun, and running on a subset keeps its share."""
    domain_chars, max_chars, entries = case
    docs = make_docs(entries)
    kept = [d.id for d in DomainCap(domain_chars, max_chars).run(iter(docs))]
    ids = [d.id for d in docs]
    it = iter(ids)
    assert all(k in it for k in kept)  # subsequence of the input
    assert [d.id for d in DomainCap(dict(domain_chars), max_chars).run(iter(docs))] == kept
    mask = data.draw(st.lists(st.booleans(), min_size=len(docs), max_size=len(docs)))
    subset = [d for d, m in zip(docs, mask, strict=True) if m]
    kept_set = set(kept)
    assert [d.id for d in DomainCap(domain_chars, max_chars).run(iter(subset))] == [
        d.id for d in subset if d.id in kept_set
    ]


@given(cap_case, st.integers(0, 10**6))
@settings(max_examples=150, deadline=None)
def test_raising_the_cap_never_drops_a_kept_document(case, extra):
    """Every document kept under a cap is also kept under a larger cap."""
    domain_chars, max_chars, entries = case
    assume(max_chars > 0)
    docs = make_docs(entries)
    low = {d.id for d in DomainCap(domain_chars, max_chars).run(iter(docs))}
    high = {d.id for d in DomainCap(domain_chars, max_chars + extra).run(iter(docs))}
    assert low <= high


@given(st.floats(0.05, 0.9), st.integers(1_000, 10**6), st.text(alphabet="abcșț", max_size=5))
@settings(max_examples=20, deadline=None)
def test_domain_cap_keeps_about_the_cap_share_of_a_large_domain(share, max_chars, prefix):
    """Of 2,000 documents of an over-cap domain, about max_chars / domain_chars are kept."""
    domain_size = math.ceil(max_chars / share)
    assume(domain_size > max_chars)
    docs = docs_of([("big.ro", f"{prefix}{i}") for i in range(2000)])
    kept = sum(1 for _ in DomainCap({"big.ro": domain_size}, max_chars).run(iter(docs)))
    p = max_chars / domain_size
    assert abs(kept / 2000 - p) < 5 * math.sqrt(p * (1 - p) / 2000) + 0.01
