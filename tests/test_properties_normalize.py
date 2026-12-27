"""Property tests for rai.text normalisation and diacritic measurement (constitution principle VIII)."""

import re
import time
import unicodedata

import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from rai.text import (
    CEDILLA_TO_COMMA,
    RO_DIACRITICS,
    cedilla_count,
    diacritic_letter_counts,
    diacritic_rate,
    diacritic_stats,
    normalize,
)
from rai.tokenization import NORMALIZE_ROUNDS, build_tokenizer

CEDILLA_LETTERS = "\u015f\u0163\u015e\u0162"  # ş ţ Ş Ţ
COMMA_LETTERS = "\u0219\u021b\u0218\u021a"  # ș ț Ș Ț
COMBINING = "\u0326\u0327\u0306\u0302\u0301\u0328\u031b"  # comma below, cedilla, breve, circumflex, acute, ogonek, horn
DECOMPOSED = ["s\u0326", "t\u0326", "S\u0326", "T\u0326", "s\u0327", "t\u0327", "S\u0327", "T\u0327",
              "a\u0306", "A\u0306", "a\u0302", "A\u0302", "i\u0302", "I\u0302"]
ASCII_LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
RO_LETTERS = ASCII_LETTERS + "ăâîșțĂÂÎȘȚ" + CEDILLA_LETTERS
PUNCT = "0123456789 .,;:!?-–„”\"'()\n\t"

# Free text: stray combining marks may stack on any letter.
ro_piece = st.one_of(
    st.sampled_from(RO_LETTERS),
    st.sampled_from(DECOMPOSED),
    st.sampled_from(COMBINING),
    st.sampled_from(PUNCT),
    st.characters(codec="utf-8"),
)
ro_text = st.lists(ro_piece, max_size=40).map("".join)

# Text in which no combining mark stands alone: every Romanian letter carries at most one mark.
single_piece = st.one_of(
    st.sampled_from(RO_LETTERS),
    st.sampled_from(DECOMPOSED),
    st.sampled_from(PUNCT),
    st.characters(codec="utf-8", exclude_categories=("Mn", "Mc", "Me")),
)
single_mark_text = st.lists(single_piece, max_size=40).map("".join)

# Every Romanian diacritic letter as precomposed (NFC) and decomposed (NFD) spellings; cedilla ş/ţ count as ș/ț.
SPELLINGS = {
    "ă": ["ă", "a\u0306"], "Ă": ["Ă", "A\u0306"], "â": ["â", "a\u0302"], "Â": ["Â", "A\u0302"],
    "î": ["î", "i\u0302"], "Î": ["Î", "I\u0302"],
    "ș": ["ș", "s\u0326", "\u015f", "s\u0327"], "Ș": ["Ș", "S\u0326", "\u015e", "S\u0327"],
    "ț": ["ț", "t\u0326", "\u0163", "t\u0327"], "Ț": ["Ț", "T\u0326", "\u0162", "T\u0327"],
}
plain = st.sampled_from(ASCII_LETTERS + "0123456789 .,!?\n")
canon_piece = st.one_of(plain.map(lambda c: (c, [c])), st.sampled_from(sorted(SPELLINGS.items())))
canon_text = st.lists(canon_piece, max_size=30)

# Each metadata name with the two letters (lower, upper) it must count, written out by hand.
NAME_LETTERS = {"a_breve": "ăĂ", "a_circ": "âÂ", "i_circ": "îÎ", "s_comma": "șȘ", "t_comma": "țȚ"}

_TOKENIZER = build_tokenizer()


def _nfd_oracle(text: str) -> str:
    """Independent route: decompose, turn a cedilla directly under s/t/S/T into a comma below, recompose."""
    return unicodedata.normalize("NFC", re.sub("([stST])\u0327", "\\1\u0326", unicodedata.normalize("NFD", text)))


def _cedilla_oracle(text: str) -> int:
    """Count, in NFD, s/t/S/T whose cedilla U+0327 NFC would fuse with them (only marks of class 1-201 between)."""
    d = unicodedata.normalize("NFD", text)
    n = 0
    for i, ch in enumerate(d):
        if ch not in "stST":
            continue
        j = i + 1
        while j < len(d) and 0 < unicodedata.combining(d[j]) < 202:
            j += 1
        n += j < len(d) and d[j] == "\u0327"
    return n


def test_constants_are_the_romanian_letters():
    """The mapping sends exactly ş ţ Ş Ţ to ș ț Ș Ț and the diacritic set is the ten Romanian letters."""
    assert CEDILLA_TO_COMMA == dict(zip(CEDILLA_LETTERS, COMMA_LETTERS, strict=True))
    assert RO_DIACRITICS == frozenset("ăâîșțĂÂÎȘȚ")


@settings(max_examples=250, deadline=None)
@given(single_mark_text)
@example("Ştefan şi ţara Ţepeş s\u0327 T\u0327 a\u0306")
def test_normalize_matches_decomposed_oracle(text):
    """With at most one mark per letter, normalize equals NFD, cedilla under s/t made comma below, then NFC."""
    assert normalize(text) == _nfd_oracle(text)


@settings(max_examples=200, deadline=None)
@given(single_mark_text)
def test_single_mark_output_is_stable_nfc(text):
    """With at most one mark per letter, normalised text is NFC, has no cedilla and is a fixed point."""
    out = normalize(text)
    assert unicodedata.is_normalized("NFC", out)
    assert cedilla_count(out) == 0
    assert normalize(out) == out


@settings(max_examples=200, deadline=None)
@given(ro_text)
def test_untouched_outside_cedilla_letters(text):
    """Wherever NFC of the input has no ş ţ Ş Ţ, normalize returns exactly the NFC text."""
    nfc = unicodedata.normalize("NFC", text)
    if not set(nfc) & set(CEDILLA_LETTERS):
        assert normalize(text) == nfc
    else:
        assert len(normalize(text)) == len(nfc)


@settings(max_examples=250, deadline=None)
@given(ro_text)
@example("\u015f\u0327")
def test_normalize_is_idempotent(text):
    """Normalising an already normalised text changes nothing."""
    once = normalize(text)
    assert normalize(once) == once


@settings(max_examples=200, deadline=None)
@given(ro_text)
@example("\u015f\u0327")
def test_output_has_no_precomposed_cedilla(text):
    """Normalised text contains no precomposed cedilla ş ţ Ş Ţ."""
    assert not set(normalize(text)) & set(CEDILLA_LETTERS)


@settings(max_examples=200, deadline=None)
@given(ro_text)
@example("t\u0327\u0327")
def test_output_is_nfc_without_cedillas(text):
    """Normalised text is in NFC and cedilla_count of it is zero."""
    out = normalize(text)
    assert unicodedata.is_normalized("NFC", out)
    assert cedilla_count(out) == 0


@settings(max_examples=200, deadline=None)
@given(st.text(alphabet=RO_LETTERS + " \n", max_size=40))
def test_case_kept_letter_by_letter(text):
    """On precomposed Romanian letters normalize keeps length and every letter's case."""
    out = normalize(text)
    assert len(out) == len(text)
    assert [c.isupper() for c in out] == [c.isupper() for c in text]
    assert [c.islower() for c in out] == [c.islower() for c in text]


@settings(max_examples=200, deadline=None)
@given(single_mark_text)
def test_no_diacritic_lost(text):
    """Diacritics after normalising equal those of the NFC text plus every cedilla, and letters are unchanged."""
    nfc = unicodedata.normalize("NFC", text)
    d_before, letters_before = diacritic_stats(nfc)
    d_after, letters_after = diacritic_stats(normalize(text))
    assert d_after == d_before + cedilla_count(text)
    assert letters_after == letters_before


@settings(max_examples=200, deadline=None)
@given(canon_text, st.data())
def test_all_spellings_normalise_alike(pieces, data):
    """Precomposed, decomposed and cedilla spellings of the same text normalise to the same comma-below NFC text."""
    expected = "".join(canon for canon, _ in pieces)
    spelled = "".join(data.draw(st.sampled_from(forms)) for _, forms in pieces)
    assert normalize(spelled) == expected


@settings(max_examples=200, deadline=None)
@given(ro_text)
def test_letter_counts_agree_with_stats(text):
    """On normalised text the per-letter diacritic counts sum to diacritic_stats and the letter totals agree."""
    out = normalize(text)
    counts, letters = diacritic_letter_counts(out)
    d, n = diacritic_stats(out)
    assert sum(counts.values()) == d
    assert letters == n


@settings(max_examples=200, deadline=None)
@given(ro_text)
@example("îÎ âÂ ăĂ șȘ țȚ")
@example("ş Ş ţ Ţ ș")
def test_letter_counts_per_name(text):
    """Each name counts exactly its own two letters (lower and upper), on raw, NFC and normalised text alike."""
    for t in (text, unicodedata.normalize("NFC", text), normalize(text)):
        counts, _ = diacritic_letter_counts(t)
        assert counts == {name: sum(t.count(c) for c in pair) for name, pair in NAME_LETTERS.items()}


@settings(max_examples=200, deadline=None)
@given(st.text(alphabet=RO_LETTERS + PUNCT, max_size=40))
def test_cedillas_not_counted_as_comma(text):
    """On raw text cedilla ş ţ Ş Ţ add nothing to s_comma or t_comma, yet count once normalised."""
    counts, _ = diacritic_letter_counts(text)
    assert counts["s_comma"] == text.count("ș") + text.count("Ș")
    assert counts["t_comma"] == text.count("ț") + text.count("Ț")
    after, _ = diacritic_letter_counts(normalize(text))
    assert after["s_comma"] == counts["s_comma"] + text.count("ş") + text.count("Ş")
    assert after["t_comma"] == counts["t_comma"] + text.count("ţ") + text.count("Ţ")


@settings(max_examples=200, deadline=None)
@given(st.text(alphabet=RO_LETTERS + PUNCT, max_size=40))
def test_diacritic_stats_counts_by_hand(text):
    """On Romanian letters, digits and punctuation, diacritic_stats counts the ten diacritics and every letter."""
    diacritics = sum(c in "ăâîșțĂÂÎȘȚ" for c in text)
    letters = sum(c not in PUNCT for c in text)
    assert diacritic_stats(text) == (diacritics, letters)


@settings(max_examples=200, deadline=None)
@given(ro_text)
def test_diacritic_rate_is_a_share(text):
    """diacritic_rate lies in [0, 1] and equals diacritics over letters (0 with no letters)."""
    rate = diacritic_rate(text)
    d, n = diacritic_stats(text)
    assert 0.0 <= rate <= 1.0
    assert rate == (d / n if n else 0.0)


@settings(max_examples=200, deadline=None)
@given(ro_text)
@example("Ştefan s\u0327i T\u0327ara s\u0326")
def test_cedilla_count_matches_decomposed_oracle(text):
    """cedilla_count equals the number of s/t/S/T carrying a fusable U+0327 in NFD, and is the same on NFD input."""
    expected = _cedilla_oracle(text)
    assert cedilla_count(text) == expected
    assert cedilla_count(unicodedata.normalize("NFD", text)) == expected


@settings(max_examples=200, deadline=None)
@given(ro_text)
def test_tokenizer_normaliser_agrees(text):
    """The tokenizer's normaliser produces exactly what rai.text.normalize produces.

    Its rounds are fixed (NORMALIZE_ROUNDS), so the rule holds up to that many combining cedillas in a row.
    """
    assume("\u0327" * (NORMALIZE_ROUNDS + 1) not in unicodedata.normalize("NFD", text))
    assert _TOKENIZER.normalizer.normalize_str(text) == normalize(text)


@settings(max_examples=200, deadline=None)
@given(st.one_of(ro_text, st.text(max_size=30)), st.integers(0, 12))
def test_tokenizer_leaves_normalised_text_alone(text, stack):
    """On text normalize has already processed, the tokenizer's normaliser changes nothing, however deep the stack."""
    once = normalize(text + "\u015f" + "\u0327" * stack)
    assert _TOKENIZER.normalizer.normalize_str(once) == once


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("\u015f\u0327", "\u0219\u0326"),  # a second cedilla on ş
        ("s\u0327\u0327\u0327", "\u0219\u0326\u0326"),  # decomposed, three cedillas
        ("\u015f\u0338\u0327", "\u0219\u0338\u0326"),  # an overlay (class 1) does not block the cedilla
        ("\u015f\u0328\u0327", "\u0219\u0328\u0327"),  # an ogonek (class 202) does, as in NFC
    ],
)
def test_stacked_cedilla_examples(text, want):
    """Cedillas NFC would compose with a mapped ș/ț become comma-below marks; blocked ones stay."""
    assert normalize(text) == want


def test_normalize_is_linear_on_long_stacks():
    """A long run of stacked cedillas costs one pass, not one pass per mark."""
    doc = "Acesta este un text românesc obișnuit. " * 5000 + "s" + "\u0327" * 5000
    start = time.perf_counter()
    out = normalize(doc)
    assert time.perf_counter() - start < 2
    assert out.endswith("\u0219" + "\u0326" * 4999)
