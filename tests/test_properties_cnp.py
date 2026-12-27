import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rai.text import CNP_PLACEHOLDER, is_valid_cnp, mask_cnp

# --- independent oracle -----------------------------------------------------

WEIGHTS = [2, 7, 9, 1, 4, 6, 3, 5, 8, 2, 7, 9]
ASCII_DIGITS = "0123456789"


def check_digit(first12: str) -> str:
    total = 0
    for i, ch in enumerate(first12):
        total += WEIGHTS[i] * ASCII_DIGITS.index(ch)
    r = total % 11
    return "1" if r == 10 else str(r)


def oracle_valid(s: str) -> bool:
    if len(s) != 13 or any(ch not in ASCII_DIGITS for ch in s):
        return False
    if s[0] == "0":
        return False
    month, day, county = int(s[3:5]), int(s[5:7]), int(s[7:9])
    if month < 1 or month > 12 or day < 1 or day > 31:
        return False
    if not (1 <= county <= 52 or county == 70):
        return False
    return s[12] == check_digit(s[:12])


def oracle_spans(text: str) -> list[tuple[int, int]]:
    """Spans of maximal ASCII-digit runs of length 13 that are valid CNPs."""
    return [m.span() for m in re.finditer(r"[0-9]+", text) if len(m.group()) == 13 and oracle_valid(m.group())]


# --- strategies -------------------------------------------------------------


@st.composite
def valid_cnps(draw) -> str:
    s = draw(st.sampled_from("123456789"))
    yy = f"{draw(st.integers(0, 99)):02d}"
    mm = f"{draw(st.integers(1, 12)):02d}"
    dd = f"{draw(st.integers(1, 31)):02d}"
    jj = draw(st.sampled_from([f"{i:02d}" for i in range(1, 53)] + ["70"]))
    nnn = f"{draw(st.integers(0, 999)):03d}"
    first12 = s + yy + mm + dd + jj + nnn
    return first12 + check_digit(first12)


thirteen_digits = st.text(alphabet=ASCII_DIGITS, min_size=13, max_size=13)

ROMANIAN = "ăâîșțĂÂÎȘȚ\u015f\u0163\u015e\u0162\u0326\u0327\u0306\u0302abcdefghijklmnopqrstuvwxyzSTAI .,;:!?-()/\n\t"
# Non-digit Romanian filler; digits are added separately so runs can be controlled.
filler = st.text(alphabet=ROMANIAN, max_size=12)
decomposed = st.sampled_from(["s\u0326", "t\u0326", "s\u0327", "t\u0327", "a\u0306", "a\u0302", "i\u0302"])
digit_runs = st.text(alphabet=ASCII_DIGITS, min_size=1, max_size=16)


@st.composite
def mixed_texts(draw) -> str:
    """Romanian text interleaving filler with valid CNPs, random digit runs and decomposed letters."""
    parts = []
    for _ in range(draw(st.integers(0, 6))):
        parts.append(draw(filler))
        parts.append(draw(st.one_of(valid_cnps(), thirteen_digits, digit_runs, decomposed, filler)))
    parts.append(draw(filler))
    return "".join(parts)


# --- properties -------------------------------------------------------------


@given(valid_cnps())
@settings(max_examples=300)
def test_built_cnps_are_valid(cnp):
    """Every CNP built from in-range parts with a correct checksum is valid."""
    assert is_valid_cnp(cnp)


@given(st.one_of(thirteen_digits, valid_cnps()))
@settings(max_examples=500)
def test_is_valid_cnp_matches_oracle_on_13_digit_strings(s):
    """is_valid_cnp agrees with an independent oracle on every 13-digit ASCII string."""
    assert is_valid_cnp(s) == oracle_valid(s)


@given(valid_cnps(), st.integers(0, 12), st.sampled_from(ASCII_DIGITS))
@settings(max_examples=500)
def test_single_digit_change_matches_oracle(cnp, pos, digit):
    """After changing one digit of a valid CNP without fixing the checksum, is_valid_cnp agrees with the oracle."""
    mutated = cnp[:pos] + digit + cnp[pos + 1 :]
    assert is_valid_cnp(mutated) == oracle_valid(mutated)
    if pos == 12 and digit != cnp[12]:
        assert not is_valid_cnp(mutated)


@given(valid_cnps(), st.integers(0, 11), st.sampled_from(ASCII_DIGITS))
@settings(max_examples=500)
def test_single_digit_change_with_fixed_checksum_matches_oracle(cnp, pos, digit):
    """After changing one of the first 12 digits and recomputing the check digit, is_valid_cnp agrees with the oracle."""
    first12 = cnp[:pos] + digit + cnp[pos + 1 : 12]
    mutated = first12 + check_digit(first12)
    assert is_valid_cnp(mutated) == oracle_valid(mutated)


# Out-of-range values for each field, weighted towards the boundaries.
BAD_FIELDS = {
    "first": (0, 1, ["0"]),
    "month": (3, 5, ["00", "13", "14", "20", "99"] + [f"{i:02d}" for i in range(13, 100)]),
    "day": (5, 7, ["00", "32", "33", "40", "99"] + [f"{i:02d}" for i in range(32, 100)]),
    "county": (7, 9, ["00", "53", "54", "69", "71", "99"] + [f"{i:02d}" for i in [*range(53, 70), *range(71, 100)]]),
}
GOOD_EDGES = {
    "month": (3, 5, ["01", "12"]),
    "day": (5, 7, ["01", "31"]),
    "county": (7, 9, ["01", "52", "70"]),
}


def _with_field(cnp: str, start: int, end: int, value: str) -> str:
    first12 = cnp[:start] + value + cnp[end:12]
    return first12 + check_digit(first12)


@st.composite
def cnps_with_bad_field(draw) -> str:
    start, end, values = BAD_FIELDS[draw(st.sampled_from(sorted(BAD_FIELDS)))]
    return _with_field(draw(valid_cnps()), start, end, draw(st.sampled_from(values)))


@given(cnps_with_bad_field())
@settings(max_examples=400)
def test_out_of_range_field_is_invalid_even_with_correct_checksum(s):
    """A CNP with first digit 0, month outside 01-12, day outside 01-31 or county outside 01-52/70 is invalid."""
    assert not oracle_valid(s)
    assert not is_valid_cnp(s)


@st.composite
def cnps_with_edge_field(draw) -> str:
    start, end, values = GOOD_EDGES[draw(st.sampled_from(sorted(GOOD_EDGES)))]
    return _with_field(draw(valid_cnps()), start, end, draw(st.sampled_from(values)))


@given(cnps_with_edge_field())
@settings(max_examples=200)
def test_in_range_boundary_field_is_valid(s):
    """A CNP whose month is 01 or 12, day 01 or 31, or county 01, 52 or 70, with a correct checksum, is valid."""
    assert is_valid_cnp(s)


BASE = "1800101400010"  # S=1 YY=80 MM=01 DD=01 JJ=40 NNN=001; the check digit is recomputed per case


@pytest.mark.parametrize(
    ("field", "value", "valid"),
    [
        ("first", "0", False),
        ("month", "00", False),
        ("month", "01", True),
        ("month", "12", True),
        ("month", "13", False),
        ("day", "00", False),
        ("day", "01", True),
        ("day", "31", True),
        ("day", "32", False),
        ("county", "00", False),
        ("county", "01", True),
        ("county", "52", True),
        ("county", "53", False),
        ("county", "69", False),
        ("county", "70", True),
        ("county", "71", False),
    ],
)
def test_field_boundary_examples(field, value, valid):
    """Each field boundary is accepted or rejected as the CNP format says, with the checksum always correct."""
    start, end = {"first": (0, 1), "month": (3, 5), "day": (5, 7), "county": (7, 9)}[field]
    s = _with_field(BASE, start, end, value)
    assert oracle_valid(s) is valid
    assert is_valid_cnp(s) is valid


@given(valid_cnps())
@settings(max_examples=100)
def test_mask_respects_field_ranges(cnp):
    """A digit-bounded 13-digit run with a correct checksum but an out-of-range field is not masked."""
    for start, end, values in BAD_FIELDS.values():
        bad = _with_field(cnp, start, end, values[0])
        assert mask_cnp(f"CNP: {bad}, ț") == (f"CNP: {bad}, ț", 0)


# Non-ASCII digits (categories Nd, No) are left out here: see the two xfail tests below.
any_text_but_unicode_digits = st.text(st.characters(exclude_categories=["Nd", "No"]), max_size=20)
romanian_with_digits = st.text(ROMANIAN + ASCII_DIGITS, max_size=14)


@given(st.one_of(any_text_but_unicode_digits, romanian_with_digits))
@settings(max_examples=300)
def test_non_13_or_non_digit_strings_are_invalid(s):
    """A string that is not exactly 13 ASCII digits is never a valid CNP."""
    if len(s) != 13 or not all(ch in ASCII_DIGITS for ch in s):
        assert not is_valid_cnp(s)


@st.composite
def cnps_with_odd_digit(draw) -> str:
    cnp = draw(valid_cnps())
    pos = draw(st.sampled_from([1, 2, 9, 10, 11, 12]))
    odd = draw(st.sampled_from("¹²³⁴⁵⁶⁷⁸⁹⁰"))
    return cnp[:pos] + odd + cnp[pos + 1 :]


@given(cnps_with_odd_digit())
@settings(max_examples=50)
def test_is_valid_cnp_never_raises(s):
    """is_valid_cnp returns False, never raises, for a 13-char string containing a non-ASCII digit."""
    assert is_valid_cnp(s) is False


@st.composite
def cnps_with_other_script_digit(draw) -> str:
    cnp = draw(valid_cnps())
    pos = draw(st.sampled_from([1, 2, 9, 10, 11]))
    base = draw(st.sampled_from([0x0660, 0x06F0, 0x0966, 0xFF10]))  # Arabic-Indic, Persian, Devanagari, fullwidth
    return cnp[:pos] + chr(base + int(cnp[pos])) + cnp[pos + 1 :]


@given(cnps_with_other_script_digit())
@settings(max_examples=50)
def test_other_script_digits_are_not_a_cnp(s):
    """A 13-char string with a non-ASCII digit (e.g. Arabic-Indic) is not a valid CNP and is not masked."""
    assert not is_valid_cnp(s)
    assert mask_cnp(f"CNP {s}.") == (f"CNP {s}.", 0)


def test_placeholder_is_never_valid():
    """The placeholder is not a valid CNP, so masked text never masks again."""
    assert not is_valid_cnp(CNP_PLACEHOLDER)
    assert len(CNP_PLACEHOLDER) == 13


@given(mixed_texts())
@settings(max_examples=300, deadline=None)
def test_mask_count_and_spans_match_oracle(text):
    """mask_cnp replaces exactly the valid CNPs bounded by non-digits and counts them."""
    out, n = mask_cnp(text)
    spans = oracle_spans(text)
    assert n == len(spans)
    expected = text
    for start, end in reversed(spans):
        expected = expected[:start] + CNP_PLACEHOLDER + expected[end:]
    assert out == expected


@given(mixed_texts())
@settings(max_examples=300, deadline=None)
def test_mask_output_has_no_valid_cnp_and_preserves_length(text):
    """After masking, no digit-bounded valid CNP remains and the length is unchanged."""
    out, _ = mask_cnp(text)
    assert oracle_spans(out) == []
    assert len(out) == len(text)


@given(mixed_texts())
@settings(max_examples=200, deadline=None)
def test_mask_is_idempotent(text):
    """Masking twice gives the same text as masking once, and the second pass counts zero."""
    once, _ = mask_cnp(text)
    twice, n2 = mask_cnp(once)
    assert twice == once and n2 == 0


@given(st.text(alphabet=ROMANIAN + ASCII_DIGITS, max_size=60))
@settings(max_examples=300, deadline=None)
def test_text_without_valid_cnp_unchanged(text):
    """Text with no digit-bounded valid CNP is returned unchanged with count zero."""
    if not oracle_spans(text):
        assert mask_cnp(text) == (text, 0)


@given(filler, valid_cnps(), digit_runs, digit_runs, st.booleans(), st.booleans(), filler)
@settings(max_examples=300, deadline=None)
def test_cnp_with_adjacent_digits_not_masked(pre, cnp, left, right, use_left, use_right, post):
    """A valid CNP with digits directly before or after it is part of a longer number and not masked."""
    if not (use_left or use_right):
        use_left = True
    run = (left if use_left else "") + cnp + (right if use_right else "")
    text = pre + run + post
    out, n = mask_cnp(text)
    assert n == 0 and out == text


@given(filler, valid_cnps(), filler)
@settings(max_examples=300, deadline=None)
def test_embedded_cnp_masked_and_context_kept(pre, cnp, post):
    """A valid CNP between non-digit Romanian text is masked once and the surrounding text is untouched."""
    out, n = mask_cnp(pre + cnp + post)
    assert n == 1
    assert out == pre + CNP_PLACEHOLDER + post
