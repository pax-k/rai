"""Property tests for the tokenizer definition (ADR 0002, constitution principle VIII)."""

import functools
import itertools
import re
import unicodedata

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from tokenizers import pre_tokenizers, trainers

from rai.text import normalize
from rai.tokenization import N_SPECIAL, NAMED_SPECIAL_TOKENS, NORMALIZE_ROUNDS, build_tokenizer, special_tokens

CORPUS = [
    "Ștefan a plătit 1234 lei în 2026, într-o zi însorită.",
    "Țara are mulți munți și păduri; în București plouă des.",
    "Învățătorul a spus: „Citiți pagina 42 până mâine!”",
    "Ştiinţa şi tehnica (cu sedilă) apar în texte vechi.",
    "Președintele României a semnat legea nr. 7/2019.\nArt. 1. Dispoziții generale.",
    "ÎNTÂLNIRE LA ORA 10:30 — sala 5, etajul 3.",
]

COMBINING = ["\u0326", "\u0327", "\u0306", "\u0302"]
RO_CHARS = list("ăâîșțĂÂÎȘȚ") + ["\u015f", "\u0163", "\u015e", "\u0162"] + COMBINING
ASCII = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,;:!?-()\"'/<>|")
OTHER = ["\n", "\r\n", "\t", "  ", "„", "”", "—", "€", "😀", "🇷🇴", "ß", "²", "٣", "中"]
DECOMPOSED = ["s\u0326", "t\u0326", "S\u0326", "T\u0326", "s\u0327", "t\u0327", "a\u0306", "a\u0302", "i\u0302"]

def within_rounds(s: str) -> bool:
    """No letter carries more cedilla marks than the tokenizer's NORMALIZE_ROUNDS cover (see tokenization.py)."""
    return "\u0327" * (NORMALIZE_ROUNDS + 1) not in unicodedata.normalize("NFD", s)


ro_text = st.lists(st.sampled_from(RO_CHARS + ASCII + OTHER + DECOMPOSED), max_size=40).map("".join).filter(within_rounds)
# Arbitrary Unicode text, so nothing outside the Romanian alphabet is lost either.
any_text = st.text(st.characters(exclude_categories=["Cs"]), max_size=30).filter(within_rounds)

SPECIALS = special_tokens()


@functools.cache
def tok():
    t = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=400, min_frequency=1, special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
    )
    t.train_from_iterator(CORPUS * 3, trainer=trainer)
    return t


@functools.cache
def byte_decoder() -> dict[str, int]:
    """GPT-2 byte-to-unicode table, rebuilt from its published definition, inverted."""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    table, extra = {}, 0
    for b in range(256):
        if b in printable:
            table[b] = chr(b)
        else:
            table[b] = chr(256 + extra)
            extra += 1
    return {c: b for b, c in table.items()}


def token_bytes(token: str) -> bytes:
    return bytes(byte_decoder()[c] for c in token)


def has_special(text: str) -> bool:
    return any(s in text for s in SPECIALS)


# The named special tokens and their order, copied by hand from ADR 0002 (not from the code under test).
ADR_NAMED = [
    "<|begin_of_text|>", "<|end_of_text|>", "<|pad|>",
    "<|im_start|>", "<|im_end|>",
    "<tools>", "</tools>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    "<think>", "</think>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
    "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
]


def test_special_tokens_shape():
    """special_tokens() is 128 unique strings: the ADR 0002 named tokens in ADR order, then reserved_0 .. reserved_105."""
    assert N_SPECIAL == 128
    assert len(SPECIALS) == len(set(SPECIALS)) == 128
    assert SPECIALS[: len(ADR_NAMED)] == ADR_NAMED
    assert [t for group in NAMED_SPECIAL_TOKENS.values() for t in group] == ADR_NAMED
    assert SPECIALS[len(ADR_NAMED):] == [f"<|reserved_{i}|>" for i in range(106)]


@settings(max_examples=128, deadline=None)
@given(st.integers(min_value=0, max_value=N_SPECIAL - 1))
def test_special_token_id_is_its_index(i):
    """For every i < 128, the trained tokenizer maps special_tokens()[i] to id i and back, as a single token."""
    t = tok()
    assert t.token_to_id(SPECIALS[i]) == i
    assert t.id_to_token(i) == SPECIALS[i]
    assert t.encode(SPECIALS[i]).ids == [i]


@settings(max_examples=300, deadline=None)
@given(ro_text)
def test_roundtrip_romanian_equals_normalize(x):
    """For Romanian-heavy text, decode(encode(x)) equals rai.text.normalize(x)."""
    t = tok()
    assert t.decode(t.encode(x).ids) == normalize(x)


@settings(max_examples=200, deadline=None)
@given(any_text.filter(lambda s: not has_special(s)))
def test_roundtrip_arbitrary_unicode_equals_normalize(x):
    """For arbitrary Unicode text without special-token strings, decode(encode(x)) equals normalize(x)."""
    t = tok()
    assert t.decode(t.encode(x).ids) == normalize(x)


@settings(max_examples=200, deadline=None)
@given(ro_text)
def test_token_bytes_concatenate_to_normalized_utf8(x):
    """The byte-level tokens of x, joined, are exactly the UTF-8 bytes of normalize(x) (no byte lost or added)."""
    tokens = tok().encode(x).tokens
    assert b"".join(token_bytes(s) for s in tokens) == normalize(x).encode("utf-8")


@settings(max_examples=200, deadline=None)
@given(ro_text, st.lists(st.sampled_from("0123456789"), min_size=1, max_size=12).map("".join))
def test_each_digit_is_its_own_token(x, digits):
    """No token ever holds two or more digits: a run of n digits encodes to at least n tokens, one per digit."""
    t = tok()
    enc = t.encode(x + digits + x)
    for s in enc.tokens:
        assert len(re.findall(rb"[0-9]", token_bytes(s))) <= 1, s
    alone = t.encode(digits)
    assert [token_bytes(s).decode() for s in alone.tokens] == list(digits)


@settings(max_examples=200, deadline=None)
@given(st.one_of(ro_text, any_text).filter(lambda s: not has_special(s)))
def test_no_special_ids_without_special_strings(x):
    """Text that contains no special-token string never encodes to an id below 128."""
    assert all(i >= N_SPECIAL for i in tok().encode(x).ids)


@settings(max_examples=150, deadline=None)
@given(ro_text, st.sampled_from(SPECIALS), ro_text)
def test_embedded_special_token_kept(left, special, right):
    """A special-token string inside text encodes to its id once; decoding unskipped gives normalize around it."""
    t = tok()
    x = left + special + right
    assume(not any(has_special(p) for p in (left, right, left + special[:-1], special[1:] + right)))
    ids = t.encode(x).ids
    assert ids.count(SPECIALS.index(special)) == 1
    assert t.decode(ids, skip_special_tokens=False) == normalize(left) + special + normalize(right)


@settings(max_examples=300, deadline=None)
@given(ro_text)
def test_cedilla_and_decomposed_forms_never_survive(x):
    """Decoded output has no ş/ţ/Ş/Ţ, no s/t + combining comma/cedilla, and is NFC unless ș/ț carries an extra mark."""
    t = tok()
    out = t.decode(t.encode(x).ids)
    assert not set(out) & {"\u015f", "\u0163", "\u015e", "\u0162"}
    for base in "sStT":
        assert base + "\u0326" not in out and base + "\u0327" not in out
    assert unicodedata.is_normalized("NFC", out)


@pytest.mark.parametrize("extra", range(1, NORMALIZE_ROUNDS))
def test_stacked_cedillas_become_comma_below(extra):
    """A cedilla letter carrying further cedillas (U+0327) decodes as ș plus one comma below (U+0326) for each."""
    t = tok()
    assert t.decode(t.encode("\u015f" + "\u0327" * extra).ids) == "\u0219" + "\u0326" * extra


# Independent cedilla -> comma-below table, written out from ADR 0002 (not imported from rai.text).
ADR_CEDILLA = {0x015F: 0x0219, 0x015E: 0x0218, 0x0163: 0x021B, 0x0162: 0x021A}


@settings(max_examples=200, deadline=None)
@given(ro_text)
def test_roundtrip_matches_hand_written_cedilla_table(x):
    """decode(encode(x)) is NFC(x) with ş Ş ţ Ţ -> ș Ș ț Ț from a hand-written table, repeated until stable."""
    t = tok()
    want = None
    out = x
    while out != want:  # a stacked U+0327 makes NFC compose a cedilla letter again; repeat until nothing changes
        want, out = out, unicodedata.normalize("NFC", out).translate(ADR_CEDILLA)
    assert t.decode(t.encode(x).ids) == out


def pretokens(x: str) -> list[str]:
    """The tokenizer's own pre-tokens of normalize(x), turned back from byte-level symbols into text."""
    return [token_bytes(s).decode("utf-8") for s, _ in tok().pre_tokenizer.pre_tokenize_str(normalize(x))]


def is_letter(c: str) -> bool:
    return unicodedata.category(c).startswith("L")


def is_number(c: str) -> bool:
    return unicodedata.category(c).startswith("N")


@settings(max_examples=300, deadline=None)
@given(ro_text)
def test_pretokens_concatenate_to_input(x):
    """The pre-tokens of normalize(x), joined, are exactly normalize(x), and none is empty."""
    pieces = pretokens(x)
    assert "".join(pieces) == normalize(x)
    assert all(pieces)


@settings(max_examples=300, deadline=None)
@given(ro_text, st.lists(st.sampled_from("0123456789²٣"), min_size=1, max_size=8).map("".join))
def test_no_pretoken_holds_two_digits(x, digits):
    """Digits are split one by one (ADR 0002): no pre-token holds two or more \\p{N} characters."""
    for p in pretokens(x + digits + x):
        assert sum(map(is_number, p)) <= 1, p


@settings(max_examples=300, deadline=None)
@given(ro_text, ro_text)
def test_no_letter_after_newline_in_a_pretoken(a, b):
    """No pre-token has a letter (Romanian letters included) after a \\r or \\n."""
    for p in pretokens(a + "\n" + b):
        for i, c in enumerate(p):
            if c in "\r\n":
                assert not any(map(is_letter, p[i:])), p


@settings(max_examples=300, deadline=None)
@given(ro_text)
def test_letter_runs_stay_whole_with_at_most_one_prefix(x):
    """A pre-token with a letter is letters after at most one leading non-letter, and no letter run is cut in two."""
    pieces = pretokens(x)
    for p in pieces:
        if any(map(is_letter, p)):
            assert all(map(is_letter, p[1:])), p
            assert is_letter(p[0]) or not (is_number(p[0]) or p[0] in "\r\n"), p
    for left, right in itertools.pairwise(pieces):
        assert not (is_letter(left[-1]) and is_letter(right[0])), (left, right)


WORD_LETTERS = list("ăâîșțĂÂÎȘȚabcdmorstzABST中ß") + ["\u015f", "\u0163"]
# separator -> (pre-tokens it makes on its own, prefix glued to the next word), worked out by hand from the
# Llama-3-style rule: one space or punctuation mark joins the word after it; newlines, digits and punctuation
# runs stand alone.
SEPARATORS = {
    " ": ([], " "),
    "\t": ([], "\t"),
    "(": ([], "("),
    "„": ([], "„"),
    "-": ([], "-"),
    "'": ([], "'"),
    ", ": ([","], " "),
    "  ": ([" "], " "),
    "\n": (["\n"], ""),
    "\r\n": (["\r\n"], ""),
    "\n\n": (["\n\n"], ""),
    " \n": ([" \n"], ""),
    ".\n": ([".\n"], ""),
    "..": ([".."], ""),
    "—„": (["—„"], ""),
    "7": (["7"], ""),
    "2026": (["2", "0", "2", "6"], ""),
    "3.": (["3"], "."),
    "² ": (["²"], " "),
}
words = st.lists(st.sampled_from(WORD_LETTERS), min_size=1, max_size=6).map("".join)


@settings(max_examples=300, deadline=None)
@given(words, st.lists(st.tuples(st.sampled_from(sorted(SEPARATORS)), words), max_size=6))
def test_pretokens_of_words_and_separators(first, rest):
    """Words joined by known separators pre-tokenise exactly as the hand-worked table says."""
    text = first + "".join(sep + w for sep, w in rest)
    expected = [normalize(first)]
    for sep, w in rest:
        alone, prefix = SEPARATORS[sep]
        expected += alone + [prefix + normalize(w)]
    assert pretokens(text) == expected

