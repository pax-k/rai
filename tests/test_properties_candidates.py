"""INV-001 to INV-005 on candidates that tokenizer/train.py builds from the fixtures.

tests/test_properties_tokenizer.py checks the tokenizer definition on a toy training run; this file
checks the candidates the training script actually writes, so a change in train.py (trainer settings,
a post-training edit) is caught too (specs/001-tokenizer-candidates, US4).
"""

import functools
import importlib.util
import json
import tempfile
import unicodedata
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st
from tokenizers import Tokenizer

from rai.text import RO_DIACRITICS, normalize
from rai.tokenization import N_SPECIAL, NORMALIZE_ROUNDS, encode_raw, special_tokens

ROOT = Path(__file__).parent.parent
FIX = Path(__file__).parent / "fixtures" / "tokenizer"


@functools.cache
def candidates() -> tuple[Tokenizer, ...]:
    spec = importlib.util.spec_from_file_location("tok_train", ROOT / "tokenizer" / "train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    out = Path(tempfile.mkdtemp(prefix="rai-cand-"))
    # Sentence-sized documents, so the character budgets of both shares are met closely.
    for name in ("ro", "foreign", "other"):
        recs = [json.loads(x) for x in (FIX / f"{name}.jsonl").read_text().splitlines()]
        sents = [s.strip() + "." for r in recs for s in r["text"].split(".") if s.strip()]
        (out / f"{name}.jsonl").write_text("".join(
            json.dumps({"id": f"{name}{i}", "text": s}, ensure_ascii=False) + "\n" for i, s in enumerate(sents * 20)))
    train.main(["--ro", str(out / "ro.jsonl"), str(out / "foreign.jsonl"), "--other", str(out / "other.jsonl"),
                "--ro-share", "0.475", "0.7", "--vocab-size", "500", "--min-frequency", "1",
                "--max-chars", "1e9", "--no-heldout", "--quiet", "--out", str(out / "cand")])
    return tuple(Tokenizer.from_file(str(p / "tokenizer.json")) for p in sorted((out / "cand").glob("bpe-*")))


def within_rounds(s: str) -> bool:
    return "\u0327" * (NORMALIZE_ROUNDS + 1) not in unicodedata.normalize("NFD", s)


CHARS = list("ăâîșțĂÂÎȘȚ") + ["\u015f", "\u0163", "\u015e", "\u0162", "\u0326", "\u0327", "\u0306", "\u0302"] + \
    list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,;:!?-()/<>|\n") + ["„", "”", "—", "€", "😀", "中"]
text = st.lists(st.sampled_from(CHARS), max_size=40).map("".join).filter(within_rounds)


def test_two_candidates_built():
    assert len(candidates()) == 2


def test_inv001_special_ids_on_every_candidate():
    for tok in candidates():
        assert [tok.token_to_id(t) for t in special_tokens()] == list(range(128))


@settings(max_examples=200, deadline=None)
@given(text)
def test_inv002_roundtrip_equals_normalize(x):
    for tok in candidates():
        assert tok.decode(encode_raw(tok, x), skip_special_tokens=False) == normalize(x)


@settings(max_examples=200, deadline=None)
@given(text)
def test_inv003_case_and_diacritics_kept(x):
    want = normalize(x)
    for tok in candidates():
        got = tok.decode(encode_raw(tok, x), skip_special_tokens=False)
        assert [c for c in got if c in RO_DIACRITICS] == [c for c in want if c in RO_DIACRITICS]
        assert [c.isupper() for c in got] == [c.isupper() for c in want]


@settings(max_examples=200, deadline=None)
@given(text, st.text("0123456789", min_size=2, max_size=12))
def test_inv005_each_digit_is_its_own_token(x, digits):
    """Checked on the candidate's own pre-tokeniser: the fixture vocabulary is too small to learn digit merges."""
    for tok in candidates():
        pieces = [p for p, _ in tok.pre_tokenizer.pre_tokenize_str(normalize(x + " " + digits + " " + x))]
        assert all(sum(c.isdigit() for c in p) <= 1 for p in pieces)
        ids = encode_raw(tok, x + " " + digits + " " + x)
        assert all(sum(c.isdigit() for c in tok.decode([i])) <= 1 for i in ids)


SPECIALS = special_tokens()


@settings(max_examples=200, deadline=None)
@given(text, st.sampled_from(SPECIALS), text)
def test_inv004_literal_special_tokens_are_text(left, special, right):
    for tok in candidates():
        s = normalize(left + special + right)
        ids = encode_raw(tok, s)
        assert all(i >= N_SPECIAL for i in ids)
        assert tok.decode(ids, skip_special_tokens=False) == s
