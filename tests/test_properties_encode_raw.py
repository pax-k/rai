"""INV-004 (specs/001-tokenizer-candidates): literal special-token strings in raw text are encoded as text."""

import functools

from hypothesis import given, settings
from hypothesis import strategies as st
from tokenizers import pre_tokenizers, trainers

from rai.text import normalize
from rai.tokenization import N_SPECIAL, build_tokenizer, encode_raw, encode_raw_batch, special_tokens

SPECIALS = special_tokens()
text = st.lists(st.sampled_from(list("ăâîșțĂÂÎȘȚ abcdefxyz0123456789.,<>|/\n") + ["Ştefan", "ţară"]),
                max_size=30).map("".join)


@functools.cache
def tok():
    t = build_tokenizer()
    trainer = trainers.BpeTrainer(vocab_size=400, min_frequency=1, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    t.train_from_iterator(["Ștefan a plătit 1234 lei în țară, cu <think> în text."] * 3, trainer=trainer)
    return t


@settings(max_examples=200, deadline=None)
@given(text, st.sampled_from(SPECIALS), text)
def test_encode_raw_never_yields_special_ids(left, special, right):
    t = tok()
    raw = normalize(left + special + right)
    ids = encode_raw(t, raw)
    assert all(i >= N_SPECIAL for i in ids)
    assert t.decode(ids, skip_special_tokens=False) == raw
    assert t.encode_special_tokens is False  # restored after the call


def test_plain_encode_still_matches_special_tokens():
    """The chat template relies on this: only encode_raw turns matching off."""
    assert tok().encode("<think>", add_special_tokens=False).ids == [SPECIALS.index("<think>")]


@settings(max_examples=100, deadline=None)
@given(st.lists(st.one_of(text, st.just("<think>"), text.map(lambda s: s + "<think>" + s)), max_size=8))
def test_encode_raw_batch_matches_encode_raw(texts):
    t = tok()
    assert encode_raw_batch(t, texts) == [encode_raw(t, s) for s in texts]
    assert t.encode_special_tokens is False
