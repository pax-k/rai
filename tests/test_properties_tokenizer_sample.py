"""Property tests for the tokenizer sample (specs/001-tokenizer-candidates, INV-006 and INV-007)."""

import json
import tempfile
from pathlib import Path

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from rai.text import ngram_words
from rai.tokenizer_sample import (
    REASONS,
    FilterSettings,
    HeldoutExcluder,
    SampleStats,
    prepare_parts,
    romanian_reject_reason,
    sample_texts,
)

WORDS = ["și", "în", "care", "pentru", "este", "pădure", "oraș", "școală", "Ştefan", "dar", "und", "die", "a",
         "és", "город", "мир", "the", "of", "123", "<think>", "—", "„text”", "Pădure", "PENTRU"]
docs_text = st.lists(st.sampled_from(WORDS), min_size=0, max_size=60).map(" ".join)
metadata = st.one_of(st.none(), st.fixed_dictionaries({
    "language": st.sampled_from(["ron", "ron_Latn", "hun", "deu"]),
    "language_score": st.floats(0, 1),
}))
DIACRITIC_FREE = str.maketrans("ăâîșțşţĂÂÎȘȚŞŢ", "aaiststAAISTST")


def write(path: Path, texts: list[str]) -> str:
    with open(path, "w", encoding="utf-8") as f:
        for i, t in enumerate(texts):
            if t.strip():
                f.write(json.dumps({"id": str(i), "text": t}, ensure_ascii=False) + "\n")
    return str(path)


@settings(max_examples=300, deadline=None)
@given(docs_text, metadata)
def test_filter_is_deterministic(text, meta):
    r1 = romanian_reject_reason(text, meta)
    assert romanian_reject_reason(text, meta) == r1
    assert r1 is None or r1 in REASONS


@settings(max_examples=300, deadline=None)
@given(docs_text)
def test_filter_ignores_diacritics(text):
    """Stripping diacritics never turns a kept document into a dropped one."""
    if romanian_reject_reason(text) is None:
        assert romanian_reject_reason(text.translate(DIACRITIC_FREE)) is None


@settings(max_examples=60, deadline=None)
@given(st.lists(docs_text, min_size=1, max_size=12), st.lists(docs_text, min_size=0, max_size=6),
       st.floats(0.2, 0.9))
def test_sample_texts_are_unchanged_inputs_in_order(ro, other, share):
    """INV-006 at the sample level: every sample text is an input text, byte for byte, in input order."""
    keep = FilterSettings(min_words_for_stop=10**9)
    # a Romanian part the filter empties is an error (tested in test_tokenizer_sample.py)
    assume(any(t.strip() and romanian_reject_reason(t, None, keep) is None for t in ro))
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        settings_ = FilterSettings(min_words_for_stop=10**9)  # keep everything the script check allows
        other = ["EN " + o for o in other]  # keep the two parts' texts apart
        parts = prepare_parts([write(d / "ro.jsonl", ro)], [write(d / "o.jsonl", other)] if other else None,
                              settings_, workdir=d / "w")
        out = list(sample_texts(parts, share, 10**9, SampleStats(), tolerance=1.0))
        ro_out = [t for t in out if t in ro]
        assert all(t in ro or t in other for t in out)
        kept = [t for t in ro if t.strip() and romanian_reject_reason(t, None, settings_) is None]
        assert ro_out == [t for t in kept if t in ro_out]  # order preserved


@settings(max_examples=60, deadline=None)
@given(st.lists(docs_text.filter(lambda t: len(ngram_words(t)) >= 6), min_size=1, max_size=5),
       st.lists(docs_text, min_size=0, max_size=8), st.data())
def test_heldout_text_never_reaches_the_sample(held, others, data):
    """INV-007: a document containing a held-out text is never in the sample, in either part."""
    inserted = [data.draw(docs_text) + " " + h + " " + data.draw(docs_text) for h in held]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        ro = write(d / "ro.jsonl", others + inserted)
        other = write(d / "other.jsonl", inserted + ["plain English text without the held-out words"])
        parts = prepare_parts([ro], [other], FilterSettings(min_words_for_stop=10**9), HeldoutExcluder(held), d / "w")
        sample = list(sample_texts(parts, 0.5, 10**9, SampleStats(), tolerance=1.0))
    keys = [" " + " ".join(ngram_words(h)) + " " for h in held]
    for t in sample:
        words = " " + " ".join(ngram_words(t)) + " "
        assert not any(k in words for k in keys)
