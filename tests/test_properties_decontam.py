"""Property tests for word n-grams and the decontamination filter (constitution principle VIII)."""

from datatrove.data import Document
from hypothesis import given, settings
from hypothesis import strategies as st

from rai.steps import Decontaminator
from rai.text import ngram_words, word_ngrams

# Letters a word may be spelled with, each as (canonical lowercase form, other spellings of it).
# The canonical form is what ngram_words must return for any of the spellings.
_LETTERS = {
    "ș": ["ș", "ş", "s\u0326", "s\u0327", "Ș", "Ş", "S\u0326", "S\u0327"],
    "ț": ["ț", "ţ", "t\u0326", "t\u0327", "Ț", "Ţ", "T\u0326", "T\u0327"],
    "ă": ["ă", "a\u0306", "Ă", "A\u0306"],
    "â": ["â", "a\u0302", "Â", "A\u0302"],
    "î": ["î", "i\u0302", "Î", "I\u0302"],
}
_PLAIN = "abcdefghijklmnoprstuvz0123456789"  # no "x": filler words own that letter
_CANON = sorted(_LETTERS) + list(_PLAIN)

word = st.text(alphabet=_CANON, min_size=1, max_size=6)
filler_word = st.builds(lambda a, b: a + "x" + b, st.text(alphabet=_CANON, max_size=3), st.text(alphabet=_CANON, max_size=3))
separator = st.text(alphabet=" \n\t.,;:!?-—()\"'«»„”", min_size=1, max_size=3)


@st.composite
def spelled(draw, w: str) -> str:
    """One spelling of canonical word `w`: any case, cedilla or comma below, composed or decomposed."""
    out = []
    for ch in w:
        if ch in _LETTERS:
            out.append(draw(st.sampled_from(_LETTERS[ch])))
        else:
            out.append(ch.upper() if draw(st.booleans()) else ch)
    return "".join(out)


@st.composite
def joined(draw, words: list[str], respell: bool = True) -> str:
    """`words` written out with arbitrary non-word separators between them (and maybe around them)."""
    parts = [draw(st.sampled_from(["", " ", "\n", "« "]))]
    for i, w in enumerate(words):
        if i:
            parts.append(draw(separator))
        parts.append(draw(spelled(w)) if respell else w)
    parts.append(draw(st.sampled_from(["", ".", "?\n", " »"])))
    return "".join(parts)


def windows(words: list[str], n: int) -> set[tuple[str, ...]]:
    out = set()
    for start in range(len(words)):
        if start + n <= len(words):
            out.add(tuple(words[start : start + n]))
    return out


@settings(max_examples=100, deadline=None)
@given(st.data(), st.lists(word, max_size=20))
def test_ngram_words_recovers_the_words_whatever_the_spelling(data, words):
    """ngram_words returns the lowercase comma-below words, whatever the case, cedilla, composition and punctuation."""
    assert ngram_words(data.draw(joined(words))) == words


@settings(max_examples=100, deadline=None)
@given(st.data(), st.lists(word, max_size=20), st.integers(1, 8))
def test_word_ngrams_are_the_sliding_windows(data, words, n):
    """word_ngrams is the set of n-word windows: empty below n words, every gram of length n."""
    grams = word_ngrams(data.draw(joined(words)), n)
    assert grams == windows(words, n)
    assert all(len(g) == n for g in grams)
    if len(words) < n:
        assert grams == set()


@settings(max_examples=100, deadline=None)
@given(st.data(), st.lists(word, min_size=13, max_size=30), st.lists(filler_word, max_size=5),
       st.lists(filler_word, max_size=5))
def test_any_n_consecutive_item_words_contaminate(data, item_words, before, after):
    """A document holding any 13 consecutive words of an item, in any spelling and context, is contaminated."""
    deco = Decontaminator([" ".join(item_words)])
    start = data.draw(st.integers(0, len(item_words) - 13))
    doc = data.draw(joined(before + item_words[start : start + 13] + after))
    assert deco.contaminated(doc)


@settings(max_examples=100, deadline=None)
@given(st.data(), st.lists(st.lists(word, max_size=25), max_size=4), st.lists(filler_word, max_size=40),
       st.integers(1, 13), st.integers(1, 8))
def test_documents_of_foreign_words_are_clean(data, items, doc_words, n, min_words):
    """A document made only of words that appear in no item is never contaminated."""
    deco = Decontaminator([" ".join(w) for w in items], n=n, min_words=min_words)
    assert not deco.contaminated(data.draw(joined(doc_words)))


@settings(max_examples=100, deadline=None)
@given(st.data(), st.integers(2, 12), st.integers(1, 12), st.lists(filler_word, max_size=5),
       st.lists(filler_word, max_size=5))
def test_short_items_match_only_as_a_whole(data, n, min_words, before, after):
    """An item of min_words..n-1 words contaminates a document holding all its words in order, not just n-1 of them."""
    min_words = data.draw(st.integers(1, n - 1)) if min_words >= n else min_words
    k = data.draw(st.integers(min_words, n - 1))
    item_words = data.draw(st.lists(word, min_size=k, max_size=k))
    deco = Decontaminator([data.draw(joined(item_words))], n=n, min_words=min_words)
    assert deco.contaminated(data.draw(joined(before + item_words + after)))
    if k >= 2:
        assert not deco.contaminated(data.draw(joined(before + item_words[:-1] + after)))
        assert not deco.contaminated(data.draw(joined(before + item_words[1:] + after)))


@settings(max_examples=100, deadline=None)
@given(st.data(), st.integers(2, 10), st.lists(st.lists(word, min_size=1, max_size=9), max_size=5))
def test_items_below_min_words_are_unchecked_and_never_match(data, min_words, items):
    """Items with fewer than min_words words are counted as unchecked and never make a document contaminated."""
    items = [w[: min_words - 1] for w in items]
    deco = Decontaminator([data.draw(joined(w)) for w in items], n=13, min_words=min_words)
    assert deco.items == deco.unchecked == len(items)
    doc = data.draw(joined([w for ws in items for w in ws] * 3))
    assert not deco.contaminated(doc)


@settings(max_examples=100, deadline=None)
@given(st.data(), st.lists(st.lists(word, max_size=20), max_size=8), st.integers(1, 13), st.integers(1, 13))
def test_item_accounting(data, items, n, min_words):
    """items counts every text with a word; unchecked counts those with fewer than both n and min_words words."""
    texts = [data.draw(joined(w)) for w in items]
    deco = Decontaminator(texts, n=n, min_words=min_words)
    assert deco.items == sum(1 for w in items if w)
    assert deco.unchecked == sum(1 for w in items if 0 < len(w) < min(n, min_words))
    assert 0 <= deco.unchecked <= deco.items


@settings(max_examples=100, deadline=None)
@given(st.data(), st.lists(word, max_size=30))
def test_no_eval_texts_means_nothing_is_contaminated(data, words):
    """With no evaluation texts (or only wordless ones) no document is contaminated."""
    doc = data.draw(joined(words))
    assert not Decontaminator([]).contaminated(doc)
    assert not Decontaminator(["", " \n", "?!", "—"]).contaminated(doc)


@settings(max_examples=100, deadline=None)
@given(st.data(), st.lists(st.lists(word, max_size=20), min_size=1, max_size=4), st.lists(word, max_size=30),
       st.integers(1, 13), st.integers(1, 8))
def test_contamination_matches_a_window_oracle(data, items, doc_words, n, min_words):
    """A document is contaminated exactly when it holds an item's n-window, or a whole item of min_words..n-1 words."""
    deco = Decontaminator([" ".join(w) for w in items], n=n, min_words=min_words)
    doc = list(doc_words)
    if data.draw(st.booleans()):  # often splice in part of an item
        src = data.draw(st.sampled_from(items))
        a = data.draw(st.integers(0, len(src)))
        b = data.draw(st.integers(a, len(src)))
        at = data.draw(st.integers(0, len(doc)))
        doc[at:at] = src[a:b]
    expected = False
    for w in items:
        if len(w) >= n:
            expected |= bool(windows(w, n) & windows(doc, n))
        elif len(w) >= min_words:
            expected |= tuple(w) in windows(doc, len(w))
    assert deco.contaminated(data.draw(joined(doc))) == expected


@settings(max_examples=60, deadline=None)
@given(st.data(), st.lists(st.lists(word, max_size=20), max_size=4), st.lists(word, min_size=3, max_size=12),
       st.lists(filler_word, max_size=10), st.lists(filler_word, max_size=10))
def test_contamination_survives_added_text_and_item_order(data, others, hit_item, before, after):
    """A doc holding an item stays contaminated with text added around it, whatever the order of the items."""
    pos = data.draw(st.integers(0, len(others)))
    items = others[:pos] + [hit_item] + others[pos:]
    texts = [" ".join(w) for w in items]
    a = data.draw(st.integers(0, max(0, len(hit_item) - 5)))
    doc = data.draw(joined(hit_item[a : a + 5] if len(hit_item) >= 5 else hit_item))
    for order in (texts, texts[::-1], data.draw(st.permutations(texts))):
        deco = Decontaminator(order, n=5, min_words=3)
        assert deco.contaminated(doc)
        assert deco.contaminated(" ".join(before) + "\n" + doc + " " + " ".join(after))


@settings(max_examples=60, deadline=None)
@given(st.data(), st.integers(2, 13), st.integers(1, 12), st.integers(2, 6))
def test_every_short_item_of_a_shared_length_matches(data, n, min_words, count):
    """When several items share one short length, a document holding any one of them is contaminated."""
    min_words = min(min_words, n - 1)
    k = data.draw(st.integers(min_words, n - 1))
    items = data.draw(st.lists(st.lists(word, min_size=k, max_size=k), min_size=count, max_size=count,
                               unique_by=tuple))
    deco = Decontaminator([data.draw(joined(w)) for w in items], n=n, min_words=min_words)
    assert deco.items == count and deco.unchecked == 0
    for w in items:
        assert deco.contaminated(data.draw(joined(w)))


@settings(max_examples=60, deadline=None)
@given(st.data(), st.lists(st.lists(word, max_size=15), max_size=4), st.lists(st.lists(word, max_size=15), max_size=8),
       st.integers(1, 6), st.integers(1, 4))
def test_run_forwards_exactly_the_clean_documents(data, items, docs_words, n, min_words):
    """run() forwards, in order, exactly the documents contaminated() calls clean, and counts the rest as dropped."""
    deco = Decontaminator([" ".join(w) for w in items], n=n, min_words=min_words)
    docs_words = list(docs_words)
    if items and data.draw(st.booleans()):
        docs_words.append(data.draw(st.sampled_from(items)))  # often include a document equal to an item
    docs = [Document(text=data.draw(joined(w)), id=str(i), metadata={}) for i, w in enumerate(docs_words)]
    clean = [d.id for d in docs if not deco.contaminated(d.text)]
    out = [d.id for d in deco.run(iter(docs))]
    assert out == clean
    stats = deco.stats
    assert stats["total"].total == len(docs)
    assert stats["forwarded"].total == len(clean)
    assert stats["dropped_contaminated"].total == len(docs) - len(clean)


@settings(max_examples=40, deadline=None)
@given(st.data(), st.lists(st.lists(word, max_size=15), max_size=6))
def test_run_without_eval_texts_forwards_everything(data, docs_words):
    """With no evaluation texts (or only wordless ones) run() forwards every document unchanged."""
    docs = [Document(text=data.draw(joined(w)), id=str(i), metadata={}) for i, w in enumerate(docs_words)]
    for texts in ([], ["", " \n", "?!"]):
        out = list(Decontaminator(texts).run(iter(docs)))
        assert [(d.id, d.text) for d in out] == [(d.id, d.text) for d in docs]


def test_iter_items_independent_indexes_short_components(tmp_path):
    import json

    from rai.io import iter_items

    f = tmp_path / "eval.jsonl"
    f.write_text(
        json.dumps(
            {
                "question": "Care este capitala istorică a României?",
                "choices": ["Iași", "Târgoviște veche capitală domnească"],
                "answer": "București",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    items = list(iter_items([str(f)], ["question", "choices", "answer"], independent=True))
    assert "Care este capitala istorică a României?" in items
    assert "Târgoviște veche capitală domnească" in items
    assert "București" in items
    # Default mode preserves joined single-string behavior
    joined_items = list(iter_items([str(f)], ["question", "choices", "answer"]))
    assert len(joined_items) == 1
