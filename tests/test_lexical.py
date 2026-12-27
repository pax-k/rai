import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("lexical", Path("data/lexical.py"))
lexical = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lexical)


def doc(source, unique, words, **flags):
    return {"source": source, "unique_words": unique, "words": words, **flags}


def test_fits_each_source_on_its_own_curve():
    rows = [doc("web", round(2.0 * n**0.75), n) for n in (200, 1000, 2000, 3000, 8000)]
    rows += [doc("legal", round(1.0 * n**0.65), n) for n in (200, 1000, 2000, 3000, 8000)]
    rep = lexical.report(rows)
    assert rep["web"]["fit"]["beta"] == pytest.approx(0.75, abs=0.01)
    assert rep["legal"]["fit"]["beta"] == pytest.approx(0.65, abs=0.01)
    assert rep["web"]["window_docs"] == 3  # 1,000-4,000 words
    assert rep["web"]["residual_sd"] < 0.01


def test_flagged_mass_and_unfittable_source():
    rows = [
        doc("pdf", 50, 1000, degenerate_vocab=True),
        doc("pdf", 600, 1000, punct_dominated=True),
        doc("pdf", 700, 2000),
        doc("books", 4000, 15000),
        doc("books", 4100, 15000),  # fixed-size chunks: no slope
    ]
    rep = lexical.report(rows)
    assert rep["pdf"]["degenerate_mass"] == pytest.approx(0.25)
    assert rep["pdf"]["punct_dominated_mass"] == pytest.approx(0.25)
    assert rep["books"]["fit"] is None and "same length" in rep["books"]["fit_error"]
