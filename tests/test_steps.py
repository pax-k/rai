from datetime import datetime

from datatrove.data import Document

from rollm.steps import StandardMetadata


def run(meta):
    return next(StandardMetadata().run(iter([Document(text="x", id="1", metadata=meta)]))).metadata


def test_hplt_fields_mapped_and_rest_dropped():
    meta = {"source": "hplt2", "u": "https://a.ro", "ts": datetime(2024, 1, 2), "c": "text/html", "collection": "CC-2024", "pii": [[1, 2]]}
    assert run(meta) == {"source": "hplt2", "url": "https://a.ro", "date": "2024-01-02 00:00:00", "crawl": "CC-2024"}


def test_fineweb_fields_and_same_keys_for_every_source():
    meta = {"source": "fineweb2", "url": "https://b.ro", "date": "2024", "dump": "CC-MAIN-2024", "language_score": 0.9}
    out = run(meta)
    assert out == {"source": "fineweb2", "url": "https://b.ro", "date": "2024", "crawl": "CC-MAIN-2024"}
    assert set(run({"source": "x"})) == set(out) and run({"source": "x"})["url"] == ""


def test_normalizer_records_cedillas_then_fixes_them():
    from rollm.steps import RomanianNormalizer

    docs = [Document(text="Ştefan şi ţara", id="1", metadata={}), Document(text="și", id="2", metadata={})]
    out = list(RomanianNormalizer().run(iter(docs)))
    assert out[0].text == "Ștefan și țara" and out[0].metadata["cedilla_count"] == 3
    assert out[1].metadata["cedilla_count"] == 0


def test_diacritic_annotator_rates_per_letter():
    from rollm.steps import DiacriticAnnotator

    doc = next(DiacriticAnnotator().run(iter([Document(text="aăîș", id="1", metadata={})])))
    m = doc.metadata
    assert m["diacritic_rate"] == 0.75
    assert m["diacritic_rate_a_breve"] == m["diacritic_rate_i_circ"] == m["diacritic_rate_s_comma"] == 0.25
    assert m["diacritic_rate_a_circ"] == m["diacritic_rate_t_comma"] == 0.0
    assert m["nearly_diacritic_free"] is False  # too short to judge


def test_heaps_annotator():
    import math

    from rollm.steps import HeapsAnnotator

    docs = [Document(text="spam " * 500, id="1", metadata={}), Document(text="", id="2", metadata={})]
    rep, empty = HeapsAnnotator().run(iter(docs))
    assert (rep.metadata["words"], rep.metadata["unique_words"]) == (500, 1)
    assert rep.metadata["heaps_surplus"] < -1
    assert empty.metadata["words"] == 0 and math.isnan(empty.metadata["heaps_surplus"])
    on_curve = next(HeapsAnnotator(k=1.0, beta=1.0).run(iter([Document(text="a b c", id="3", metadata={})])))
    assert on_curve.metadata["heaps_surplus"] == 0.0
