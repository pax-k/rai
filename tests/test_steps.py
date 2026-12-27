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
