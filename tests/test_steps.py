from datetime import datetime

from datatrove.data import Document

from rai.steps import StandardMetadata


def run(meta):
    return next(StandardMetadata().run(iter([Document(text="x", id="1", metadata=meta)]))).metadata


def test_hplt_fields_mapped_and_rest_dropped():
    meta = {"source": "hplt2", "u": "https://a.ro", "ts": datetime(2024, 1, 2), "c": "text/html", "collection": "CC-2024", "pii": [[1, 2]]}
    assert run(meta) == {
        "source": "hplt2", "url": "https://a.ro", "date": "2024-01-02 00:00:00", "crawl": "CC-2024",
        "url_canonical": "a.ro", "domain": "a.ro",
    }


def test_fineweb_fields_and_same_keys_for_every_source():
    meta = {"source": "fineweb2", "url": "https://www.B.ro/x/?utm_source=f", "date": "2024", "dump": "CC-MAIN-2024",
            "language_score": 0.9}
    out = run(meta)
    assert out == {
        "source": "fineweb2", "url": "https://www.B.ro/x/?utm_source=f", "date": "2024", "crawl": "CC-MAIN-2024",
        "url_canonical": "b.ro/x", "domain": "b.ro",
    }
    assert set(run({"source": "x"})) == set(out) and run({"source": "x"})["url"] == ""


def test_normalizer_records_cedillas_then_fixes_them():
    from rai.steps import RomanianNormalizer

    docs = [Document(text="Ştefan şi ţara", id="1", metadata={}), Document(text="și", id="2", metadata={})]
    out = list(RomanianNormalizer().run(iter(docs)))
    assert out[0].text == "Ștefan și țara" and out[0].metadata["cedilla_count"] == 3
    assert out[1].metadata["cedilla_count"] == 0


def test_diacritic_annotator_rates_per_letter():
    from rai.steps import DiacriticAnnotator

    doc = next(DiacriticAnnotator().run(iter([Document(text="aăîș", id="1", metadata={})])))
    m = doc.metadata
    assert m["diacritic_rate"] == 0.75
    assert m["diacritic_rate_a_breve"] == m["diacritic_rate_i_circ"] == m["diacritic_rate_s_comma"] == 0.25
    assert m["diacritic_rate_a_circ"] == m["diacritic_rate_t_comma"] == 0.0
    assert m["nearly_diacritic_free"] is False  # too short to judge


def test_lexical_annotator():
    from rai.steps import LexicalAnnotator

    letters = "abcdefghijklmnopqrstuvwxyz"
    prose = " ".join("ro" + letters[i // 26] + letters[i % 26] for i in range(600)) + "."  # 600 distinct words
    toc = "Capitolul 1 " + "." * 300 + " 5"
    docs = [
        Document(text="formular " * 600, id="1", metadata={}),
        Document(text=prose, id="2", metadata={}),
        Document(text=toc, id="3", metadata={}),
        Document(text="", id="4", metadata={}),
    ]
    form, ok, dots, empty = LexicalAnnotator().run(iter(docs))
    assert (form.metadata["words"], form.metadata["unique_words"]) == (600, 1)
    assert form.metadata["degenerate_vocab"] is True and form.metadata["punct_dominated"] is False
    assert ok.metadata["degenerate_vocab"] is False and ok.metadata["punct_rate"] < 0.01
    assert dots.metadata["punct_dominated"] is True and dots.metadata["punct_rate"] > 0.9
    assert empty.metadata["words"] == 0 and empty.metadata["punct_rate"] == 0.0
    assert empty.metadata["degenerate_vocab"] is False and empty.metadata["punct_dominated"] is False


def test_line_filter_drops_debris_and_short_documents():
    from rai.steps import LineFilter

    prose = "Consiliul local a aprobat ieri bugetul pentru reabilitarea școlilor din județ."
    lines_in = [
        "Acasă",
        prose,
        "Acceptă cookie-urile pentru o experiență mai bună",
        "12.03.2024 | 14:55 | 1.234 | 5.678",
        "https://exemplu.ro/articol/foarte-lung-despre-ceva",
        prose,
        ("Articolul discută pe larg politica de cookie-uri a site-urilor de știri din România și efectele ei asupra "
         "cititorilor care nu vor să fie urmăriți."),
    ]
    text = "\n".join(lines_in)
    docs = [Document(text=text, id="1", metadata={}), Document(text="Acasă\nContact", id="2", metadata={})]
    kept = list(LineFilter(min_doc_chars=50).run(iter(docs)))
    assert len(kept) == 1
    lines = kept[0].text.split("\n")
    assert lines[:2] == [prose, prose] and len(lines) == 3
    assert "cookie" in lines[2]  # prose longer than 120 characters that mentions cookies stays
    assert kept[0].metadata["lines_removed"] == 4


def test_domain_cap_is_deterministic_and_global():
    from rai.steps import DomainCap

    docs = [Document(text="x" * 100, id=str(i), metadata={"domain": "big.ro"}) for i in range(1000)]
    docs += [Document(text="x" * 100, id=f"s{i}", metadata={"domain": "small.ro"}) for i in range(10)]
    docs += [Document(text="x", id="n", metadata={"domain": ""})]
    cap = DomainCap({"big.ro": 100_000, "small.ro": 1_000}, max_chars=10_000)
    kept = list(cap.run(iter(docs)))
    big = [d for d in kept if d.metadata["domain"] == "big.ro"]
    assert 70 <= len(big) <= 130  # about 10% of 1,000
    assert sum(d.metadata["domain"] == "small.ro" for d in kept) == 10
    assert any(d.id == "n" for d in kept)
    again = list(DomainCap({"big.ro": 100_000, "small.ro": 1_000}, max_chars=10_000).run(iter(docs)))
    assert [d.id for d in again] == [d.id for d in kept]


def test_decontaminator_drops_documents_sharing_an_ngram():
    from rai.steps import Decontaminator

    item = "Care este capitala Republicii Moldova și în ce an și-a declarat aceasta independența față de URSS?"
    leaked = Document(text="Pe forum cineva a întrebat: care este capitala Republicii Moldova și în ce an "
                           "și-a declarat aceasta independența față de URSS? Răspunsul a venit repede.", id="1")
    clean = Document(text="Chișinăul este capitala Republicii Moldova, un oraș cu multe parcuri.", id="2")
    out = list(Decontaminator([item], n=13).run(iter([leaked, clean])))
    assert [d.id for d in out] == ["2"]
    assert [d.id for d in Decontaminator([], n=13).run(iter([leaked, clean]))] == ["1", "2"]  # no sets: no-op


def test_decontaminator_matches_short_items_whole():
    from rai.steps import Decontaminator

    deco = Decontaminator(["Care este cel mai lung râu din România?", "Da"], n=13, min_words=6)
    assert (deco.items, deco.unchecked) == (2, 1)
    leaked = Document(text="Întrebare de concurs: care este cel mai lung râu din România? Mureșul.", id="1")
    near = Document(text="Care este cel mai lung râu din Europa?", id="2")
    assert [d.id for d in deco.run(iter([leaked, near]))] == ["2"]


def test_line_filter_normalises_line_breaks():
    from rai.steps import LineFilter

    prose = "Consiliul local a aprobat ieri bugetul pentru reabilitarea școlilor din județ."
    doc = Document(text=f"{prose}\r\nAcasă\r\n\r\n   \r\n\r\n{prose}", id="1", metadata={})
    (out,) = LineFilter(min_doc_chars=50).run(iter([doc]))
    assert out.text == f"{prose}\n\n{prose}"


def test_domain_cap_exempts_sources_and_zero_cap():
    from rai.steps import DomainCap

    docs = [Document(text="x", id=str(i), metadata={"domain": "lege.ro", "source": "institutional"})
            for i in range(50)]
    assert len(list(DomainCap({"lege.ro": 50}, 1, exempt_sources=["institutional"]).run(iter(docs)))) == 50
    assert len(list(DomainCap({"lege.ro": 50}, 0).run(iter(docs)))) == 50  # no cap rather than drop all


def test_iter_items_joins_fields(tmp_path):
    import json

    from rai.io import iter_items

    f = tmp_path / "items.jsonl"
    f.write_text(json.dumps({"question": "Capitala?", "choices": ["Iași", "București"], "answer": "B"}) + "\n")
    assert list(iter_items([str(f)], ["question", "choices", "answer"])) == ["Capitala? Iași București B"]


def test_romanian_pii_masker_step_and_cnp_masker_compat():
    from rai.steps import CNPMasker, RomanianPIIMasker
    from rai.text import CNP_PLACEHOLDER, EMAIL_PLACEHOLDER, PHONE_PLACEHOLDER

    doc = Document(text="CNP 1900101401233, email a@b.ro, tel 0722 12 34 56.", id="1", metadata={})
    (out,) = list(RomanianPIIMasker().run(iter([doc])))
    assert CNP_PLACEHOLDER in out.text
    assert EMAIL_PLACEHOLDER in out.text
    assert PHONE_PLACEHOLDER in out.text

    cnp_doc = Document(text="CNP 1900101401233", id="2", metadata={})
    (cnp_out,) = list(CNPMasker().run(iter([cnp_doc])))
    assert CNP_PLACEHOLDER in cnp_out.text


def test_pipeline_config_validation_and_domain_chars(tmp_path):
    import sys
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.parquet as pq
    import pytest
    import yaml

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from data.calibrate import evaluate_line_filter
    from data.pipeline import domain_chars, validate_config

    for cfg_name in ("sample.yaml", "full.yaml", "smoke.yaml", "exp1_scale.yaml"):
        cfg = yaml.safe_load((root / "configs" / cfg_name).read_text(encoding="utf-8"))
        validate_config(cfg)

    with pytest.raises(ValueError, match="unknown top-level"):
        validate_config({"output_dir": "out", "executor": "local", "sources": [{"name": "a", "kind": "jsonl", "path": "p"}]})
    with pytest.raises(ValueError, match="section 'filters'"):
        validate_config({
            "output_dir": "out",
            "filters": {"decontamination": {"paths": []}},
            "sources": [{"name": "a", "kind": "jsonl", "path": "p"}],
        })
    with pytest.raises(ValueError, match="limit must be an integer"):
        validate_config({
            "output_dir": "out",
            "sources": [{"name": "a", "kind": "hf", "dataset": "x/y", "limit": None}],
        })

    # Streaming domain_chars
    tbl = pa.table({
        "text": ["șase", "doi", None, "inst"],
        "metadata": [
            {"domain": "a.ro", "source": "web"},
            {"domain": "a.ro", "source": "web"},
            {"domain": "b.ro", "source": "web"},
            {"domain": "gov.ro", "source": "ro_institutional"},
        ],
    })
    pq.write_table(tbl, tmp_path / "part.parquet")
    counts, total = domain_chars(tmp_path, exempt_sources={"ro_institutional"})
    assert counts == {"a.ro": 7, "b.ro": 0}
    assert total == 11

    # Calibrate evaluate_line_filter respects LineFilter().clean + min_doc_chars
    long_prose = "Consiliul local a aprobat ieri bugetul pentru reabilitarea școlilor din județ. " * 4
    rep = evaluate_line_filter([
        {"text": long_prose, "keep": True, "slice": "prose"},
        {"text": "\n\nAcasă\n", "keep": False, "slice": "junk"},
    ])
    assert rep["overall"]["tp"] == 1 and rep["overall"]["tn"] == 1 and rep["overall"]["f1"] == 1.0
