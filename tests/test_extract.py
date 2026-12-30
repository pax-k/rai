"""Tests for HTML/PDF extraction and diacritic survival verification (roadmap S1)."""

from __future__ import annotations

from datatrove.data import Document

from rai.extract import HtmlExtractor, check_diacritic_survival


def test_html_extractor_preserves_romanian_diacritics() -> None:
    html = """<!doctype html>
    <html lang="ro"><body><article>
      <h1>Constituția României</h1>
      <p>Cetățenii sunt egali în fața legii și a autorităților publice, fără privilegii și fără discriminări.</p>
      <p>Nimeni nu este mai presus de lege. Școala și educația sunt garantate.</p>
    </article></body></html>"""
    docs = list(HtmlExtractor().run([Document(text=html, id="d1")]))
    assert len(docs) == 1
    assert "Cetățenii" in docs[0].text
    assert "fața" in docs[0].text
    assert docs[0].metadata["extractor"] == "trafilatura"


def test_diacritic_survival_check_pass_and_fail() -> None:
    ref = ["România are școli, universități și instituții publice."]
    ok = check_diacritic_survival(ref, ref, min_survival_rate=0.95)
    assert ok.passed is True
    assert ok.survival_rate == 1.0

    corrupted = ["Romania are scoli, universitati si institutii publice."]
    bad = check_diacritic_survival(corrupted, ref, min_survival_rate=0.95)
    assert bad.passed is False
    assert bad.survival_rate == 0.0
