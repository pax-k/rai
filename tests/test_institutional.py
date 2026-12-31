"""Offline tests for institutional text fetcher (roadmap S2 / S3)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.fetch_institutional import (
    check_robots_allowed,
    decode_html_bytes,
    has_tdm_opt_out,
    process_institutional_html,
)


def test_tdm_opt_out_and_robots_checks() -> None:
    assert has_tdm_opt_out({"TDM-Reservation": "1"}) is True
    assert has_tdm_opt_out({"X-Robots-Tag": "noai, nofollow"}) is True
    assert has_tdm_opt_out({}, '<meta name="tdm-reservation" content="1">') is True
    assert has_tdm_opt_out({}, "<meta content='1' name='tdm-reservation'>") is True
    assert has_tdm_opt_out({}, '<meta name="robots" content="index, noai">') is True
    assert has_tdm_opt_out({"Content-Type": "text/html"}, "<p>Legea 1/2025</p>") is False

    robots = "User-agent: *\nDisallow: /private/\nAllow: /public/\n"
    assert check_robots_allowed("https://example.ro/public/doc", robots) is True
    assert check_robots_allowed("https://example.ro/private/doc", robots) is False


def test_decode_html_bytes_honours_declared_charset() -> None:
    raw = "<p>România şi legea</p>".encode("iso-8859-2")
    decoded = decode_html_bytes(raw, {"Content-Type": "text/html; charset=iso-8859-2"})
    assert "România" in decoded and "\ufffd" not in decoded


def test_fetch_other_stratifies_heldout_across_files() -> None:
    from data.fetch_other import partition_rows

    rows = []
    for lang in ("py.json.gz", "rs.json.gz", "js.json.gz"):
        for i in range(10):
            rows.append({"text": f"{lang}:{i}:" + "x" * 90, "_source_file": lang})
    held, train_iter, _ = partition_rows(
        iter(rows), text_key="text", chars=1500, heldout_chars=600, n_files=3
    )
    langs_in_held = {t.split(":", 1)[0] for t in held}
    assert langs_in_held == {"py.json.gz", "rs.json.gz", "js.json.gz"}
    assert len(list(train_iter)) > 0


def test_process_institutional_html_masks_pii_and_normalizes() -> None:
    html = """<html><body><article>
      <p>Articolul 1. Cetăţeanul cu CNP 1850101123451 (email: ion@exemplu.ro) are dreptul la petiţie.</p>
    </article></body></html>"""
    rec = process_institutional_html("https://legislatie.just.ro/doc/1", html, "legislatie_just")
    assert rec is not None
    assert "1850101123451" not in rec.text
    assert "ion@exemplu.ro" not in rec.text
    assert "petiție" in rec.text  # cedilla -> comma-below
    assert rec.publisher == "legislatie_just"
