import unicodedata

from rollm.text import diacritic_rate, normalize


def test_cedilla_mapped_to_comma_below():
    assert normalize("Ştefan şi ţara Ţepeş") == "Ștefan și țara Țepeș"


def test_decomposed_forms_compose():
    decomposed_cedilla = "s\u0327"  # s + combining cedilla
    decomposed_comma = "t\u0326"  # t + combining comma below
    assert normalize(decomposed_cedilla) == "ș"
    assert normalize(decomposed_comma) == "ț"


def test_case_and_diacritics_kept():
    s = "ĂÂÎȘȚ ăâîșț"
    assert normalize(s) == s


def test_output_is_nfc():
    s = normalize("a\u0306")  # a + combining breve
    assert s == "ă" and unicodedata.is_normalized("NFC", s)


def test_diacritic_rate():
    assert diacritic_rate("") == 0.0
    assert diacritic_rate("123 !!") == 0.0
    assert diacritic_rate("aș") == 0.5
    assert diacritic_rate("Romania este o tara") == 0.0


def test_cedilla_count_before_normalising():
    from rollm.text import cedilla_count

    assert cedilla_count("Ştefan şi ţara") == 3
    assert cedilla_count("s\u0327") == 1  # decomposed cedilla
    assert cedilla_count("Ștefan și țara") == 0  # comma-below is correct
    assert cedilla_count(normalize("Ştefan şi ţara")) == 0


def test_diacritic_letter_counts_case_folded_and_apart():
    from rollm.text import diacritic_letter_counts

    counts, letters = diacritic_letter_counts("Ăa â Î șȘ ț 12!")
    assert letters == 7
    assert counts == {"a_breve": 1, "a_circ": 1, "i_circ": 1, "s_comma": 2, "t_comma": 1}
    assert sum(counts.values()) / letters == diacritic_rate("Ăa â Î șȘ ț 12!")


def test_legacy_pattern_has_no_s_or_t():
    from rollm.text import diacritic_letter_counts

    counts, _ = diacritic_letter_counts("Aceasta este o tara frumoasă în care stă")
    assert counts["a_breve"] == 2 and counts["i_circ"] == 1
    assert counts["s_comma"] == counts["t_comma"] == 0


def test_word_counts_letters_only_case_folded():
    from rollm.text import word_counts

    assert word_counts("Casa casa CASA, 123 într-o casă!") == (4, 6)  # casa, într, o, casă
    assert word_counts("") == (0, 0)


def test_heaps_surplus_sign():
    import math

    from rollm.text import heaps_surplus

    assert math.isnan(heaps_surplus(0, 0, 1.67, 0.82))
    assert heaps_surplus(1, 1000, 1.67, 0.82) < -1  # one word repeated
    assert abs(heaps_surplus(round(1.67 * 1000**0.82), 1000, 1.67, 0.82)) < 0.01  # on the curve
    assert heaps_surplus(1000, 1000, 1.67, 0.82) > 0  # every word new


def test_fit_heaps_recovers_parameters_and_skips_short_blocks():
    import pytest

    from rollm.text import fit_heaps

    pairs = [(round(2.0 * n**0.7), n) for n in (100, 300, 1000, 5000, 20000)]
    fit = fit_heaps(pairs + [(5, 10), (40, 99)])  # blocks under 100 words are skipped
    assert fit.k == pytest.approx(2.0, rel=0.02) and fit.beta == pytest.approx(0.7, abs=0.01)
    assert fit.docs == 5 and fit.r2 > 0.999
    with pytest.raises(ValueError):
        fit_heaps([(5, 10)])
    with pytest.raises(ValueError):  # fixed-size chunks: no spread in length, no slope
        fit_heaps([(40, 1000), (50, 1000)])


def test_fit_heaps_weights_by_words():
    from rollm.text import fit_heaps

    on_curve = [(round(2.0 * n**0.7), n) for n in (1000, 3000, 10000, 30000)]
    outlier = [(90, 100)]  # a short, unusually rich block
    weighted = fit_heaps(on_curve + outlier)
    # the 100-word block carries little word mass, so the fit stays near the long blocks' curve
    assert abs(weighted.beta - 0.7) < 0.05


def test_degenerate_vocab():
    from rollm.text import is_degenerate_vocab

    assert is_degenerate_vocab(50, 1000)  # ratio 0.05
    assert not is_degenerate_vocab(500, 1000)
    assert not is_degenerate_vocab(10, 400)  # too short to judge


def test_punctuation_stats():
    from rollm.text import punctuation_stats

    assert punctuation_stats("Capitolul 1 ........ 5") == (8, 19)
    assert punctuation_stats("") == (0, 0)
    assert punctuation_stats("Ana are mere, nu?") == (2, 14)


def test_line_reject_reason():
    from rollm.text import line_reject_reason

    assert line_reject_reason("") is None and line_reject_reason("   ") is None
    assert line_reject_reason("Da.") == "short"
    assert line_reject_reason("| 12 | 34,5 | 67 | 89,0 | 2024 |") == "nonletter"
    assert line_reject_reason("Sursa: https://www.exemplu.ro/stiri/2024/articol-lung") == "url"
    assert line_reject_reason("Toate drepturile rezervate © 2024") == "boilerplate"
    assert line_reject_reason("Meniu") == "short"
    assert line_reject_reason("Contact") == "short"
    assert line_reject_reason("  Despre noi  ") == "boilerplate"
    assert line_reject_reason("Ministerul a publicat ieri noile reguli pentru bursele elevilor.") is None
    assert line_reject_reason("„Nu știu”, spuse ea.") is None  # dialogue survives the 8-character floor
    assert line_reject_reason("Acceptă cookie-urile pentru o experiență mai bună") == "boilerplate"
    assert line_reject_reason("Autentificare") == "boilerplate"
    # Legal and everyday prose that shares words with interface labels stays.
    for line in ["Certificat de înregistrare fiscală nr. 12345 din 2020.", "Înregistrarea a avut loc ieri.",
                 "Pentru acte, contactați autentificarea de la notar.", "Rețetă de cookie-uri cu ciocolată",
                 "Legea nr. 123/2020 din 12.03.2020", "Art. 5 alin. (2) lit. b)"]:
        assert line_reject_reason(line) is None, line


def test_canonical_url_and_domain():
    from rollm.text import canonical_url, url_domain

    assert canonical_url("https://www.Exemplu.ro:443/a/b/?utm_source=x&id=7#top") == "exemplu.ro/a/b?id=7"
    assert canonical_url("http://exemplu.ro/a/b?id=7") == "exemplu.ro/a/b?id=7"
    assert canonical_url("exemplu.ro:8080/x") == "exemplu.ro:8080/x"
    assert canonical_url("") == "" and canonical_url("not a url") == ""
    assert url_domain("https://stiri.exemplu.ro:8080/x") == "stiri.exemplu.ro"
    assert url_domain("") == ""
    assert canonical_url("https://știri.ro/a") == "xn--tiri-pxb.ro/a"
    assert url_domain("https://my_site.blogspot.com/x") == "my_site.blogspot.com"
    assert canonical_url("http://[::1]/x") == ""


def test_word_ngrams_normalise_and_fold_case():
    from rollm.text import word_ngrams

    assert word_ngrams("Ştefan cel Mare", 2) == {("ștefan", "cel"), ("cel", "mare")}
    assert word_ngrams("prea scurt", 3) == set()
