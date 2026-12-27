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

    assert math.isnan(heaps_surplus(0, 0))
    assert heaps_surplus(1, 1000) < -1  # one word repeated
    assert abs(heaps_surplus(round(1.67 * 1000**0.82), 1000)) < 0.01  # on the curve
    assert heaps_surplus(1000, 1000) > 0  # every word new


def test_fit_heaps_recovers_parameters():
    import pytest

    from rollm.text import fit_heaps

    pairs = [(round(2.0 * n**0.7), n) for n in (50, 100, 300, 1000, 5000, 20000)]
    k, beta = fit_heaps(pairs + [(5, 10)])  # the short document is skipped
    assert k == pytest.approx(2.0, rel=0.02) and beta == pytest.approx(0.7, abs=0.01)
    with pytest.raises(ValueError):
        fit_heaps([(5, 10)])
    with pytest.raises(ValueError):
        fit_heaps([(40, 100), (50, 100)])
