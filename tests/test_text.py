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
