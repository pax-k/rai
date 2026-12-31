import itertools
import unicodedata

from hypothesis import given
from hypothesis import strategies as st

from rai.text import diacritic_rate, normalize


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
    from rai.text import cedilla_count

    assert cedilla_count("Ştefan şi ţara") == 3
    assert cedilla_count("s\u0327") == 1  # decomposed cedilla
    assert cedilla_count("Ștefan și țara") == 0  # comma-below is correct
    assert cedilla_count(normalize("Ştefan şi ţara")) == 0


def test_diacritic_letter_counts_case_folded_and_apart():
    from rai.text import diacritic_letter_counts

    counts, letters = diacritic_letter_counts("Ăa â Î șȘ ț 12!")
    assert letters == 7
    assert counts == {"a_breve": 1, "a_circ": 1, "i_circ": 1, "s_comma": 2, "t_comma": 1}
    assert sum(counts.values()) / letters == diacritic_rate("Ăa â Î șȘ ț 12!")


def test_legacy_pattern_has_no_s_or_t():
    from rai.text import diacritic_letter_counts

    counts, _ = diacritic_letter_counts("Aceasta este o tara frumoasă în care stă")
    assert counts["a_breve"] == 2 and counts["i_circ"] == 1
    assert counts["s_comma"] == counts["t_comma"] == 0


def test_word_counts_letters_only_case_folded():
    from rai.text import word_counts

    assert word_counts("Casa casa CASA, 123 într-o casă!") == (4, 6)  # casa, într, o, casă
    assert word_counts("") == (0, 0)


def test_heaps_surplus_sign():
    import math

    from rai.text import heaps_surplus

    assert math.isnan(heaps_surplus(0, 0, 1.67, 0.82))
    assert heaps_surplus(1, 1000, 1.67, 0.82) < -1  # one word repeated
    assert abs(heaps_surplus(round(1.67 * 1000**0.82), 1000, 1.67, 0.82)) < 0.01  # on the curve
    assert heaps_surplus(1000, 1000, 1.67, 0.82) > 0  # every word new


def test_fit_heaps_recovers_parameters_and_skips_short_blocks():
    import pytest

    from rai.text import fit_heaps

    pairs = [(round(2.0 * n**0.7), n) for n in (100, 300, 1000, 5000, 20000)]
    fit = fit_heaps(pairs + [(5, 10), (40, 99)])  # blocks under 100 words are skipped
    assert fit.k == pytest.approx(2.0, rel=0.02) and fit.beta == pytest.approx(0.7, abs=0.01)
    assert fit.docs == 5 and fit.r2 > 0.999
    with pytest.raises(ValueError):
        fit_heaps([(5, 10)])
    with pytest.raises(ValueError):  # fixed-size chunks: no spread in length, no slope
        fit_heaps([(40, 1000), (50, 1000)])


def test_fit_heaps_weights_by_words():
    from rai.text import fit_heaps

    on_curve = [(round(2.0 * n**0.7), n) for n in (1000, 3000, 10000, 30000)]
    outlier = [(90, 100)]  # a short, unusually rich block
    weighted = fit_heaps(on_curve + outlier)
    # the 100-word block carries little word mass, so the fit stays near the long blocks' curve
    assert abs(weighted.beta - 0.7) < 0.05


def test_degenerate_vocab():
    from rai.text import is_degenerate_vocab

    assert is_degenerate_vocab(50, 1000)  # ratio 0.05
    assert not is_degenerate_vocab(500, 1000)
    assert not is_degenerate_vocab(10, 400)  # too short to judge


def test_punctuation_stats():
    from rai.text import punctuation_stats

    assert punctuation_stats("Capitolul 1 ........ 5") == (8, 19)
    assert punctuation_stats("") == (0, 0)
    assert punctuation_stats("Ana are mere, nu?") == (2, 14)


def test_line_reject_reason():
    from rai.text import line_reject_reason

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
    from rai.text import canonical_url, url_domain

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
    from rai.text import word_ngrams

    assert word_ngrams("Ştefan cel Mare", 2) == {("ștefan", "cel"), ("cel", "mare")}
    assert word_ngrams("prea scurt", 3) == set()


def _make_valid_ro_iban(bank: str = "AAAA", account: str = "1B31007593840000") -> str:
    rearranged = bank + account + "RO00"
    expanded = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    check = 98 - (int(expanded) % 97)
    return f"RO{check:02d}{bank}{account}"


def test_extended_pii_iban_email_phone_ro():
    from rai.text import (
        EMAIL_PLACEHOLDER,
        IBAN_PLACEHOLDER,
        PHONE_PLACEHOLDER,
        is_valid_iban,
        mask_iban,
        mask_phone_ro,
        mask_pii,
    )

    valid_iban = _make_valid_ro_iban("RNCB", "0082044173200001")
    spaced_iban = " ".join(valid_iban[i : i + 4] for i in range(0, 24, 4))
    bad_iban = "RO00RNCB0082044173200001"  # wrong checksum

    assert is_valid_iban(valid_iban)
    assert is_valid_iban(spaced_iban)
    assert not is_valid_iban(bad_iban)
    assert not is_valid_iban("RO4912340082044173200001")  # numeric bank code invalid for RO

    masked, n = mask_iban(f"Cont: {spaced_iban}, invalid: {bad_iban}.")
    assert n == 1
    assert IBAN_PLACEHOLDER in masked and bad_iban in masked

    # Phones: mobile + landline masked; law numbers and plain integers untouched.
    p_text = "Sunați la +40 722 123 456 sau 021-311-2233; Legea 123/2020 art. 1234567890."
    p_masked, p_n = mask_phone_ro(p_text)
    assert p_n == 2
    assert p_masked.count(PHONE_PLACEHOLDER) == 2
    assert "Legea 123/2020" in p_masked and "1234567890" in p_masked

    body = "190010140001"
    check = sum(int(d) * int(k) for d, k in zip(body, "279146358279", strict=True)) % 11
    valid_cnp = body + str(1 if check == 10 else check)
    full = f"CNP {valid_cnp}, IBAN {valid_iban}, mail ion.popescu@exemplu.ro, tel 0744.555.666."
    out, counts = mask_pii(full)
    assert counts == {"cnp": 1, "iban": 1, "email": 1, "phone_ro": 1}
    assert IBAN_PLACEHOLDER in out and EMAIL_PLACEHOLDER in out and PHONE_PLACEHOLDER in out
    assert "ion.popescu@exemplu.ro" not in out and "0744.555.666" not in out


@given(
    bank=st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ", min_size=4, max_size=4),
    account=st.text(alphabet="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ", min_size=16, max_size=16),
)
def test_property_valid_ro_iban_is_always_masked(bank: str, account: str):
    from rai.text import IBAN_PLACEHOLDER, is_valid_iban, mask_iban

    iban = _make_valid_ro_iban(bank, account)
    assert is_valid_iban(iban)
    out, n = mask_iban(f"Plata în contul {iban} confirmată.")
    assert n == 1
    assert iban not in out and IBAN_PLACEHOLDER in out


def test_detect_pii_and_find_pii_match_mask_pii_without_echoing_raw_text():
    from rai.text import detect_pii, find_pii, mask_pii

    body = "190010140001"
    check = sum(int(d) * int(k) for d, k in zip(body, "279146358279", strict=True)) % 11
    valid_cnp = body + str(1 if check == 10 else check)
    valid_iban = _make_valid_ro_iban("RNCB", "0082044173200001")
    text = f"CNP {valid_cnp}, IBAN {valid_iban}, mail ion.popescu@exemplu.ro, tel +40 722 123 456."

    findings = find_pii(text)
    assert [f.kind for f in findings] == ["cnp", "iban", "email", "phone_ro"]
    # Non-overlapping, sorted spans, and PIIFinding never stores raw text
    for prev, cur in itertools.pairwise(findings):
        assert prev.end <= cur.start
    for f in findings:
        assert valid_cnp not in repr(f)
        assert valid_iban not in repr(f)
        assert "ion.popescu@exemplu.ro" not in repr(f)

    _, mask_counts = mask_pii(text)
    assert detect_pii(text) == mask_counts == {"cnp": 1, "iban": 1, "email": 1, "phone_ro": 1}


def test_shared_golden_vectors_parity():
    import json
    from pathlib import Path

    from rai.text import cedilla_count, detect_pii, fold_diacritics, mask_pii, word_ngrams

    vec_path = Path(__file__).parent / "fixtures/posttrain/ro_text_golden_vectors.json"
    vectors = json.loads(vec_path.read_text(encoding="utf-8"))

    for case in vectors["normalize_cases"]:
        norm = normalize(case["input"])
        assert norm == case["expected"], case["name"]
        assert unicodedata.is_normalized("NFC", norm), case["name"]
        assert normalize(norm) == norm, f"not idempotent: {case['name']}"
        assert cedilla_count(case["input"]) == case["expected_cedilla_count"], case["name"]

    for case in vectors["fold_diacritics_cases"]:
        assert fold_diacritics(case["input"]) == case["expected"]

    for case in vectors["word_ngram_cases"]:
        expected = {tuple(g) for g in case["expected"]}
        assert word_ngrams(case["input"], case["n"]) == expected

    for case in vectors["pii_cases"]:
        assert detect_pii(case["input"]) == case["expected_counts"], case["name"]
        _, mask_counts = mask_pii(case["input"])
        assert mask_counts == case["expected_counts"], case["name"]


def test_mask_pii_iban_before_cnp_and_extended_phones():
    from rai.text import IBAN_PLACEHOLDER, PHONE_PLACEHOLDER, detect_pii, mask_phone_ro, mask_pii

    # Construct a valid RO IBAN whose last 13 digits are ALSO a valid CNP (1900101401233).
    cnp_tail = "1900101401233"
    iban_with_cnp_tail = _make_valid_ro_iban("RNCB", "000" + cnp_tail)
    text = f"Cont bancar: {iban_with_cnp_tail}."
    out, counts = mask_pii(text)
    assert counts == {"cnp": 0, "iban": 1, "email": 0, "phone_ro": 0}
    assert out == f"Cont bancar: {IBAN_PLACEHOLDER}."
    assert detect_pii(text) == counts

    # Extended RO phones: 037x and pair-grouped 07xx xx xx xx
    phones = "Sună la 0372 123 456, +40 374.111.222, 0722 12 34 56 sau +40 744-11-22-33."
    p_out, p_n = mask_phone_ro(phones)
    assert p_n == 4
    assert p_out.count(PHONE_PLACEHOLDER) == 4
