from rollm.text import CNP_PLACEHOLDER, is_valid_cnp, mask_cnp

VALID = "1900101401233"  # 1 900101 40 123, checksum 3


def test_valid_cnp():
    assert is_valid_cnp(VALID)


def test_invalid_cnps():
    assert not is_valid_cnp("1900101401234")  # wrong checksum
    assert not is_valid_cnp("1901301401233")  # month 13
    assert not is_valid_cnp("1900101991233")  # county 99
    assert not is_valid_cnp("0900101401233")  # first digit 0
    assert not is_valid_cnp(CNP_PLACEHOLDER)


def test_mask_in_text():
    text = f"Numitul X, CNP {VALID}, domiciliat în Cluj. Dosar nr. 1234567890123."
    out, n = mask_cnp(text)
    assert n == 1
    assert VALID not in out and CNP_PLACEHOLDER in out
    assert "1234567890123" in out  # fails the checks, left alone


def test_not_inside_longer_numbers():
    out, n = mask_cnp(f"9{VALID}9")
    assert n == 0 and VALID in out
