"""Romanian text normalisation and diacritic measurement.

Shared by the data pipeline and the tokenizer so both see the same text.
"""

from __future__ import annotations

import re
import unicodedata

# Cedilla forms (legacy, wrong for Romanian) -> comma-below forms (correct).
CEDILLA_TO_COMMA = {
    "\u015f": "\u0219",  # ş -> ș
    "\u015e": "\u0218",  # Ş -> Ș
    "\u0163": "\u021b",  # ţ -> ț
    "\u0162": "\u021a",  # Ţ -> Ț
}
_CEDILLA_TABLE = str.maketrans(CEDILLA_TO_COMMA)

# Romanian diacritic letters after normalisation.
RO_DIACRITICS = frozenset("ăâîșțĂÂÎȘȚ")


def normalize(text: str) -> str:
    """Unicode NFC, then cedilla ş/ţ -> comma-below ș/ț.

    NFC first: a decomposed "s + U+0327" composes to "ş" and is then mapped;
    a decomposed "s + U+0326" composes straight to "ș".
    Never lowercases and never strips diacritics.
    """
    return unicodedata.normalize("NFC", text).translate(_CEDILLA_TABLE)


def diacritic_stats(text: str) -> tuple[int, int]:
    """Return (diacritic letters, alphabetic letters)."""
    letters = diacritics = 0
    for ch in text:
        if ch.isalpha():
            letters += 1
            if ch in RO_DIACRITICS:
                diacritics += 1
    return diacritics, letters


def diacritic_rate(text: str) -> float:
    """Share of letters that are Romanian diacritics (0.0 if no letters)."""
    d, n = diacritic_stats(text)
    return d / n if n else 0.0


# --- CNP (cod numeric personal) -------------------------------------------
# Format S YY MM DD JJ NNN C: sex/century 1-9, birth date, county code,
# serial, checksum. Checking the date, county and checksum keeps phone
# numbers, case numbers and other 13-digit strings from being masked.
_CNP_RE = re.compile(r"(?<!\d)[1-9]\d{12}(?!\d)")
_CNP_KEY = "279146358279"
_CNP_COUNTIES = {f"{i:02d}" for i in range(1, 53)} | {"70"}
CNP_PLACEHOLDER = "0000000000000"  # never a valid CNP (first digit 0)


def is_valid_cnp(s: str) -> bool:
    if len(s) != 13 or not s.isdigit() or s[0] == "0":
        return False
    month, day, county = int(s[3:5]), int(s[5:7]), s[7:9]
    if not (1 <= month <= 12 and 1 <= day <= 31 and county in _CNP_COUNTIES):
        return False
    check = sum(int(d) * int(k) for d, k in zip(s[:12], _CNP_KEY, strict=True)) % 11
    return int(s[12]) == (1 if check == 10 else check)


def mask_cnp(text: str, placeholder: str = CNP_PLACEHOLDER) -> tuple[str, int]:
    """Replace every valid CNP with `placeholder`; return (text, count)."""
    n = 0

    def sub(m: re.Match) -> str:
        nonlocal n
        if is_valid_cnp(m.group()):
            n += 1
            return placeholder
        return m.group()

    return _CNP_RE.sub(sub, text), n
