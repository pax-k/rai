"""Romanian text normalisation and diacritic measurement.

Shared by the data pipeline and the tokenizer so both see the same text.
"""

from __future__ import annotations

import math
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


def cedilla_count(text: str) -> int:
    """Number of cedilla ş/ţ/Ş/Ţ, decomposed forms included.

    Count before `normalize`, which erases them. A source full of cedillas
    comes from legacy encodings or keyboards, which is a signal about it.
    """
    return sum(ch in CEDILLA_TO_COMMA for ch in unicodedata.normalize("NFC", text))


# ASCII names for each diacritic, used as metadata keys (one per letter, case folded).
DIACRITIC_NAMES = {"ă": "a_breve", "â": "a_circ", "î": "i_circ", "ș": "s_comma", "ț": "t_comma"}


def diacritic_letter_counts(text: str) -> tuple[dict[str, int], int]:
    """Return ({name: count} for each diacritic, alphabetic letters).

    Each letter counted apart, case folded, so a text with ă and î but no
    ș and ț (a legacy-encoding pattern) shows up as such. Expects
    normalised text: cedilla forms are not counted as ș/ț.
    """
    counts = dict.fromkeys(DIACRITIC_NAMES.values(), 0)
    letters = 0
    for ch in text:
        if ch.isalpha():
            letters += 1
            name = DIACRITIC_NAMES.get(ch.lower())
            if name:
                counts[name] += 1
    return counts, letters


# --- Heaps' law: vocabulary size against length ----------------------------
# A document of N words is expected to have about K * N**beta distinct words.
# Defaults from Neurograf's Romanian corpus; refit them on ours with fit_heaps.
HEAPS_K = 1.67
HEAPS_BETA = 0.82
_WORD_RE = re.compile(r"[^\W\d_]+")


def word_counts(text: str) -> tuple[int, int]:
    """Return (distinct words, words). Words are runs of letters, case folded."""
    words = _WORD_RE.findall(text.casefold())
    return len(set(words)), len(words)


def heaps_surplus(unique: int, total: int, k: float = HEAPS_K, beta: float = HEAPS_BETA) -> float:
    """log10(unique / (k * total**beta)); NaN for a document with no words.

    Below 0: fewer distinct words than expected (repetition, boilerplate,
    templates). Above 0: more (lists, keyword stuffing, broken OCR, mixed text).
    """
    if total <= 0:
        return math.nan
    return math.log10(unique / (k * total**beta))


def fit_heaps(pairs: list[tuple[int, int]], min_words: int = 50) -> tuple[float, float]:
    """Fit (k, beta) by least squares on log10(unique) = log10(k) + beta * log10(total).

    `pairs` are (unique, total) per document; documents under `min_words` are
    skipped, since short ones barely repeat any word and bend the fit.
    """
    pts = [(math.log10(t), math.log10(u)) for u, t in pairs if t >= min_words and u > 0]
    if len(pts) < 2:
        raise ValueError(f"need at least 2 documents with {min_words}+ words, got {len(pts)}")
    n = len(pts)
    mx = sum(x for x, _ in pts) / n
    my = sum(y for _, y in pts) / n
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    if sxx == 0:
        raise ValueError("all documents have the same length; cannot fit beta")
    beta = sum((x - mx) * (y - my) for x, y in pts) / sxx
    return 10 ** (my - beta * mx), beta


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
