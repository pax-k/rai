"""Romanian text normalisation and diacritic measurement.

Shared by the data pipeline and the tokenizer so both see the same text.
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import NamedTuple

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


_COMMA_LETTERS = frozenset("\u0219\u021b\u0218\u021a")  # ș ț Ș Ț


def _fix_stray_cedillas(text: str) -> str:
    """Turn cedillas (U+0327) that NFC would compose with a mapped ș/ț into comma-below marks (U+0326).

    Such a cedilla follows the letter within its run of combining marks, with only marks of a lower
    combining class (overlays, nukta) or other such cedillas before it; any other mark of class 202 or
    more blocks it, as in NFC.
    """
    chars = list(text)
    for i, ch in enumerate(chars):
        if ch not in _COMMA_LETTERS:
            continue
        for j in range(i + 1, len(chars)):
            c = chars[j]
            if c == "\u0327":
                chars[j] = "\u0326"
                continue
            ccc = unicodedata.combining(c)
            if ccc == 0 or ccc >= 202:
                break
    return "".join(chars)


def normalize(text: str) -> str:
    """Unicode NFC, then cedilla ş/ţ -> comma-below ș/ț.

    NFC first: a decomposed "s + U+0327" composes to "ş" and is then mapped;
    a decomposed "s + U+0326" composes straight to "ș".
    Never lowercases and never strips diacritics.

    A ş with further cedillas stacked on it ("ş" + U+0327 ...) leaves "ș" +
    U+0327 after the mapping, which is not NFC, and NFC would rebuild ş from
    it. Those cedillas become comma-below marks too, and NFC runs once more.
    The result is NFC, has no cedilla letter, and does not change when
    normalised again, here or in the tokenizer. The cost stays linear.
    """
    out = unicodedata.normalize("NFC", text).translate(_CEDILLA_TABLE)
    if "\u0327" in out:
        fixed = _fix_stray_cedillas(out)
        if fixed != out:
            out = unicodedata.normalize("NFC", fixed)
    return out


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


# --- Lexical signals: Heaps' law, degenerate blocks, punctuation ----------
# A block of N words has about K * N**beta distinct words (Heaps' law). K and
# beta differ by source, and one pooled fit runs a single line through several
# parallel ones (Neurograf, Sections 2.3 and 2.6). So the pipeline records only
# the counts; fits and residuals are computed per source afterwards
# (data/lexical.py), comparing blocks only within a fixed length window.
_WORD_RE = re.compile(r"[^\W\d_]+")


class HeapsFit(NamedTuple):
    k: float
    beta: float
    r2: float  # weighted, in log space
    docs: int  # documents the fit used


def word_counts(text: str) -> tuple[int, int]:
    """Return (distinct words, words). Words are runs of letters, case folded."""
    words = _WORD_RE.findall(text.casefold())
    return len(set(words)), len(words)


def heaps_surplus(unique: int, total: int, k: float, beta: float) -> float:
    """log10(unique / (k * total**beta)) against a source's own fit; NaN with no words.

    Below 0: fewer distinct words than the source's length predicts (repetition,
    templates, forms); above 0: more (lists, keyword stuffing, mixed text).
    """
    if total <= 0 or unique <= 0:
        return math.nan
    return math.log10(unique / (k * total**beta))


def fit_heaps(pairs: list[tuple[int, int]], min_words: int = 100) -> HeapsFit:
    """Fit log10(unique) = log10(k) + beta * log10(total) by least squares weighted by words.

    `pairs` are (unique, total) per document of one source. As in Neurograf
    (Section 2.3): blocks under `min_words` are skipped, the fit is mass-weighted
    by word count, and log V is regressed directly, never log(V/N), whose slope
    is an artefact of N on both sides.
    """
    pts = [(math.log10(t), math.log10(u), t) for u, t in pairs if t >= min_words and u > 0]
    if len(pts) < 2:
        raise ValueError(f"need at least 2 documents with {min_words}+ words, got {len(pts)}")
    sw = sum(w for *_, w in pts)
    mx = sum(x * w for x, _, w in pts) / sw
    my = sum(y * w for _, y, w in pts) / sw
    sxx = sum(w * (x - mx) ** 2 for x, _, w in pts)
    if sxx == 0:
        raise ValueError("all documents have the same length; beta cannot be fitted")
    beta = sum(w * (x - mx) * (y - my) for x, y, w in pts) / sxx
    intercept = my - beta * mx
    ss_res = sum(w * (y - intercept - beta * x) ** 2 for x, y, w in pts)
    ss_tot = sum(w * (y - my) ** 2 for _, y, w in pts)
    r2 = 1 - ss_res / ss_tot if ss_tot else 1.0
    return HeapsFit(10**intercept, beta, r2, len(pts))


def is_degenerate_vocab(unique: int, total: int, max_ratio: float = 0.15, min_words: int = 500) -> bool:
    """A long block whose vocabulary has collapsed: forms, tables, repeated templates.

    Neurograf's measure (Section 2.7): distinct/total words below 0.15 at 500+
    words; 31.9% of administrative PDF mass and 12.3% of justice text, against
    2.3% of HPLT.
    """
    return total >= min_words and unique / total < max_ratio


def punctuation_stats(text: str) -> tuple[int, int]:
    """Return (punctuation characters, non-whitespace characters).

    Punctuation is any Unicode category P*. Running prose sits at a few
    percent; tables of contents with dot leaders and similar debris far above.
    """
    punct = visible = 0
    for ch in text:
        if not ch.isspace():
            visible += 1
            if unicodedata.category(ch).startswith("P"):
                punct += 1
    return punct, visible


# --- Line filters (RoBaseLM, Neurograf Appendix A.2) -----------------------
# Interface debris that survives extraction: cookie banners, share buttons,
# navigation. Matched only on short lines, so prose that mentions cookies stays.
# Multi-word interface phrases anywhere in a short line; single-word labels
# ("Autentificare", "Newsletter") only as the whole line, since words such as
# "înregistrare" and "autentificare" are common in legal and administrative prose.
BOILERPLATE_RE = re.compile(
    r"\b(?:(?:accept[ăa]?|accepta[țt]i|folosim|utiliz[ăa]m|folose[șs]te|utilizeaz[ăa]) (?:toate )?cookie"
    r"|politica (?:de )?(?:cookie|confiden[țt]ialitate)|termeni [șs]i condi[țt]ii|toate drepturile rezervate"
    r"|all rights reserved|this (?:site|website) uses cookies|we use cookies|aboneaz[ăa]-te"
    r"|distribuie pe|share on|adaug[ăa] [îi]n co[șs]|co[șs]ul meu|cite[șs]te mai mult|click aici"
    r"|apas[ăa] aici|logheaz[ăa]-te|las[ăa] un comentariu)\b"
    # A comment counter only as the line itself, perhaps with a share link after it: in prose,
    # "comentarii (3)" can be a count of submissions on a bill.
    r"|^\W*comentarii \(\d+\)(?:\W+\w+){0,2}\W*$"
    r"|^\W*(?:acas[ăa]|contact|despre noi|home|meniu|autentificare|[îi]nregistrare|newsletter|login"
    r"|cookies?|logare|cont nou|co[șs]ul meu)\W*$",
    re.IGNORECASE,
)
_WORD2_RE = re.compile(r"[^\W\d_]{2,}")
_URL_RE = re.compile(r"(https?://|www\.)\S+|\b[\w.-]+@[\w-]+\.[\w.]+\b", re.IGNORECASE)


def line_reject_reason(
    line: str,
    min_chars: int = 8,
    max_nonletter: float = 0.5,
    boilerplate_max_chars: int = 120,
) -> str | None:
    """Why a line should be dropped, or None to keep it. Blank lines are kept.

    - "short": fewer than `min_chars` visible characters (Neurograf A.2 uses 8;
      RoBaseLM drops fragments under 40, which also drops dialogue and headings).
    - "nonletter": more than `max_nonletter` of visible characters are not
      letters and the line has fewer than three words of two or more letters:
      digit tables, symbol runs (RoBaseLM). Legal references such as
      "Legea nr. 123/2020 din 12.03.2020" have the words and stay.
    - "url": URLs or e-mail addresses make up most of the line.
    - "boilerplate": a short line with a navigation, cookie or share phrase.
    """
    stripped = line.strip()
    if not stripped:
        return None
    visible = [c for c in stripped if not c.isspace()]
    if len(visible) < min_chars:
        return "short"
    letters = sum(c.isalpha() for c in visible)
    if 1 - letters / len(visible) > max_nonletter and len(_WORD2_RE.findall(stripped)) < 3:
        return "nonletter"
    url_chars = sum(len(m.group()) for m in _URL_RE.finditer(stripped))
    if url_chars > len(stripped) / 2:
        return "url"
    if len(stripped) <= boilerplate_max_chars and BOILERPLATE_RE.search(stripped):
        return "boilerplate"
    return None


# --- URLs and domains ------------------------------------------------------
_HOST_RE = re.compile(r"^[a-z0-9_-]+(\.[a-z0-9_-]+)+$")  # needs a dot; IP literals have none
_TRACKING = re.compile(r"^(utm_\w+|fbclid|gclid|yclid|mc_cid|mc_eid|ref|ref_src|igshid|_ga)$", re.IGNORECASE)


def canonical_url(url: str) -> str:
    """Scheme-less, lower-case host without "www.", default port, fragment and
    tracking parameters, and without a trailing slash; "" if there is no host.
    Unicode hosts (știri.ro) are IDNA-encoded; IPv6 literals give "".

    Two crawls of the same page then share one key, for URL-level
    deduplication and per-domain caps (RoBaseLM).
    """
    from urllib.parse import parse_qsl, urlencode, urlsplit

    url = url.strip()
    if not url:
        return ""
    parts = urlsplit(url if "://" in url else "http://" + url)
    host = (parts.hostname or "").lower().rstrip(".")
    if not host.isascii():
        try:
            host = host.encode("idna").decode("ascii")
        except UnicodeError:
            return ""
    while host.startswith("www."):  # before the check, so "www.ro" is not left as a bare "ro"
        host = host[4:]
    if not _HOST_RE.match(host):
        return ""
    try:
        port = parts.port
    except ValueError:  # malformed port
        port = None
    netloc = host if port in (None, 80, 443) else f"{host}:{port}"
    query = urlencode(sorted((k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not _TRACKING.match(k)))
    path = parts.path.rstrip("/")
    return netloc + path + (f"?{query}" if query else "")


def url_domain(url: str) -> str:
    """Host of `url` without "www." and port; "" if none. Subdomains stay apart."""
    return canonical_url(url).split("/", 1)[0].split("?", 1)[0].split(":", 1)[0]


# --- Decontamination -------------------------------------------------------
def fold_diacritics(text: str) -> str:
    """Strip combining diacritical marks after NFKD decomposition for diacritic-folded matching."""
    decomposed = unicodedata.normalize("NFKD", normalize(text))
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def ngram_words(text: str) -> list[str]:
    """Words for n-gram matching: runs of letters or digits, after normalisation and case folding."""
    return re.findall(r"\w+", normalize(text).casefold())


def word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    """Word n-grams of `text` (see ngram_words); empty if it has fewer than n words."""
    words = ngram_words(text)
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


# --- CNP (cod numeric personal) -------------------------------------------
# Format S YY MM DD JJ NNN C: sex/century 1-9, birth date, county code,
# serial, checksum. Checking the date, county and checksum keeps phone
# numbers, case numbers and other 13-digit strings from being masked.
_CNP_RE = re.compile(r"(?<![0-9])[1-9][0-9]{12}(?![0-9])")  # ASCII digits only
_CNP_KEY = "279146358279"
_CNP_COUNTIES = {f"{i:02d}" for i in range(1, 53)} | {"70"}
CNP_PLACEHOLDER = "0000000000000"  # never a valid CNP (first digit 0)


def is_valid_cnp(s: str) -> bool:
    """True for 13 ASCII digits with a valid sex digit, month, day, county and checksum; never raises."""
    if len(s) != 13 or not (s.isascii() and s.isdigit()) or s[0] == "0":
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


# --- Extended Romanian PII (D6: IBAN mod-97, RO phone, e-mail) -------------
# Pure-Python, zero external dependencies — shared by `rai` and `sft-quality-toolkit`.
IBAN_PLACEHOLDER = "<IBAN>"
PHONE_PLACEHOLDER = "<PHONE_RO>"
EMAIL_PLACEHOLDER = "<EMAIL>"

_IBAN_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z]{2}[0-9]{2}(?:[A-Za-z0-9]{11,30}|(?:[ -][A-Za-z0-9]{4}){2,7}(?:[ -][A-Za-z0-9]{1,4})?)(?![A-Za-z0-9])"
)
_EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9.-])")
_PHONE_RO_RE = re.compile(
    r"(?<!\d)(?:\+40|0040|0)[\s.-]?(?:"
    r"7[0-9]{2}(?:[\s.-]?\d{3}[\s.-]?\d{3}|[\s.-]?\d{2}[\s.-]?\d{2}[\s.-]?\d{2})"
    r"|[23]1[\s.-]?\d{3}[\s.-]?\d{4}"
    r"|(?:[23][2-6][0-9]|37[0-9])(?:[\s.-]?\d{3}[\s.-]?\d{3}|[\s.-]?\d{2}[\s.-]?\d{2}[\s.-]?\d{2})"
    r")(?!\d)"
)


def is_valid_iban(s: str) -> bool:
    """True for an ISO 13616 IBAN passing MOD-97 checksum (spaces/hyphens allowed); never raises.

    Enforces Romania's 24-character structure (`RO` + 2 check digits + 4-letter bank code + 16 alnum)
    when the country prefix is `RO`.
    """
    compact = s.replace(" ", "").replace("-", "").upper()
    if not (15 <= len(compact) <= 34) or not compact.isascii():
        return False
    if not (compact[:2].isalpha() and compact[2:4].isdigit() and compact[4:].isalnum()):
        return False
    if compact.startswith("RO") and (len(compact) != 24 or not compact[4:8].isalpha()):
        return False
    rearranged = compact[4:] + compact[:4]
    expanded = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    return int(expanded) % 97 == 1


def mask_iban(text: str, placeholder: str = IBAN_PLACEHOLDER) -> tuple[str, int]:
    """Replace every MOD-97-valid IBAN with `placeholder`; return (text, count)."""
    n = 0

    def sub(m: re.Match) -> str:
        nonlocal n
        raw = m.group()
        if is_valid_iban(raw):
            n += 1
            return placeholder
        # If a spaced IBAN was followed by a short 1-4 char word (e.g. `RO49 ... 0001 in`),
        # trim trailing space-separated tokens until valid.
        parts = re.split(r"([ -])", raw)
        while len(parts) >= 3:
            tail = parts[-2] + parts[-1]
            parts = parts[:-2]
            prefix = "".join(parts)
            if is_valid_iban(prefix):
                n += 1
                return placeholder + tail + raw[len(prefix) + len(tail) :]
        return raw

    return _IBAN_CANDIDATE_RE.sub(sub, text), n


def mask_email(text: str, placeholder: str = EMAIL_PLACEHOLDER) -> tuple[str, int]:
    """Replace e-mail addresses with `placeholder`; return (text, count)."""
    return _EMAIL_RE.subn(placeholder, text)


def mask_phone_ro(text: str, placeholder: str = PHONE_PLACEHOLDER) -> tuple[str, int]:
    """Replace Romanian mobile/landline phone numbers with `placeholder`; return (text, count)."""
    return _PHONE_RO_RE.subn(placeholder, text)


def mask_pii(text: str) -> tuple[str, dict[str, int]]:
    """Mask IBANs, CNPs, e-mails, and Romanian phone numbers in safe order; return (text, counts)."""
    out, n_iban = mask_iban(text)
    out, n_cnp = mask_cnp(out)
    out, n_email = mask_email(out)
    out, n_phone = mask_phone_ro(out)
    return out, {"cnp": n_cnp, "iban": n_iban, "email": n_email, "phone_ro": n_phone}


class PIIFinding(NamedTuple):
    """Location-only Romanian PII match (never stores or echoes raw sensitive text)."""

    kind: str  # "cnp" | "iban" | "email" | "phone_ro"
    start: int
    end: int


def _overlaps(start: int, end: int, spans: list[PIIFinding]) -> bool:
    return any(start < f.end and f.start < end for f in spans)


def find_pii(text: str) -> list[PIIFinding]:
    """Return sorted, non-overlapping Romanian PII spans (type + offsets only; never echoes raw text).

    Uses the exact same validation rules and precedence as `mask_pii` (`iban` -> `cnp` -> `email` ->
    `phone_ro`) so read-only auditors (such as `sft-quality-toolkit`) agree with `rai` masking.
    """
    findings: list[PIIFinding] = []

    for m in _IBAN_CANDIDATE_RE.finditer(text):
        raw = m.group()
        span_end: int | None = None
        if is_valid_iban(raw):
            span_end = m.end()
        else:
            parts = re.split(r"([ -])", raw)
            while len(parts) >= 3:
                parts = parts[:-2]
                prefix = "".join(parts)
                if is_valid_iban(prefix):
                    span_end = m.start() + len(prefix)
                    break
        if span_end is not None and not _overlaps(m.start(), span_end, findings):
            findings.append(PIIFinding("iban", m.start(), span_end))

    for m in _CNP_RE.finditer(text):
        if is_valid_cnp(m.group()) and not _overlaps(m.start(), m.end(), findings):
            findings.append(PIIFinding("cnp", m.start(), m.end()))

    for m in _EMAIL_RE.finditer(text):
        if not _overlaps(m.start(), m.end(), findings):
            findings.append(PIIFinding("email", m.start(), m.end()))

    for m in _PHONE_RO_RE.finditer(text):
        if not _overlaps(m.start(), m.end(), findings):
            findings.append(PIIFinding("phone_ro", m.start(), m.end()))

    findings.sort(key=lambda f: (f.start, f.end))
    return findings


def detect_pii(text: str) -> dict[str, int]:
    """Return per-type Romanian PII hit counts without modifying text or echoing raw values."""
    counts = {"cnp": 0, "iban": 0, "email": 0, "phone_ro": 0}
    for finding in find_pii(text):
        counts[finding.kind] += 1
    return counts
