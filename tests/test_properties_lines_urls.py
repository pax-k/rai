"""Property tests for line filters and URL canonicalisation (constitution principle VIII)."""

from urllib.parse import parse_qsl, urlencode

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from rai.steps import LineFilter
from rai.text import canonical_url, line_reject_reason, url_domain

REASONS = {"short", "nonletter", "url", "boilerplate"}

# Romanian-relevant characters: comma-below and cedilla forms, decomposed forms, digits, punctuation.
RO_CHARS = "ăâîșțĂÂÎȘȚşţŞŢabcdefghijklmnoprstuvzABCDEFGHIMNOPRSTUV0123456789.,;:!?-–()/\"'„”%"
DECOMPOSED = ["s\u0326", "t\u0326", "s\u0327", "t\u0327", "a\u0306", "a\u0302", "i\u0302", "S\u0326", "T\u0327"]
ro_piece = st.one_of(st.sampled_from(RO_CHARS), st.sampled_from(DECOMPOSED))
ro_line = st.lists(st.one_of(ro_piece, st.sampled_from([" ", "  ", "\t"])), max_size=60).map("".join)

# Prose words that cannot form a boilerplate phrase or a whole-line label.
WORDS = [
    "școala", "țara", "învățământul", "mâine", "pădurea", "orașul", "râul", "munții", "oamenii", "lucrează",
    "câmpia", "știința", "încă", "până", "ţara", "şcoala", "s\u0326coala", "t\u0327ara", "a\u0306sta", "i\u0302n",
    "frumos", "legea", "anul", "primăria", "județul", "Ștefan", "Țepeș", "ÎNVĂȚĂMÂNT", "Ţepeş", "cartea",
]
prose_line = st.lists(st.sampled_from(WORDS), min_size=4, max_size=12).map(lambda w: " ".join(w) + ".")
whitespace_line = st.text(alphabet=" \t\u00a0\u2003\x0b\x0c", max_size=10)
url_line = st.sampled_from([
    "https://www.exemplu.ro/stiri/2024/articol-lung-despre-școală",
    "www.primaria-iasi.ro/anunturi/123",
    "contact@exemplu.ro",
])
boiler_line = st.sampled_from(["Acasă", "Toate drepturile rezervate © 2024", "Distribuie pe Facebook", "Citește mai mult"])
any_line = st.one_of(prose_line, whitespace_line, url_line, boiler_line, ro_line)


@settings(max_examples=200, deadline=None)
@given(whitespace_line)
def test_blank_lines_never_rejected(line):
    """A blank or whitespace-only line is never rejected."""
    assert line_reject_reason(line) is None


@settings(max_examples=300, deadline=None)
@given(any_line, st.integers(1, 20))
def test_reason_is_known_or_none(line, min_chars):
    """Every line gets either None or one of the four known reasons."""
    assert line_reject_reason(line, min_chars=min_chars) in REASONS | {None}


@settings(max_examples=200, deadline=None)
@given(st.lists(st.sampled_from(RO_CHARS), min_size=1, max_size=7), whitespace_line, whitespace_line)
def test_few_visible_chars_is_short(chars, left, right):
    """A line with fewer than min_chars visible characters is rejected as "short", whatever its padding."""
    assert line_reject_reason(left + "".join(chars) + right, min_chars=8) == "short"


@settings(max_examples=200, deadline=None)
@given(prose_line, whitespace_line)
def test_romanian_prose_is_kept(line, pad):
    """A line of several Romanian words with no URL and no boilerplate phrase is kept."""
    assert line_reject_reason(pad + line + pad) is None


@settings(max_examples=150, deadline=None)
@given(st.lists(any_line, max_size=20))
def test_clean_accounts_for_every_dropped_line(lines):
    """clean drops exactly the rejected lines, counts each once, and its char total is their summed length."""
    _, removed, chars, reasons = LineFilter().clean("\n".join(lines))
    dropped = [ln for ln in lines if line_reject_reason(ln) is not None]
    assert removed == len(dropped) == sum(reasons.values())
    assert chars == sum(len(ln) for ln in dropped)
    assert set(reasons) <= REASONS


@settings(max_examples=150, deadline=None)
@given(st.lists(any_line, max_size=20), st.sampled_from(["\n", "\r\n", "\r"]))
def test_clean_keeps_kept_lines_in_order(lines, sep):
    """The non-blank lines of the output are the kept input lines, in their original order."""
    cleaned, *_ = LineFilter().clean(sep.join(lines))
    kept = [ln.strip() for ln in lines if ln.strip() and line_reject_reason(ln) is None]
    assert [ln.strip() for ln in cleaned.split("\n") if ln.strip()] == kept
    assert "\r" not in cleaned and "\n\n\n" not in cleaned


@settings(max_examples=150, deadline=None)
@given(st.lists(any_line, max_size=20), st.sampled_from(["\n", "\r\n", "\n\n\n"]))
def test_clean_is_idempotent(lines, sep):
    """Cleaning already cleaned text changes nothing and removes no lines."""
    f = LineFilter()
    once, *_ = f.clean(sep.join(lines))
    assert f.clean(once) == (once, 0, 0, {})


# --- URLs ------------------------------------------------------------------
label = st.text(alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-", min_size=1, max_size=8)
host = st.builds(
    lambda labels, tld: ".".join([*labels, tld]),
    st.lists(label, min_size=1, max_size=3).filter(lambda ls: ls[0].lower() != "www"),
    st.sampled_from(["ro", "RO", "com", "eu", "md"]),
)
path_seg = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-_.~ăâîșț", min_size=1, max_size=8)
path = st.lists(path_seg, max_size=4).map(lambda s: "".join("/" + p for p in s)) | st.just("/")
param_key = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=6)
param_val = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789ăîșț -", max_size=6)
params = st.lists(st.tuples(param_key, param_val), max_size=4)
TRACKING_KEYS = ["utm_source", "UTM_Medium", "utm_campaign", "fbclid", "gclid", "yclid", "mc_cid", "ref", "_ga", "igshid"]
tracking = st.lists(st.tuples(st.sampled_from(TRACKING_KEYS), param_val), max_size=3)


def _query(pairs):
    return urlencode(pairs)


@st.composite
def urls(draw):
    """A URL built from parts, returned with the host it should have after canonicalisation."""
    h = draw(host)
    scheme = draw(st.sampled_from(["http://", "https://", "HTTPS://", ""]))
    www = draw(st.sampled_from(["", "www.", "WWW."]))
    port = draw(st.sampled_from(["", ":80", ":443", ":8080", ":3000"]))
    pairs = draw(params) + draw(tracking)
    query = draw(st.permutations(pairs)) if pairs else []
    frag = draw(st.sampled_from(["", "#top", "#secțiunea-2"]))
    q = f"?{_query(query)}" if query else ""
    return f"{scheme}{www}{h}{port}{draw(path)}{q}{frag}", h.lower()


@settings(max_examples=300, deadline=None)
@given(urls())
def test_canonical_url_shape(case):
    """A canonical URL has no fragment, no "www." prefix, a lower-case host and no tracking parameters."""
    u, expected_host = case
    c = canonical_url(u)
    assert c.startswith(expected_host)
    assert "#" not in c and not c.startswith("www.") and not c.endswith("/")
    query = c.split("?", 1)[1] if "?" in c else ""
    assert not {k.lower() for k, _ in parse_qsl(query)} & {k.lower() for k in TRACKING_KEYS}


@settings(max_examples=300, deadline=None)
@given(urls())
def test_canonical_url_is_idempotent(case):
    """Canonicalising a canonical URL again, with a scheme put back, gives the same URL."""
    c = canonical_url(case[0])
    assert c and canonical_url("http://" + c) == c and canonical_url(c) == c


@settings(max_examples=200, deadline=None)
@given(host, path, params, st.randoms(use_true_random=False))
def test_query_order_does_not_matter(h, p, pairs, rnd):
    """Reordering the query parameters leaves the canonical URL unchanged."""
    shuffled = list(pairs)
    rnd.shuffle(shuffled)
    a = canonical_url(f"https://{h}{p}?{_query(pairs)}")
    b = canonical_url(f"https://{h}{p}?{_query(shuffled)}")
    assert a == b


@settings(max_examples=300, deadline=None)
@given(urls())
def test_url_domain_is_bare_host(case):
    """url_domain is the lower-case host with no "www.", port or path, and a prefix of canonical_url."""
    u, expected_host = case
    d = url_domain(u)
    assert d == expected_host
    assert canonical_url(u).startswith(d)


@settings(max_examples=200, deadline=None)
@given(st.one_of(whitespace_line, st.text(alphabet="abcșțăî0123456789-_/?#:", max_size=12), label))
def test_hostless_input_gives_empty(s):
    """Input with no dotted host (blank, a bare word, a path) gives "" from both functions."""
    assert canonical_url(s) == "" and url_domain(s) == ""


@settings(max_examples=50, deadline=None)
@given(st.sampled_from(["www.", "WWW.", "www.www."]), st.sampled_from(["ro", "exemplu.ro"]))
def test_www_host_is_idempotent(www, rest):
    """For a host that begins with "www.", the canonical URL has no "www." prefix and is idempotent."""
    c = canonical_url(f"https://{www}{rest}/a")
    assert not c.startswith("www.") and canonical_url("http://" + c) == c


# --- line_reject_reason: boundaries and the individual rules ---------------
LETTER_PIECES = [*"ăâîșțĂÂÎȘȚşţŞŢabcdefghijklmnoprstuvzABCDEFGHIMNOPRSTUV", *DECOMPOSED]
inner_space = st.sampled_from([" ", "  ", "\t", " \t "])


@st.composite
def spaced_letters(draw):
    """Letters (some decomposed) joined by inner whitespace, with their count of non-space code points."""
    pieces = draw(st.lists(st.sampled_from(LETTER_PIECES), min_size=2, max_size=12))
    seps = draw(st.lists(inner_space, min_size=len(pieces) - 1, max_size=len(pieces) - 1))
    line = pieces[0] + "".join(s + p for s, p in zip(seps, pieces[1:], strict=True))
    return line, sum(len(p) for p in pieces)


@settings(max_examples=200, deadline=None)
@given(spaced_letters(), whitespace_line)
def test_short_boundary_counts_only_visible_chars(case, pad):
    """A line is "short" exactly when its non-whitespace characters number fewer than min_chars; spaces never count."""
    line, n = case
    assert line_reject_reason(pad + line + pad, min_chars=n) != "short"
    assert line_reject_reason(pad + line + pad, min_chars=n + 1) == "short"


# Words with a run of two or more letters, so each counts as a word for the nonletter rule.
LEGAL_WORDS = [w for w in WORDS if "\u0302" not in w] + ["Legea", "nr", "din", "art", "alin", "Monitorul", "Oficial"]
digit_run = st.text(alphabet="0123456789./-:%()", min_size=1, max_size=12)


@settings(max_examples=200, deadline=None)
@given(st.lists(st.sampled_from(LEGAL_WORDS), min_size=3, max_size=5), st.lists(digit_run, min_size=1, max_size=8))
def test_three_words_save_a_digit_heavy_line(words, digits):
    """A line with at least three words of two or more letters is never "nonletter", however many digits it has."""
    line = " ".join(words + digits)
    assert line_reject_reason(line) != "nonletter"
    assert line_reject_reason("Legea nr. 123/2020 din 12.03.2020") is None


SHORT_WORDS = ["nr", "art", "pag", "lei", "RON", "tel", "țară", "școli"]


@st.composite
def digit_heavy_lines(draw):
    """Zero to two short words plus a digit or symbol run longer than all their letters together."""
    words = draw(st.lists(st.sampled_from(SHORT_WORDS), max_size=2))
    letters = sum(len(w) for w in words)
    run = draw(st.text(alphabet="0123456789.,/-:%+=*#", min_size=max(8, letters + 1), max_size=40))
    parts = draw(st.permutations([*words, run]))
    return " ".join(parts)


@settings(max_examples=200, deadline=None)
@given(digit_heavy_lines(), whitespace_line)
def test_digit_runs_with_few_words_are_nonletter(line, pad):
    """A line of at least min_chars characters, mostly digits or symbols and with fewer than three words, is "nonletter"."""
    assert line_reject_reason(pad + line + pad) == "nonletter"


alpha_label = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=2, max_size=10)
alpha_host = st.builds(lambda ls, tld: ".".join([*ls, tld]), st.lists(alpha_label, min_size=1, max_size=2),
                       st.sampled_from(["ro", "com", "eu"]))
alpha_path = st.lists(alpha_label, max_size=3).map(lambda s: "".join("/" + p for p in s))
url_token = st.one_of(
    st.builds(lambda s, h, p: s + h + p, st.sampled_from(["http://", "https://", "HTTPS://", "www.", "https://www."]),
              alpha_host, alpha_path),
    st.builds(lambda user, h: f"{user}@{h}", alpha_label, alpha_host),
)


@settings(max_examples=200, deadline=None)
@given(url_token, st.one_of(st.just(""), st.sampled_from(WORDS)), st.booleans())
def test_mostly_url_line_is_url(url, word, before):
    """A line where a URL or e-mail address makes up more than half the characters is rejected as "url"."""
    line = (f"{word} {url}" if before else f"{url} {word}").strip()
    assume(len(url) * 2 > len(line) and len(line) >= 8)
    assert line_reject_reason(line) == "url"


@settings(max_examples=200, deadline=None)
@given(st.lists(st.sampled_from(WORDS), min_size=8, max_size=14), url_token, st.integers(0, 14))
def test_prose_with_a_short_url_is_kept(words, url, at):
    """Prose in which a URL takes less than half the characters is kept."""
    words = list(words)
    words.insert(min(at, len(words)), url)
    line = " ".join(words) + "."
    assume((len(url) + 1) * 2 < len(line))  # +1: a URL at the end takes the full stop with it
    assert line_reject_reason(line) is None


BOILER_PHRASES = [
    "Toate drepturile rezervate", "Distribuie pe Facebook", "distribuie pe", "Citește mai mult", "Acceptă cookie-urile",
    "Folosim cookie-uri", "Termeni și condiții", "Politica de confidențialitate", "Click aici", "Lasă un comentariu",
    "Adaugă în coș", "Share on Twitter", "All rights reserved", "Apasă aici",
]


@settings(max_examples=300, deadline=None)
@given(st.sampled_from(BOILER_PHRASES), st.lists(st.sampled_from(WORDS), max_size=30),
       st.lists(st.sampled_from(WORDS), max_size=30), st.integers(20, 200))
def test_boilerplate_phrase_depends_on_line_length(phrase, before, after, cap):
    """A line holding an interface phrase is "boilerplate" when it is at most boilerplate_max_chars long, else kept."""
    line = " ".join([*before, phrase, *after])
    why = line_reject_reason(line, boilerplate_max_chars=cap)
    assert why == ("boilerplate" if len(line) <= cap else None)


@settings(max_examples=50, deadline=None)
@given(st.sampled_from(["Newsletter", "Autentificare", "Despre noi", "Înregistrare", "Coșul meu", "Contact"]),
       st.sampled_from(["", " ", "»", "| ", " ›"]))
def test_whole_line_label_is_boilerplate(label_, deco):
    """A navigation label standing alone on its line, with only symbols around it, is "boilerplate"."""
    assume(len(label_) >= 8)
    assert line_reject_reason(deco + label_ + deco) == "boilerplate"


@settings(max_examples=20, deadline=None)
@given(st.sampled_from(["Abonează-te", "Aboneaza-te", "Abonează-te la newsletter", "Aboneaza-te acum"]))
def test_subscribe_button_is_boilerplate(line):
    """A short "Abonează-te" (subscribe) line is "boilerplate", like the other listed interface phrases."""
    assert line_reject_reason(line) == "boilerplate"


@settings(max_examples=20, deadline=None)
@given(st.integers(0, 999), st.sampled_from(["", " | Distribuie", " noi"]))
def test_comment_counter_is_boilerplate(n, rest):
    """A short "Comentarii (N)" counter line is "boilerplate"."""
    assert line_reject_reason(f"Comentarii ({n}){rest}") == "boilerplate"


# --- LineFilter.clean against lines whose fate is known in advance ----------
indent = st.sampled_from(["", " ", "    ", "\t", "\t\t"])
known_line = st.one_of(
    st.tuples(st.builds(lambda i, p: i + p, indent, prose_line), st.just("keep")),
    st.tuples(url_line, st.just("url")),
    st.tuples(boiler_line, st.just("boiler")),
    st.tuples(whitespace_line, st.just("blank")),
)
SENTINEL = "Începutul și sfârșitul textului sunt propoziții întregi."


@settings(max_examples=150, deadline=None)
@given(st.lists(known_line, max_size=20))
def test_clean_on_known_lines(cases):
    """Prose lines are kept verbatim (indentation included) and in order; URL and boilerplate lines are dropped."""
    lines = [SENTINEL, *(ln for ln, _ in cases), SENTINEL]
    cleaned, removed, chars, reasons = LineFilter().clean("\n".join(lines))
    dropped = [ln for ln, kind in cases if kind in ("url", "boiler")]
    assert removed == len(dropped)
    assert chars == sum(len(ln) for ln in dropped)
    assert reasons.get("url", 0) == sum(kind == "url" for _, kind in cases)
    assert reasons.get("boilerplate", 0) + reasons.get("short", 0) == sum(kind == "boiler" for _, kind in cases)
    expected = [SENTINEL, *(ln for ln, kind in cases if kind == "keep"), SENTINEL]
    assert [ln for ln in cleaned.split("\n") if ln.strip()] == expected


# --- canonical_url: ports, blank values, Unicode hosts ----------------------
def _is_tracking(key):
    k = key.lower()
    return k.startswith("utm_") or k in {"fbclid", "gclid", "yclid", "mc_cid", "mc_eid", "ref", "ref_src", "igshid", "_ga"}


@settings(max_examples=200, deadline=None)
@given(host, st.one_of(st.none(), st.sampled_from([80, 443, 8080, 8443, 3000]), st.integers(1, 65535)), path)
def test_default_ports_dropped_others_kept(h, port, p):
    """Ports 80 and 443 are dropped from the canonical URL; any other port stays as host:port, and url_domain has none."""
    u = f"https://{h}" + (f":{port}" if port is not None else "") + p
    netloc = canonical_url(u).split("/", 1)[0]
    assert netloc == (h.lower() if port in (None, 80, 443) else f"{h.lower()}:{port}")
    assert url_domain(u) == h.lower()


@settings(max_examples=200, deadline=None)
@given(host, path, st.lists(st.tuples(param_key, param_val | st.just("")), max_size=5), tracking)
def test_non_tracking_params_all_survive(h, p, pairs, track):
    """Every non-tracking query parameter survives with its value, blank values included; tracking ones never do."""
    c = canonical_url(f"https://{h}{p}?{_query(pairs + track)}")
    query = c.split("?", 1)[1] if "?" in c else ""
    got = parse_qsl(query, keep_blank_values=True)
    assert sorted(got) == sorted((k, v) for k, v in pairs if not _is_tracking(k))


ro_label = st.text(alphabet="abcdefghijklmnoprstuvzăâîșțşţĂÂÎȘȚ", min_size=1, max_size=10)


@settings(max_examples=200, deadline=None)
@given(st.lists(ro_label, min_size=1, max_size=2).filter(lambda ls: not ls[0].isascii()),
       st.sampled_from(["ro", "md"]), path)
def test_unicode_host_is_idna_encoded(labels, tld, p):
    """A host with Romanian diacritics gives an ASCII domain whose non-ASCII labels are xn-- and decode back."""
    h = ".".join([*labels, tld])
    c = canonical_url(f"https://{h}{p}")
    d = url_domain(f"https://{h}{p}")
    assert d.isascii() and c.startswith(d)
    out_labels = d.split(".")
    assert len(out_labels) == len(labels) + 1
    for given_label, out in zip(labels, out_labels, strict=False):
        if given_label.isascii():
            assert out == given_label.lower()
        else:
            assert out.startswith("xn--")
            assert out.encode("ascii").decode("idna") == given_label.lower()


def test_comment_count_in_prose_is_kept():
    """A sentence that mentions "comentarii (N)" is prose, not a comment counter."""
    assert line_reject_reason("Au fost depuse comentarii (3) și amendamente (5) la proiectul de lege.") is None
