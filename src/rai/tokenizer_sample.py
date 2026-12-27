"""Tokenizer training sample and held-out set (ADR 0002; specs/001-tokenizer-candidates).

- `romanian_reject_reason`: script, language-ID and stop-word checks on the Romanian part of the sample.
  It never changes text and never looks at diacritics.
- `build_heldout`: a deterministic held-out set per domain, with licences and a manifest.
- `HeldoutExcluder`: keeps held-out text out of the sample (13-word n-grams, as in ADR 0001).
- `build_sample`: the mixed training sample, with counts for the candidate's manifest.
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import subprocess
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from rai.io import expand
from rai.steps import Decontaminator, stable_fraction
from rai.text import ngram_words, normalize

# --- Reading ----------------------------------------------------------------


@dataclass
class Doc:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


def iter_docs(patterns: list[str], text_key: str = "text") -> Iterator[Doc]:
    """Documents with their ID and metadata from .parquet, .jsonl(.gz) or .txt files, in sorted file order.

    An ID missing from the record becomes "<file name>:<index>". A .txt file gives one document per
    blank-line block.
    """
    for path in expand(patterns):
        name = Path(path).name
        if path.endswith(".parquet"):
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(path)
            cols = [c for c in (text_key, "id", "metadata") if c in pf.schema_arrow.names]
            i = 0
            for batch in pf.iter_batches(columns=cols, batch_size=1024):
                for row in batch.to_pylist():
                    if row.get(text_key):
                        yield Doc(str(row.get("id") or f"{name}:{i}"), row[text_key], row.get("metadata") or {})
                    i += 1
        elif path.endswith((".jsonl", ".jsonl.gz", ".json.gz")):
            opener = gzip.open if path.endswith(".gz") else open
            with opener(path, "rt", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if line.strip():
                        rec = json.loads(line)
                        if rec.get(text_key):
                            yield Doc(str(rec.get("id") or f"{name}:{i}"), rec[text_key], rec.get("metadata") or {})
        else:
            with open(path, encoding="utf-8") as f:
                for i, block in enumerate(b for b in f.read().split("\n\n") if b.strip()):
                    yield Doc(f"{name}:{i}", block)


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    """HEAD, with "-dirty" when the working tree has changes; "unknown" outside git."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
        return head + ("-dirty" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# --- Script and language filter (research R2) -------------------------------

# Function words frequent in Romanian and rare elsewhere; "a", "o", "de", "la" are left out because
# Hungarian, Italian, Spanish and French use them too. Diacritic-free spellings are included, so
# diacritic-free Romanian is kept.
RO_FILTER_WORDS = frozenset(
    ["și", "si", "să", "sa", "că", "ca", "în", "in", "din", "cu", "pe", "care", "pentru", "mai", "este", "sunt", "nu", "se", "fost", "sau", "lui", "ale", "al", "unei", "unui", "acest", "această", "aceasta", "prin", "după", "dupa", "între", "intre", "într", "intr", "fi", "au", "iar"]
)


def non_latin_share(text: str) -> float:
    """Share of letters that are not Latin script (Cyrillic, Greek, CJK ...); 0.0 when there are none."""
    letters = latin = 0
    for ch in text:
        if ch.isalpha():
            letters += 1
            latin += unicodedata.name(ch, "").startswith("LATIN")
    return (letters - latin) / letters if letters else 0.0


def stop_word_share(text: str) -> tuple[float, int]:
    """Share of words in RO_FILTER_WORDS, and the number of words."""
    words = ngram_words(text)
    if not words:
        return 0.0, 0
    return sum(w in RO_FILTER_WORDS for w in words) / len(words), len(words)


@dataclass(frozen=True)
class FilterSettings:
    max_non_latin: float = 0.05
    min_lid_score: float = 0.80
    min_stop_share: float = 0.08
    min_words_for_stop: int = 20


def romanian_reject_reason(text: str, metadata: dict | None = None, s: FilterSettings = FilterSettings()) -> str | None:
    """Why a document of the Romanian part is not Romanian enough for the sample, or None to keep it.

    Reasons: "non_latin" (letters in another script above `max_non_latin`), "lid" (datatrove language
    metadata present and not Romanian, or its score below `min_lid_score`), "stop_words" (documents of
    at least `min_words_for_stop` words whose share of Romanian function words is below
    `min_stop_share`). Diacritics play no part, and the text is not changed.
    """
    if non_latin_share(text) > s.max_non_latin:
        return "non_latin"
    meta = metadata or {}
    lang, score = meta.get("language"), meta.get("language_score")
    if lang is not None and str(lang).split("_")[0] not in ("ro", "ron"):
        return "lid"
    if score is not None and float(score) < s.min_lid_score:
        return "lid"
    share, n = stop_word_share(text)
    if n >= s.min_words_for_stop and share < s.min_stop_share:
        return "stop_words"
    return None


# --- Held-out set (research R3) ----------------------------------------------


class HeldoutError(ValueError):
    pass


def select_heldout(docs: Iterable[Doc], domain: str, fraction: float, max_chars: int) -> list[Doc]:
    """Documents with stable_fraction(domain:id) < fraction, in input order, up to max_chars; normalised."""
    out, used = [], 0
    for d in docs:
        if used >= max_chars:
            break
        if stable_fraction(f"{domain}:{d.id}") < fraction:
            text = normalize(d.text)
            out.append(Doc(d.id, text))
            used += len(text)
    return out


def build_heldout(cfg: dict, out_public: Path, out_private: Path) -> dict[str, dict]:
    """Write <domain>.jsonl and manifest.json to out_public (domains with commit: true) or out_private.

    Raises HeldoutError for a domain without a licence or below min_chars.
    """
    fraction = float(cfg.get("fraction", 0.02))
    min_chars, max_chars = int(float(cfg.get("min_chars", 1e6))), int(float(cfg.get("max_chars", 5e6)))
    manifests: dict[Path, dict] = {}
    summary: dict[str, dict] = {}
    for domain, d in cfg["domains"].items():
        if not d.get("licence"):
            raise HeldoutError(f"held-out domain {domain!r} has no licence")
        files = expand(d["files"])
        docs = select_heldout(iter_docs(files, d.get("text_key", "text")), domain, fraction, max_chars)
        chars = sum(len(x.text) for x in docs)
        if chars < min_chars:
            raise HeldoutError(f"held-out domain {domain!r} has {chars:,} characters, below min_chars {min_chars:,}")
        out = out_public if d.get("commit") else out_private
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{domain}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for x in docs:
                rec = {"id": x.id, "domain": domain, "source": d["source"], "licence": d["licence"], "text": x.text}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        entry = {
            "source": d["source"], "licence": d["licence"], "committed": bool(d.get("commit")),
            "files": {p: file_sha256(p) for p in files}, "docs": len(docs), "chars": chars, "path": str(path),
        }
        summary[domain] = entry
        manifests.setdefault(out, {})[domain] = entry
    for out, domains in manifests.items():
        (out / "manifest.json").write_text(json.dumps({
            "commit": git_commit(), "fraction": fraction, "min_chars": min_chars, "max_chars": max_chars,
            "domains": domains,
        }, indent=2, ensure_ascii=False) + "\n")
    return summary


# --- Excluding held-out text from the sample (research R4) -------------------


class HeldoutExcluder:
    """True for a document that contains a held-out text (ADR 0001's matching, research R4).

    A held-out text of `n` (13) words or more matches on any shared `n`-word sequence; one of `min_words`
    (6) to `n` words matches as a whole word sequence anywhere in the document; a shorter one only when
    the document's words equal it, so a two-word held-out snippet does not remove every document that
    uses those words.
    """

    def __init__(self, heldout_texts: Iterable[str], n: int = 13, min_words: int = 6):
        texts = list(heldout_texts)
        self._decon = Decontaminator(texts, n=n, min_words=min_words)
        self._short = {" ".join(w) for t in texts if 0 < len(w := ngram_words(t)) < min_words}

    def __call__(self, text: str) -> bool:
        if self._decon.ngrams and self._decon.contaminated(text):
            return True
        return bool(self._short) and " ".join(ngram_words(text)) in self._short


def heldout_texts(dirs: list[str | Path]) -> list[str]:
    texts = []
    for d in dirs:
        for p in sorted(Path(d).glob("*.jsonl")):
            texts.extend(doc.text for doc in iter_docs([str(p)]))
    return texts


# --- The training sample ------------------------------------------------------


class SampleError(ValueError):
    pass


@dataclass
class SampleStats:
    chars: Counter = field(default_factory=Counter)  # "ro", "other"
    filter: Counter = field(default_factory=Counter)  # "kept", "non_latin", "lid", "stop_words"
    heldout_dropped: int = 0


def _take(docs: Iterator[Doc], budget: int, part: str, stats: SampleStats, keep) -> Iterator[str]:
    for d in docs:
        if stats.chars[part] >= budget:
            return
        if not keep(d):
            continue
        stats.chars[part] += len(d.text)
        yield d.text


def build_sample(
    ro: list[str], other: list[str] | None, ro_share: float, max_chars: int,
    settings: FilterSettings = FilterSettings(), excluder: HeldoutExcluder | None = None,
    stats: SampleStats | None = None,
) -> Iterator[str]:
    """Texts for tokenizer training: `ro_share` of `max_chars` from filtered Romanian, the rest from `other`.

    The two parts are interleaved so a truncated run still sees both. Held-out text is dropped from both
    parts. After the iterator is exhausted, `stats` holds the counts; SampleError if the Romanian share
    by characters is more than one point off `ro_share` (a part ran out).
    """
    stats = stats if stats is not None else SampleStats()
    ro_budget = int(max_chars * (ro_share if other else 1.0))

    def not_heldout(d: Doc) -> bool:
        if excluder is not None and excluder(d.text):
            stats.heldout_dropped += 1
            return False
        return True

    def keep_ro(d: Doc) -> bool:
        if not not_heldout(d):
            return False
        reason = romanian_reject_reason(d.text, d.metadata, settings)
        stats.filter[reason or "kept"] += 1
        return reason is None

    ro_iter = _take(iter_docs(ro), ro_budget, "ro", stats, keep_ro)
    if not other:
        yield from ro_iter
        return
    other_budget = max_chars - ro_budget
    other_iter = _take(iter_docs(other), other_budget, "other", stats, not_heldout)
    for a, b in itertools.zip_longest(ro_iter, other_iter):
        if a is not None:
            yield a
        if b is not None:
            yield b
    total = stats.chars["ro"] + stats.chars["other"]
    actual = stats.chars["ro"] / total if total else 0.0
    if abs(actual - ro_share) > 0.01:
        raise SampleError(
            f"the sample is {actual:.1%} Romanian by characters, not {ro_share:.1%}: "
            f"{stats.chars['ro']:,} Romanian and {stats.chars['other']:,} other characters for "
            f"--max-chars {max_chars:,}; lower --max-chars or add files"
        )
