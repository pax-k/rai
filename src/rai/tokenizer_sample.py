"""Tokenizer training sample and held-out set (ADR 0002; specs/001-tokenizer-candidates).

- `romanian_reject_reason`: script, language-ID and function-word checks on the Romanian part of the
  sample. It never changes text and never looks at diacritics.
- `build_heldout`: a deterministic held-out set per domain, with licences, attribution and a manifest.
- `HeldoutExcluder`: keeps held-out text out of the sample (word sequences, as in ADR 0001).
- `prepare_parts` / `sample_texts`: filter and exclude once, then draw the mixed sample for each share.
"""

from __future__ import annotations

import datetime as _dt
import gzip
import json
import re
import shutil
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from rai.io import expand
from rai.manifest import file_sha256, git_commit
from rai.steps import stable_fraction
from rai.text import fold_diacritics, mask_cnp, ngram_words, normalize

# --- Reading ----------------------------------------------------------------


@dataclass
class Doc:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)
    source: str = ""  # the file it came from
    extra: dict = field(default_factory=dict)  # url, title when the file has them


EXTRA_FIELDS = ("url", "title")


ROOT = Path(__file__).resolve().parents[2]


def _rel(path: str) -> str:
    """The path relative to the repository root when it is inside it, else absolute; never cwd-dependent."""
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _doc_id(rid, rel: str, i: int) -> str:
    """The record's own ID, or "<path>:<index>" when it has none (0 and False are IDs; None and "" are not)."""
    return f"{rel}:{i}" if rid is None or rid == "" else str(rid)


def expand_each(patterns: list[str]) -> list[str]:
    """Like rai.io.expand, but every pattern must match something (FileNotFoundError names the one that does not)."""
    files: list[str] = []
    for p in patterns:
        try:
            files.extend(expand([p]))
        except FileNotFoundError:
            raise FileNotFoundError(f"no files match {p!r}") from None
    return files


def iter_docs(patterns: list[str], text_key: str = "text") -> Iterator[Doc]:
    """Documents with ID, metadata, source file and url/title from .parquet, .jsonl(.gz) or .txt files.

    Files are read in sorted order. An ID missing from the record becomes "<path>:<index>", the path
    relative to the repository root, so IDs do not depend on the working directory and two files with the
    same name in different directories give different IDs. A .txt file gives one
    document per blank-line block.
    """
    for path in expand(patterns):
        rel = _rel(path)
        if path.endswith(".parquet"):
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(path)
            names = pf.schema_arrow.names
            cols = [c for c in (text_key, "id", "metadata", *EXTRA_FIELDS) if c in names]
            i = 0
            for batch in pf.iter_batches(columns=cols, batch_size=1024):
                for row in batch.to_pylist():
                    if row.get(text_key):
                        yield Doc(_doc_id(row.get("id"), rel, i), row[text_key], row.get("metadata") or {}, rel,
                                  {k: row[k] for k in EXTRA_FIELDS if row.get(k)})
                    i += 1
        elif path.endswith((".jsonl", ".jsonl.gz", ".json.gz")):
            opener = gzip.open if path.endswith(".gz") else open
            with opener(path, "rt", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if line.strip():
                        rec = json.loads(line)
                        if rec.get(text_key):
                            yield Doc(_doc_id(rec.get("id"), rel, i), rec[text_key], rec.get("metadata") or {},
                                      rel, {k: rec[k] for k in EXTRA_FIELDS if rec.get(k)})
        else:
            with open(path, encoding="utf-8") as f:
                for i, block in enumerate(b for b in f.read().split("\n\n") if b.strip()):
                    yield Doc(f"{rel}:{i}", block, {}, rel)


def sibling_manifest(path: str) -> dict | None:
    """The manifest.json next to a data file (fetch_other and the held-out builder write one), if any."""
    p = Path(path).parent / "manifest.json"
    return json.loads(p.read_text()) if p.is_file() else None


# --- Script and language filter (research R2) -------------------------------

# Function words frequent in Romanian and rare in the languages that leak into Romanian web data
# (German, Hungarian) and the Romance and Germanic languages near it. Words are compared with diacritics
# stripped, on both sides, so a diacritic-free Romanian text scores exactly as the same text with
# diacritics (FR-004). That rules out și, să, că and în, whose stripped forms si, sa, ca and in are
# common Italian, Spanish or English words, as well as a, o, de, la, se, nu, mai, al, au, fi, cu, este.
RO_FILTER_WORDS = frozenset(
    ["din", "pe", "care", "pentru", "sunt", "fost", "sau", "lui", "ale", "unei", "unui", "acest", "aceasta", "dupa", "intre", "intr", "iar", "prin"]
)


def _strip_marks(word: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))


def non_latin_share(text: str) -> float:
    """Share of letters that are not Latin script (Cyrillic, Greek, CJK ...); 0.0 when there are none.

    Fullwidth and other compatibility Latin letters count as Latin.
    """
    letters = latin = 0
    for ch in text:
        if ch.isalpha():
            letters += 1
            latin += "LATIN" in unicodedata.name(ch, "") or ch in "ªº"
    return (letters - latin) / letters if letters else 0.0


def stop_word_share(text: str) -> tuple[float, int]:
    """Share of words in RO_FILTER_WORDS (compared without diacritics), and the number of words."""
    words = ngram_words(text)
    if not words:
        return 0.0, 0
    return sum(_strip_marks(w) in RO_FILTER_WORDS for w in words) / len(words), len(words)


@dataclass(frozen=True)
class FilterSettings:
    max_non_latin: float = 0.05
    min_lid_score: float = 0.80
    min_stop_share: float = 0.01
    min_words_for_stop: int = 20


REASONS = ("non_latin", "lid", "stop_words")


def romanian_reject_reason(text: str, metadata: dict | None = None, s: FilterSettings = FilterSettings()) -> str | None:
    """Why a document of the Romanian part is not Romanian enough for the sample, or None to keep it.

    Reasons: "non_latin" (letters in another script above `max_non_latin`, 5% by default), "lid"
    (datatrove language metadata present and not Romanian, or its score below `min_lid_score`),
    "stop_words" (documents of at least `min_words_for_stop` words whose share of Romanian function
    words is below `min_stop_share`). Diacritics play no part, and the text is not changed.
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


def _matches_where(doc: Doc, where: dict | None, exclude: dict | None) -> bool:
    """`where` / `exclude` map a metadata key to a value or list of values."""

    def hit(cond: dict) -> bool:
        for k, v in cond.items():
            vals = v if isinstance(v, list) else [v]
            if doc.metadata.get(k) in vals:
                return True
        return False

    if where and not all(doc.metadata.get(k) in (v if isinstance(v, list) else [v]) for k, v in where.items()):
        return False
    return not (exclude and hit(exclude))


def _field(doc: Doc, key: str):
    """A metadata value, or the record's url/title (Doc.extra) when metadata has no such key."""
    return doc.metadata[key] if key in doc.metadata else doc.extra.get(key)


def compile_match(cond: dict | None, what: str = "match") -> dict[str, re.Pattern]:
    """{field: compiled regex} from a `match` / `exclude_match` config; HeldoutError if it is not one."""
    if not cond:
        return {}
    if not isinstance(cond, dict):
        raise HeldoutError(f"{what} must map a field to a regular expression, not {cond!r}")
    out = {}
    for k, v in cond.items():
        if not isinstance(v, str):
            raise HeldoutError(f"{what}.{k} must be a regular expression string, not {v!r}")
        try:
            out[k] = re.compile(v)
        except re.error as e:
            raise HeldoutError(f"{what}.{k} is not a valid regular expression: {e}") from None
    return out


def _matches_regex(doc: Doc, match: dict[str, re.Pattern], exclude_match: dict[str, re.Pattern]) -> bool:
    """`match`: every field must be present and match; `exclude_match`: any present field that matches drops it.

    Patterns use re.search, so they match anywhere in the value unless anchored with ^ or $. A field is
    looked up in the metadata first, then in the record's url and title. A missing field never matches.
    """

    def hit(k: str, pat: re.Pattern) -> bool:
        v = _field(doc, k)
        return v is not None and pat.search(str(v)) is not None

    if not all(hit(k, p) for k, p in match.items()):
        return False
    return not any(hit(k, p) for k, p in exclude_match.items())


def select_heldout(docs: Iterable[Doc], domain: str, fraction: float, max_chars: int,
                   where: dict | None = None, exclude: dict | None = None,
                   match: dict | None = None, exclude_match: dict | None = None) -> tuple[list[Doc], int]:
    """Held-out documents for one domain, independent of file order, and the number of CNPs masked.

    Every document passing `where`/`exclude` (metadata values) and `match`/`exclude_match` (regular
    expressions, see _matches_regex) with stable_fraction(domain:id) < fraction is a candidate;
    candidates are taken in order of that hash until max_chars is reached (a soft limit: the
    last document is taken whole, so a domain can exceed it by one document). Texts are normalised, then CNP-masked.
    """
    inc, exc = compile_match(match, "match"), compile_match(exclude_match, "exclude_match")
    cands = []
    for d in docs:
        if not _matches_where(d, where, exclude) or not _matches_regex(d, inc, exc):
            continue
        key = stable_fraction(f"{domain}:{d.id}")
        if key < fraction:
            cands.append((key, d))
    cands.sort(key=lambda kd: (kd[0], kd[1].id))
    out, used, masked = [], 0, 0
    for _, d in cands:
        if used >= max_chars:
            break
        text, n = mask_cnp(normalize(d.text))
        masked += n
        out.append(Doc(d.id, text, {}, d.source, d.extra))
        used += len(text)
    return out, masked


def build_heldout(cfg: dict, out_public: Path, out_private: Path, created: str | None = None,
                  run: dict | None = None) -> dict[str, dict]:
    """Write <domain>.jsonl to out_public (domains with commit: true) or out_private, and manifest.json.

    All domains are selected and checked first; nothing is written if any fails (no licence, a duplicate
    ID, fewer than min_chars characters). Each directory is written to a temporary directory and moved
    into place. The manifest describes every domain, public and private, and is written to both
    directories. Domains with `enabled: false` are skipped and listed as such. A domain selects documents
    with `where`/`exclude` (metadata values) and `match`/`exclude_match` ({field: regex}, re.search on a
    metadata value or the record's url/title; an invalid regex is an error before any file is read).
    """
    fraction = float(cfg.get("fraction", 0.02))
    min_chars, max_chars = int(float(cfg.get("min_chars", 1e6))), int(float(cfg.get("max_chars", 5e6)))
    if Path(out_public).resolve() == Path(out_private).resolve():
        raise HeldoutError("the public and private held-out directories must differ")
    if not isinstance(cfg, dict) or not isinstance(cfg.get("domains"), dict) or not cfg["domains"]:
        raise HeldoutError("the config has no domains")
    enabled = {k: d for k, d in cfg["domains"].items() if d.get("enabled", True)}
    for domain, d in enabled.items():  # check every domain before reading any file
        for key in ("source", "licence", "files"):
            if not d.get(key):
                raise HeldoutError(f"held-out domain {domain!r} has no {key}")
        for key in ("match", "exclude_match"):
            try:
                compile_match(d.get(key), key)
            except HeldoutError as e:
                raise HeldoutError(f"held-out domain {domain!r}: {e}") from None
    selected: dict[str, tuple[dict, list[Doc], dict]] = {}
    skipped = {k: d.get("reason", "disabled in config") for k, d in cfg["domains"].items() if k not in enabled}
    for domain, d in enabled.items():
        try:
            files = expand_each(list(d["files"]))
        except FileNotFoundError as e:
            raise HeldoutError(f"held-out domain {domain!r}: {e}") from e
        frac = float(d.get("fraction", fraction))
        dmin = int(float(d.get("min_chars", min_chars)))
        dmax = int(float(d.get("max_chars", max_chars)))
        docs, masked = select_heldout(iter_docs(files, d.get("text_key", "text")), domain, frac, dmax,
                                      d.get("where"), d.get("exclude"), d.get("match"), d.get("exclude_match"))
        ids = Counter(x.id for x in docs)
        if dup := [i for i, c in ids.items() if c > 1]:
            raise HeldoutError(f"held-out domain {domain!r} has duplicate document IDs, e.g. {dup[:3]}")
        chars = sum(len(x.text) for x in docs)
        if chars < dmin:
            raise HeldoutError(f"held-out domain {domain!r} has {chars:,} characters, below min_chars {dmin:,}")
        entry = {
            "source": d["source"], "licence": d["licence"], "verified": bool(d.get("verified", False)),
            "committed": bool(d.get("commit")), "fraction": frac, "where": d.get("where"),
            "exclude": d.get("exclude"), "match": d.get("match"), "exclude_match": d.get("exclude_match"),
            "files": {_rel(p): file_sha256(p) for p in files},
            "docs": len(docs), "chars": chars, "cnp_masked": masked,
            "path": str((out_public if d.get("commit") else out_private) / f"{domain}.jsonl"),
        }
        selected[domain] = (d, docs, entry)

    manifest = {
        "created": created or _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "commit": git_commit(), "fraction": fraction, "min_chars": min_chars, "max_chars": max_chars,
        "domains": {k: v[2] for k, v in selected.items()}, "skipped": skipped,
    }
    if run is not None:
        manifest["run"] = run  # spec 002
    # Write both directories to temporary ones first, then swap them in; on any failure the previous
    # held-out set is restored, so the two directories never hold manifests from different builds.
    staged: list[tuple[Path, Path]] = []
    swapped: list[tuple[Path, Path | None]] = []
    try:
        for out, public in ((Path(out_public), True), (Path(out_private), False)):
            mine = {k: v for k, v in selected.items() if bool(v[0].get("commit")) == public}
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}-new-", dir=out.parent))
            staged.append((out, tmp))
            for domain, (d, docs, _) in mine.items():
                with open(tmp / f"{domain}.jsonl", "w", encoding="utf-8") as f:
                    for x in docs:
                        rec = {"id": x.id, "domain": domain, "source": d["source"], "licence": d["licence"],
                               **x.extra, "text": x.text}
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
            tmp.chmod(0o755 if public else 0o700)  # mkdtemp makes 0o700; the committed set is readable
        for out, tmp in staged:
            backup = None
            if out.exists():
                backup = Path(tempfile.mkdtemp(prefix=f".{out.name}-old-", dir=out.parent))
                backup.rmdir()
                out.rename(backup)
            swapped.append((out, backup))
            tmp.rename(out)
    except BaseException:
        for out, backup in reversed(swapped):
            if backup is not None:
                if out.exists():
                    shutil.rmtree(out, ignore_errors=True)
                backup.rename(out)
        for _, tmp in staged:
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    for _, backup in swapped:
        if backup is not None:
            shutil.rmtree(backup, ignore_errors=True)
    return manifest["domains"]


# --- Excluding held-out text from the sample (research R4) -------------------


class HeldoutExcluder:
    """True for a document that contains a held-out text (ADR 0001's matching, research R4).

    A held-out text of `n` (13) words or more matches on any shared `n`-word sequence; one of `min_words`
    (6) to `n` words matches as a whole word sequence anywhere in the document; a shorter one only when
    the document's words equal it, so a two-word held-out snippet does not remove every document that
    uses those words. Words are compared after normalisation and case folding.
    """

    def __init__(
        self,
        heldout_texts: Iterable[str],
        n: int = 13,
        min_words: int = 6,
        *,
        diacritic_folded: bool = True,
    ):
        self._n = n
        self._min_words = min_words
        self._diacritic_folded = diacritic_folded
        self._n_grams: set[tuple[str, ...]] = set()
        # Exact necessary-condition prefilter for length-n matching (pigeonhole principle): any length-n
        # window [i, i+n) contains a length-4 sub-window starting at some multiple of stride = n - 3.
        # Storing 64-bit hashes of held-out 4-grams keeps RAM small while exact tuple lookup in
        # self._n_grams verifies every candidate.
        self._sub_m = 4 if n >= 4 else 0
        self._sub_stride = n - self._sub_m + 1 if self._sub_m else 1
        self._sub_hashes: set[int] = set()
        # Anchor-word prefilter for short held-out texts (min_words <= len < n): each short gram is
        # indexed by its longest word so docs disjoint from the anchor set skip all short-length scans.
        self._short_by_anchor: dict[str, list[tuple[int, int, tuple[str, ...]]]] = {}
        self._short_exact: set[tuple[str, ...]] = set()
        seen_short: set[tuple[str, ...]] = set()

        for t in heldout_texts:
            words = self._extract_words(t)
            nw = len(words)
            if not nw:
                continue
            if nw >= n:
                self._n_grams.update(tuple(words[i : i + n]) for i in range(nw - n + 1))
                if self._sub_m:
                    self._sub_hashes.update(
                        hash((words[i], words[i + 1], words[i + 2], words[i + 3]))
                        for i in range(nw - 3)
                    )
            elif nw >= min_words:
                g = tuple(words)
                if g not in seen_short:
                    seen_short.add(g)
                    off = max(range(nw), key=lambda idx: len(g[idx]))
                    self._short_by_anchor.setdefault(g[off], []).append((off, nw, g))
            else:
                self._short_exact.add(tuple(words))
        self._short_anchors = frozenset(self._short_by_anchor)

    def _extract_words(self, text: str) -> list[str]:
        return ngram_words(fold_diacritics(text)) if self._diacritic_folded else ngram_words(text)

    def __call__(self, text: str) -> bool:
        words = self._extract_words(text)
        nw = len(words)
        if not nw:
            return False
        n = self._n
        if self._n_grams and nw >= n:
            grams = self._n_grams
            if self._sub_m:
                sub_hashes = self._sub_hashes
                stride = self._sub_stride
                back = stride - 1
                max_start = nw - n
                for j in range(0, nw - 3, stride):
                    if hash((words[j], words[j + 1], words[j + 2], words[j + 3])) in sub_hashes:
                        lo = max(0, j - back)
                        hi = min(j, max_start)
                        for i in range(lo, hi + 1):
                            if tuple(words[i : i + n]) in grams:
                                return True
            else:
                for i in range(nw - n + 1):
                    if tuple(words[i : i + n]) in grams:
                        return True
        if self._short_anchors and not self._short_anchors.isdisjoint(words):
            by_anchor = self._short_by_anchor
            for idx, w in enumerate(words):
                entries = by_anchor.get(w)
                if entries is not None:
                    for off, k, g in entries:
                        start = idx - off
                        if start >= 0 and start + k <= nw and tuple(words[start : start + k]) == g:
                            return True
        return bool(self._short_exact and nw < self._min_words and tuple(words) in self._short_exact)


def heldout_texts(dirs: list[str | Path]) -> tuple[list[str], dict]:
    """Texts of every <domain>.jsonl in the held-out dirs, and {dir: {manifest, files}} for the manifest.

    Errors (HeldoutError): a directory without the manifest.json tokenizer/heldout.py writes; directories
    whose manifests differ (from different builds); a domain the manifest lists that none of the
    directories holds, so passing only the public directory cannot leave web text in the sample.
    """
    texts, record, manifests, present = [], {}, {}, set()
    for d in map(Path, dirs):
        m = d / "manifest.json"
        if not m.is_file():
            raise HeldoutError(f"{d} has no manifest.json; build it with tokenizer/heldout.py")
        manifests[str(d)] = json.loads(m.read_text())
        present |= {p.stem for p in d.glob("*.jsonl")}
    if len({json.dumps(v, sort_keys=True) for v in manifests.values()}) > 1:
        raise HeldoutError(f"the held-out directories {list(manifests)} come from different builds (manifests differ)")
    wanted = set(next(iter(manifests.values()), {}).get("domains", {})) if manifests else set()
    if missing := sorted(wanted - present):
        raise HeldoutError(f"held-out domains {missing} are in the manifest but not in {list(manifests)}; "
                           "give every directory tokenizer/heldout.py wrote")
    for d in map(Path, dirs):
        m = d / "manifest.json"
        files = sorted(d.glob("*.jsonl"))
        for p in files:
            texts.extend(doc.text for doc in iter_docs([str(p)]))
        record[str(d)] = {"manifest": str(m), "manifest_sha256": file_sha256(m),
                          "files": {_rel(str(p)): file_sha256(p) for p in files}}
    return texts, record


# --- The training sample ------------------------------------------------------


class SampleError(ValueError):
    pass


@dataclass
class PartStats:
    docs: int = 0
    chars: int = 0
    by_source: Counter = field(default_factory=Counter)  # chars kept per source file
    dropped_docs: Counter = field(default_factory=Counter)  # reason -> documents
    dropped_chars: Counter = field(default_factory=Counter)  # reason -> characters

    def as_dict(self) -> dict:
        return {"docs": self.docs, "chars": self.chars, "by_source": dict(self.by_source),
                "dropped_docs": dict(self.dropped_docs), "dropped_chars": dict(self.dropped_chars)}


@dataclass
class Parts:
    """The filtered, held-out-free Romanian and other texts, cached once and reused for every candidate."""

    dir: Path
    ro: PartStats
    other: PartStats | None

    def path(self, part: str) -> Path:
        return self.dir / f"{part}.jsonl"


def prepare_parts(ro: list[str], other: list[str] | None, settings: FilterSettings = FilterSettings(),
                  excluder: HeldoutExcluder | None = None, workdir: Path | None = None) -> Parts:
    """Read every file once: drop held-out text from both parts and filter the Romanian part.

    Kept texts are written unchanged, in input order, to <workdir>/ro.jsonl and other.jsonl.
    """
    d = Path(workdir or tempfile.mkdtemp(prefix="rai-sample-"))
    d.mkdir(parents=True, exist_ok=True)

    def run(patterns: list[str], part: str, filt: bool) -> PartStats:
        st = PartStats()
        with open(d / f"{part}.jsonl", "w", encoding="utf-8") as f:
            for doc in iter_docs(patterns):
                reason = "heldout" if excluder is not None and excluder(doc.text) else None
                if reason is None and filt:
                    reason = romanian_reject_reason(doc.text, doc.metadata, settings)
                if reason:
                    st.dropped_docs[reason] += 1
                    st.dropped_chars[reason] += len(doc.text)
                    continue
                st.docs += 1
                st.chars += len(doc.text)
                st.by_source[doc.source] += len(doc.text)
                f.write(json.dumps({"s": doc.source, "t": doc.text}, ensure_ascii=False) + "\n")
        return st

    ro_stats = run(ro, "ro", True)
    other_stats = run(other, "other", False) if other else None
    return Parts(d, ro_stats, other_stats)


def common_budget(parts: Parts, shares: list[float], max_chars: int) -> int:
    """The largest character budget, at most max_chars, that every share can fill from the cached parts.

    The same budget is used for every share so that the arms differ only in their Romanian share.
    """
    budget = max_chars
    for s in shares:
        if parts.other is None:
            budget = min(budget, parts.ro.chars)
            continue
        if s > 0:
            budget = min(budget, int(parts.ro.chars / s))
        if s < 1:
            budget = min(budget, int(parts.other.chars / (1 - s)))
    return budget


@dataclass
class SampleStats:
    chars: Counter = field(default_factory=Counter)  # part -> characters used
    by_source: Counter = field(default_factory=Counter)  # source file -> characters used
    skipped_overshoot: int = 0


def _take(path: Path, budget: int, part: str, stats: SampleStats) -> Iterator[str]:
    """Texts from a cached part up to `budget` characters. A text that would overshoot is skipped, so a
    part never exceeds its budget; scanning stops once less than 0.1% of the budget is left."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            left = budget - stats.chars[part]
            if left <= budget * 0.001:
                return
            rec = json.loads(line)
            t = rec["t"]
            if len(t) > left:
                stats.skipped_overshoot += 1
                continue
            stats.chars[part] += len(t)
            stats.by_source[rec["s"]] += len(t)
            yield t


def sample_texts(parts: Parts, ro_share: float, max_chars: int, stats: SampleStats | None = None,
                 tolerance: float = 0.01) -> Iterator[str]:
    """Texts for tokenizer training: `ro_share` of `max_chars` from the Romanian part, the rest from other.

    The two parts are interleaved so a truncated run still sees both. After the iterator is exhausted,
    `stats` holds the counts; SampleError if the Romanian share by characters is more than `tolerance`
    off `ro_share` (a part ran out: lower max_chars, see common_budget, or add files).
    """
    stats = stats if stats is not None else SampleStats()
    if max_chars <= 0:
        raise SampleError(f"the character budget is {max_chars:,}: a part has no text after filtering "
                          f"({parts.ro.chars:,} Romanian, {parts.other.chars if parts.other else 0:,} other characters)")
    if parts.other is None:
        yield from _take(parts.path("ro"), max_chars, "ro", stats)
        if stats.chars["ro"] == 0:
            raise SampleError("the sample is empty: no Romanian text is left after filtering")
        return
    ro_budget = int(max_chars * ro_share)
    ro_iter = _take(parts.path("ro"), ro_budget, "ro", stats)
    other_iter = _take(parts.path("other"), max_chars - ro_budget, "other", stats)
    for a, b in _zip_longest(ro_iter, other_iter):
        if a is not None:
            yield a
        if b is not None:
            yield b
    total = stats.chars["ro"] + stats.chars["other"]
    actual = stats.chars["ro"] / total if total else 0.0
    if abs(actual - ro_share) > tolerance:
        raise SampleError(
            f"the sample is {actual:.1%} Romanian by characters, not {ro_share:.1%}: "
            f"{stats.chars['ro']:,} Romanian and {stats.chars['other']:,} other characters for a budget of "
            f"{max_chars:,} (available after filtering: {parts.ro.chars:,} Romanian, "
            f"{parts.other.chars:,} other); lower --max-chars or add files"
        )


def _zip_longest(a: Iterator[str], b: Iterator[str]) -> Iterator[tuple[str | None, str | None]]:
    import itertools

    return itertools.zip_longest(a, b)


@dataclass
class QuotaSourceSpec:
    name: str
    patterns: list[str]
    quota: float
    filter_romanian: bool = False


@dataclass
class QuotaParts:
    dir: Path
    specs: list[QuotaSourceSpec]
    stats: dict[str, PartStats]

    def path(self, name: str) -> Path:
        return self.dir / f"{name}.jsonl"


def prepare_quota_parts(
    specs: list[QuotaSourceSpec],
    settings: FilterSettings = FilterSettings(),
    excluder: HeldoutExcluder | None = None,
    workdir: Path | None = None,
) -> QuotaParts:
    """Cache each named source separately so explicit per-source quotas prevent sequential starvation (T3)."""
    if not specs:
        raise SampleError("quota specs must be non-empty")
    total_q = sum(s.quota for s in specs)
    if any(s.quota <= 0 for s in specs) or abs(total_q - 1.0) > 1e-4:
        raise SampleError(f"source quotas must be > 0 and sum to 1.0, got {total_q:.4f}")
    if len({s.name for s in specs}) != len(specs):
        raise SampleError("duplicate source names in quota specs")

    d = Path(workdir or tempfile.mkdtemp(prefix="rai-quota-sample-"))
    d.mkdir(parents=True, exist_ok=True)
    all_stats: dict[str, PartStats] = {}
    for spec in specs:
        st = PartStats()
        with open(d / f"{spec.name}.jsonl", "w", encoding="utf-8") as f:
            for doc in iter_docs(spec.patterns):
                reason = "heldout" if excluder is not None and excluder(doc.text) else None
                if reason is None and spec.filter_romanian:
                    reason = romanian_reject_reason(doc.text, doc.metadata, settings)
                if reason:
                    st.dropped_docs[reason] += 1
                    st.dropped_chars[reason] += len(doc.text)
                    continue
                st.docs += 1
                st.chars += len(doc.text)
                st.by_source[doc.source] += len(doc.text)
                f.write(json.dumps({"s": doc.source, "t": doc.text}, ensure_ascii=False) + "\n")
        all_stats[spec.name] = st
    return QuotaParts(d, specs, all_stats)


def quota_common_budget(parts: QuotaParts, max_chars: int) -> int:
    """Largest character budget <= max_chars that every configured source can satisfy at its quota."""
    budget = max_chars
    for spec in parts.specs:
        avail = parts.stats[spec.name].chars
        budget = min(budget, int(avail / spec.quota))
    return budget


def sample_texts_quota(
    parts: QuotaParts,
    max_chars: int,
    stats: SampleStats | None = None,
    tolerance: float = 0.02,
) -> Iterator[str]:
    """Interleave texts across named sources with strict per-source character quotas (roadmap T3)."""
    stats = stats if stats is not None else SampleStats()
    if max_chars <= 0:
        raise SampleError(f"character budget is {max_chars:,}; at least one quota source is empty after filtering")

    iters = {
        spec.name: _take(parts.path(spec.name), int(max_chars * spec.quota), spec.name, stats)
        for spec in parts.specs
    }
    active = list(iters.keys())
    while active:
        next_active: list[str] = []
        for name in active:
            txt = next(iters[name], None)
            if txt is not None:
                yield txt
                next_active.append(name)
        active = next_active

    total = sum(stats.chars[s.name] for s in parts.specs)
    if total == 0:
        raise SampleError("quota sample produced 0 characters")
    for spec in parts.specs:
        actual = stats.chars[spec.name] / total
        if abs(actual - spec.quota) > tolerance:
            raise SampleError(
                f"source {spec.name!r} realised {actual:.1%} of chars, target {spec.quota:.1%} "
                f"(tolerance {tolerance:.1%}); lower --max-chars or add data"
            )
