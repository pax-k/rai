"""Custom datatrove steps for Romanian (ADR 0001)."""

from __future__ import annotations

import contextlib
import hashlib
import re
from collections.abc import Iterable
from typing import ClassVar

from datatrove.data import DocumentsPipeline
from datatrove.pipeline.base import PipelineStep
from datatrove.pipeline.formatters.base import BaseFormatter

from rai.restore import Restorer, build_restorer, restore_safe, strip_diacritics_ro
from rai.text import (
    CNP_PLACEHOLDER,
    canonical_url,
    cedilla_count,
    diacritic_letter_counts,
    is_degenerate_vocab,
    line_reject_reason,
    mask_cnp,
    mask_pii,
    ngram_words,
    normalize,
    punctuation_stats,
    url_domain,
    word_counts,
)

# Frequent Romanian function words, for Gopher's "enough stop words" check.
RO_STOP_WORDS = ["de", "și", "în", "la", "a", "cu", "pe", "din", "că", "să", "nu", "se", "care", "un", "o"]


class RomanianNormalizer(BaseFormatter):
    """NFC + cedilla ş/ţ -> comma-below ș/ț. Never touches case or diacritics.

    Records `cedilla_count` first, since normalising erases the cedillas:
    sources written with them come from legacy encodings or keyboards.
    """

    name = "🇷🇴 Romanian normalizer"

    def format(self, text: str) -> str:
        return normalize(text)

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        for doc in data:
            self.stat_update("total")
            with self.track_time():
                n = cedilla_count(doc.text)
                doc.metadata["cedilla_count"] = n
                doc.text = self.format(doc.text)
            if n:
                self.stat_update("docs_with_cedilla")
            yield doc


class DiacriticAnnotator(PipelineStep):
    """Record diacritic rates as metadata; signals, not cuts.

    `diacritic_rate` is the share of letters that are any Romanian diacritic;
    `diacritic_rate_<letter>` (a_breve, a_circ, i_circ, s_comma, t_comma) is
    each one apart, so a text with ă and î but no ș and ț stands out.
    `nearly_diacritic_free` marks documents below `threshold` that have at
    least `min_letters` letters, so experiment 4 (restore vs down-weight)
    can pick them out later.
    """

    name = "🇷🇴 Diacritic annotator"
    type = "📊 - STATS"

    def __init__(self, threshold: float = 0.005, min_letters: int = 200):
        super().__init__()
        self.threshold = threshold
        self.min_letters = min_letters

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        for doc in data:
            with self.track_time():
                counts, n = diacritic_letter_counts(doc.text)
                rate = sum(counts.values()) / n if n else 0.0
                free = n >= self.min_letters and rate < self.threshold
                doc.metadata["diacritic_rate"] = rate
                for name, c in counts.items():
                    doc.metadata[f"diacritic_rate_{name}"] = c / n if n else 0.0
                doc.metadata["nearly_diacritic_free"] = free
            self.stat_update("total")
            self.stat_update("nearly_diacritic_free" if free else "has_diacritics")
            yield doc


class DiacriticRestorer(PipelineStep):
    """Restore diacritics on documents flagged `nearly_diacritic_free` (D5 / Experiment 4).

    Enforces D5 invariants via `rai.restore.restore_safe`: existing Romanian diacritics and
    non-diacriticizable characters are never altered. Records per-document restoration metadata
    (`diacritics_restored`, `diacritics_restorer`, `restore_non_diacritic_edits`).
    """

    name = "🇷🇴 Diacritic restorer"
    type = "✂️ - FORMAT"

    def __init__(
        self,
        restorer: str | Restorer = "identity",
        *,
        only_flagged: bool = True,
        restore_fraction: float = 1.0,
    ):
        super().__init__()
        if not (0.0 <= restore_fraction <= 1.0):
            raise ValueError(f"restore_fraction must be in [0.0, 1.0], got {restore_fraction}")
        self._restorer_spec = restorer if isinstance(restorer, str) else restorer.name
        self._restorer: Restorer | None = None if isinstance(restorer, str) else restorer
        self.only_flagged = only_flagged
        self.restore_fraction = restore_fraction

    def _get_restorer(self) -> Restorer:
        if self._restorer is None:
            self._restorer = build_restorer(self._restorer_spec)
        return self._restorer

    def _selected(self, doc_id: str) -> bool:
        if self.restore_fraction >= 1.0:
            return True
        if self.restore_fraction <= 0.0:
            return False
        bucket = int.from_bytes(hashlib.blake2b(doc_id.encode("utf-8"), digest_size=8).digest(), "big") / (1 << 64)
        return bucket < self.restore_fraction

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        restorer = self._get_restorer()
        for doc in data:
            self.stat_update("total")
            flagged = bool(doc.metadata.get("nearly_diacritic_free", False))
            should_restore = (flagged or not self.only_flagged) and self._selected(str(doc.id))
            if not should_restore:
                doc.metadata["diacritics_restored"] = False
                self.stat_update("skipped")
                yield doc
                continue
            with self.track_time():
                inv, _ = restore_safe(restorer, doc.text)
                doc.text = inv.text
                doc.metadata["diacritics_restored"] = True
                doc.metadata["diacritics_restorer"] = restorer.name
                doc.metadata["restore_existing_diacritic_edits"] = inv.existing_diacritic_edits
                doc.metadata["restore_non_diacritic_edits"] = inv.non_diacritic_edits
            self.stat_update("restored")
            yield doc


class LexicalAnnotator(PipelineStep):
    """Record lexical signals as metadata; signals, not cuts.

    - `words`, `unique_words`: the counts behind Heaps' law. Fits and residuals
      are computed per source afterwards (data/lexical.py), since each source
      has its own curve.
    - `degenerate_vocab`: `min_words`+ words with distinct/total below
      `max_ratio` (forms, tables, repeated templates; Neurograf, Section 2.7).
    - `punct_rate`: punctuation over non-whitespace characters;
      `punct_dominated` marks `punct_min_chars`+ characters above
      `punct_threshold` (dot-leader tables of contents and similar debris).
    """

    name = "🇷🇴 Lexical annotator"
    type = "📊 - STATS"

    def __init__(
        self,
        max_ratio: float = 0.15,
        min_words: int = 500,
        punct_threshold: float = 0.3,
        punct_min_chars: int = 200,
    ):
        super().__init__()
        self.max_ratio = max_ratio
        self.min_words = min_words
        self.punct_threshold = punct_threshold
        self.punct_min_chars = punct_min_chars

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        for doc in data:
            with self.track_time():
                unique, total = word_counts(doc.text)
                punct, visible = punctuation_stats(doc.text)
                rate = punct / visible if visible else 0.0
                degenerate = is_degenerate_vocab(unique, total, self.max_ratio, self.min_words)
                dominated = visible >= self.punct_min_chars and rate > self.punct_threshold
                doc.metadata["words"] = total
                doc.metadata["unique_words"] = unique
                doc.metadata["degenerate_vocab"] = degenerate
                doc.metadata["punct_rate"] = rate
                doc.metadata["punct_dominated"] = dominated
            self.stat_update("total")
            if degenerate:
                self.stat_update("degenerate_vocab")
            if dominated:
                self.stat_update("punct_dominated")
            yield doc


class CNPMasker(PipelineStep):
    """Mask Romanian personal numeric codes (CNP) that pass the checksum.

    Runs in the prepare stage, so no later output (including removed/) holds CNPs.
    """

    name = "🇷🇴 CNP masker"
    type = "✂️ - FORMAT"

    def __init__(self, placeholder: str = CNP_PLACEHOLDER):
        super().__init__()
        self.placeholder = placeholder

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        for doc in data:
            with self.track_time():
                doc.text, n = mask_cnp(doc.text, self.placeholder)
            self.stat_update("total")
            if n:
                self.stat_update("docs_with_cnp")
                self.stat_update("cnps_masked", value=n)
            yield doc


class RomanianPIIMasker(PipelineStep):
    """Mask Romanian PII (IBAN, CNP, e-mail, phone) using rai.text.mask_pii (D6).

    Runs in the prepare stage so no later output (including removed/) holds raw PII.
    """

    name = "🇷🇴 Romanian PII masker"
    type = "✂️ - FORMAT"

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        for doc in data:
            with self.track_time():
                doc.text, counts = mask_pii(doc.text)
            self.stat_update("total")
            if any(counts.values()):
                self.stat_update("docs_with_pii")
            for kind, n in counts.items():
                if n:
                    self.stat_update(f"{kind}_masked", value=n)
            yield doc


class StandardMetadata(PipelineStep):
    """Reduce every source's metadata to one fixed set of string fields.

    Sources carry their own fields (FineWeb-2: url, date, dump, its own
    language scores; HPLT: u, ts, collection, pii, ...), with types that vary from
    document to document. Mixed in one Parquet file they break the schema,
    and their language scores would be confused with ours. Keep only
    provenance, as strings; our own steps add the rest later. The URL is
    also kept in canonical form, with its domain, for URL-level deduplication
    and per-domain caps.
    """

    name = "🧾 Standard metadata"
    type = "✂️ - FORMAT"

    FIELDS: ClassVar[dict[str, tuple[str, ...]]] = {
        "url": ("url", "u"),
        "date": ("date", "ts", "timestamp"),
        "crawl": ("dump", "crawl", "collection"),
    }

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        for doc in data:
            meta = doc.metadata
            new = {"source": str(meta.get("source", ""))}
            for field, aliases in self.FIELDS.items():
                value = next((meta[a] for a in aliases if meta.get(a) is not None), "")
                new[field] = str(value)
            new["url_canonical"] = canonical_url(new["url"])
            new["domain"] = url_domain(new["url"])
            doc.metadata = new
            self.stat_update("total")
            yield doc


class LineFilter(PipelineStep):
    """Drop debris lines inside documents; drop documents left too short.

    Rules in rai.text.line_reject_reason (RoBaseLM, Neurograf Appendix A.2):
    short fragments, mostly non-letter lines, URL lines, short boilerplate.
    Milder than A.2, which drops any line with a URL or bare domain and matches
    boilerplate keywords at any length; its price, SKU and verb-form rules are
    left out (the verb-form rule drops short verbless sentences).
    Records `lines_removed` and `chars_removed` so the effect can be measured.
    """

    name = "🇷🇴 Line filter"
    type = "✂️ - FORMAT"

    def __init__(
        self,
        min_chars: int = 8,
        max_nonletter: float = 0.5,
        boilerplate_max_chars: int = 120,
        min_doc_chars: int = 200,
        exclusion_writer=None,
    ):
        super().__init__()
        self.min_chars = min_chars
        self.max_nonletter = max_nonletter
        self.boilerplate_max_chars = boilerplate_max_chars
        self.min_doc_chars = min_doc_chars
        self.exclusion_writer = exclusion_writer

    def clean(self, text: str) -> tuple[str, int, int, dict[str, int]]:
        kept, removed, chars, reasons = [], 0, 0, {}
        for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            why = line_reject_reason(line, self.min_chars, self.max_nonletter, self.boilerplate_max_chars)
            if why is None:
                kept.append(line if line.strip() else "")
            else:
                removed += 1
                chars += len(line)
                reasons[why] = reasons.get(why, 0) + 1
        cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
        return cleaned, removed, chars, reasons

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        with self.exclusion_writer if self.exclusion_writer else contextlib.nullcontext() as writer:
            for doc in data:
                self.stat_update("total")
                with self.track_time():
                    text, removed, chars, reasons = self.clean(doc.text)
                for why, n in reasons.items():
                    self.stat_update(f"lines_{why}", value=n)
                doc.metadata["lines_removed"] = removed
                doc.metadata["chars_removed"] = chars
                if len(text) < self.min_doc_chars:
                    self.stat_update("dropped_too_short")
                    if writer:
                        writer.write(doc, rank)
                    continue
                doc.text = text
                self.stat_update("forwarded")
                yield doc


def stable_fraction(key: str) -> float:
    """A deterministic number in [0, 1) for `key`, the same in every process."""
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big") / 2**64


class DomainCap(PipelineStep):
    """Keep at most `max_chars` characters per domain, as a deterministic sample.

    `domain_chars` (domain -> characters in the input) is counted beforehand
    (data/pipeline.py, stage `cap`), so every task applies the same cap: a
    document of an over-cap domain is kept when the stable hash of its id falls
    below max_chars / domain size. Documents without a domain, and documents
    of `exempt_sources` (curated institutional portals), are kept.
    """

    name = "🇷🇴 Domain cap"
    type = "🔻 - FILTER"

    def __init__(
        self,
        domain_chars: dict[str, int],
        max_chars: int,
        exempt_sources: Iterable[str] = (),
        exclusion_writer=None,
    ):
        super().__init__()
        self.keep = {d: max_chars / n for d, n in domain_chars.items() if n > max_chars} if max_chars > 0 else {}
        self.exempt = set(exempt_sources)
        self.exclusion_writer = exclusion_writer

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        with self.exclusion_writer if self.exclusion_writer else contextlib.nullcontext() as writer:
            for doc in data:
                self.stat_update("total")
                p = None if doc.metadata.get("source") in self.exempt else self.keep.get(doc.metadata.get("domain", ""))
                if p is not None and stable_fraction(str(doc.id)) >= p:
                    self.stat_update("dropped_over_cap")
                    if writer:
                        writer.write(doc, rank)
                    continue
                self.stat_update("forwarded")
                yield doc


class Decontaminator(PipelineStep):
    """Drop documents that share a word n-gram with the evaluation sets.

    `eval_texts` are the benchmark items, one string per item (question,
    options and answer joined; see rai.io.iter_items). Any document that
    contains one of an item's `n`-word sequences (13, as in GPT-3) is removed,
    so scores are not inflated by memorised items. Items shorter than `n` words,
    as most multiple-choice questions are, match as a whole word sequence if
    they have at least `min_words` words; shorter ones are counted as
    unchecked (`self.unchecked`).
    """

    name = "🧪 Decontaminator"
    type = "🔻 - FILTER"

    def __init__(
        self,
        eval_texts: Iterable[str],
        n: int = 13,
        min_words: int = 6,
        exclusion_writer=None,
        *,
        diacritic_folded: bool = True,
    ):
        super().__init__()
        self.n = n
        self.diacritic_folded = diacritic_folded
        self.ngrams: dict[int, set[tuple[str, ...]]] = {}  # length -> word sequences
        self.folded_ngrams: dict[int, set[tuple[str, ...]]] = {}
        self.items = self.unchecked = 0
        for t in eval_texts:
            words = ngram_words(t)
            if not words:
                continue
            self.items += 1
            if len(words) >= n:
                grams = {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}
                self.ngrams.setdefault(n, set()).update(grams)
                if diacritic_folded:
                    fw = ngram_words(strip_diacritics_ro(t))
                    if len(fw) >= n:
                        self.folded_ngrams.setdefault(n, set()).update(
                            tuple(fw[i : i + n]) for i in range(len(fw) - n + 1)
                        )
            elif len(words) >= min_words:
                self.ngrams.setdefault(len(words), set()).add(tuple(words))
                if diacritic_folded:
                    fw = ngram_words(strip_diacritics_ro(t))
                    if len(fw) >= min_words:
                        self.folded_ngrams.setdefault(len(fw), set()).add(tuple(fw))
            else:
                self.unchecked += 1
        self.exclusion_writer = exclusion_writer

    def contaminated(self, text: str) -> bool:
        words = ngram_words(text)
        for k, grams in self.ngrams.items():
            if any(tuple(words[i : i + k]) in grams for i in range(len(words) - k + 1)):
                return True
        if self.diacritic_folded and self.folded_ngrams:
            fw = ngram_words(strip_diacritics_ro(text))
            for k, grams in self.folded_ngrams.items():
                if any(tuple(fw[i : i + k]) in grams for i in range(len(fw) - k + 1)):
                    return True
        return False

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        with self.exclusion_writer if self.exclusion_writer else contextlib.nullcontext() as writer:
            for doc in data:
                self.stat_update("total")
                with self.track_time():
                    hit = bool(self.ngrams) and self.contaminated(doc.text)
                if hit:
                    self.stat_update("dropped_contaminated")
                    if writer:
                        writer.write(doc, rank)
                    continue
                self.stat_update("forwarded")
                yield doc


class ParagraphDeduplicator(PipelineStep):
    """Exact paragraph-level deduplication before MinHash (roadmap D2)."""

    name = "🇷🇴 Paragraph deduplicator"
    type = "🔻 - DEDUP"

    def __init__(self, min_paragraph_chars: int = 60, min_doc_chars: int = 100):
        super().__init__()
        self.min_paragraph_chars = min_paragraph_chars
        self.min_doc_chars = min_doc_chars

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        seen: set[bytes] = set()
        for doc in data:
            self.stat_update("total")
            kept: list[str] = []
            removed = 0
            for para in re.split(r"\n{2,}", doc.text):
                stripped = para.strip()
                if not stripped:
                    continue
                if len(stripped) >= self.min_paragraph_chars:
                    key = hashlib.blake2b(stripped.encode("utf-8"), digest_size=16).digest()
                    if key in seen:
                        removed += 1
                        continue
                    seen.add(key)
                kept.append(stripped)
            doc.metadata["paragraphs_deduped"] = removed
            new_text = "\n\n".join(kept)
            if len(new_text) < self.min_doc_chars:
                self.stat_update("dropped_after_para_dedup")
                continue
            doc.text = new_text
            self.stat_update("forwarded")
            yield doc


class LegalBoilerplateStripper(PipelineStep):
    """Source-gated exact-substring removal for Romanian legal/Monitorul Oficial boilerplate (roadmap D2)."""

    name = "⚖️ Legal boilerplate stripper"
    type = "✂️ - FORMAT"

    DEFAULT_PATTERNS: ClassVar[tuple[str, ...]] = (
        "MONITORUL OFICIAL AL ROMÂNIEI, PARTEA I",
        "Acest document este protejat de drepturi de autor.",
        "Portal Legislativ - Ministerul Justiției",
    )

    def __init__(
        self,
        substrings: Iterable[str] = DEFAULT_PATTERNS,
        sources: Iterable[str] = ("institutional", "ro_institutional", "legal"),
    ):
        super().__init__()
        self.substrings = tuple(substrings)
        self.sources = set(sources)

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        for doc in data:
            self.stat_update("total")
            if doc.metadata.get("source") in self.sources:
                text = doc.text
                hits = 0
                for sub in self.substrings:
                    if sub in text:
                        text = text.replace(sub, "")
                        hits += 1
                doc.text = re.sub(r"\n{3,}", "\n\n", text).strip()
                doc.metadata["legal_boilerplate_hits"] = hits
                if hits:
                    self.stat_update("stripped_docs")
            yield doc
