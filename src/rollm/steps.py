"""Custom datatrove steps for Romanian (ADR 0001)."""

from __future__ import annotations

from typing import ClassVar

from datatrove.data import DocumentsPipeline
from datatrove.pipeline.base import PipelineStep
from datatrove.pipeline.formatters.base import BaseFormatter

from rollm.text import (
    CNP_PLACEHOLDER,
    HEAPS_BETA,
    HEAPS_K,
    cedilla_count,
    diacritic_letter_counts,
    heaps_surplus,
    mask_cnp,
    normalize,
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


class HeapsAnnotator(PipelineStep):
    """Record vocabulary size against length (Heaps' law); a signal, not a cut.

    Stores `words` and `unique_words`, so `heaps_surplus` can be recomputed
    after refitting k and beta on our own corpus (`rollm.text.fit_heaps`),
    and `heaps_surplus` = log10(unique / (k * words**beta)) with the configured
    k and beta (NaN with no words). Strongly negative: repetitive documents.
    """

    name = "🇷🇴 Heaps annotator"
    type = "📊 - STATS"

    def __init__(self, k: float = HEAPS_K, beta: float = HEAPS_BETA):
        super().__init__()
        self.k = k
        self.beta = beta

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        for doc in data:
            with self.track_time():
                unique, total = word_counts(doc.text)
                doc.metadata["words"] = total
                doc.metadata["unique_words"] = unique
                doc.metadata["heaps_surplus"] = heaps_surplus(unique, total, self.k, self.beta)
            self.stat_update("total")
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


class StandardMetadata(PipelineStep):
    """Reduce every source's metadata to one fixed set of string fields.

    Sources carry their own fields (FineWeb-2: url, date, dump, its own
    language scores; HPLT: u, ts, collection, pii, ...), with types that vary from
    document to document. Mixed in one Parquet file they break the schema,
    and their language scores would be confused with ours. Keep only
    provenance, as strings; our own steps add the rest later.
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
            doc.metadata = new
            self.stat_update("total")
            yield doc
