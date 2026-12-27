"""Custom datatrove steps for Romanian (ADR 0001)."""

from __future__ import annotations

from datatrove.data import DocumentsPipeline
from datatrove.pipeline.base import PipelineStep
from datatrove.pipeline.formatters.base import BaseFormatter

from rollm.text import CNP_PLACEHOLDER, diacritic_stats, mask_cnp, normalize

# Frequent Romanian function words, for Gopher's "enough stop words" check.
RO_STOP_WORDS = ["de", "și", "în", "la", "a", "cu", "pe", "din", "că", "să", "nu", "se", "care", "un", "o"]


class RomanianNormalizer(BaseFormatter):
    """NFC + cedilla ş/ţ -> comma-below ș/ț. Never touches case or diacritics."""

    name = "🇷🇴 Romanian normalizer"

    def format(self, text: str) -> str:
        return normalize(text)


class DiacriticAnnotator(PipelineStep):
    """Record diacritic rate as metadata; a signal, not a cut.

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
                d, n = diacritic_stats(doc.text)
                rate = d / n if n else 0.0
                free = n >= self.min_letters and rate < self.threshold
                doc.metadata["diacritic_rate"] = rate
                doc.metadata["nearly_diacritic_free"] = free
            self.stat_update("total")
            self.stat_update("nearly_diacritic_free" if free else "has_diacritics")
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
