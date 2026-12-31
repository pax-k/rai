"""HTML (trafilatura) and PDF (docling) extraction steps + diacritic survival check (roadmap S1, ADR 0001)."""

from __future__ import annotations

from dataclasses import dataclass

from datatrove.data import DocumentsPipeline
from datatrove.pipeline.base import PipelineStep

from rai.text import diacritic_letter_counts, normalize


class HtmlExtractor(PipelineStep):
    """Extract clean text from raw HTML documents using trafilatura."""

    name = "🌐 HTML extractor (trafilatura)"
    type = "✂️ - EXTRACT"

    def __init__(self, include_tables: bool = True, favor_recall: bool = True):
        super().__init__()
        self.include_tables = include_tables
        self.favor_recall = favor_recall

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        import trafilatura

        for doc in data:
            self.stat_update("total")
            try:
                extracted = trafilatura.extract(
                    doc.text,
                    include_tables=self.include_tables,
                    favor_recall=self.favor_recall,
                    include_comments=False,
                )
            except Exception:
                self.stat_update("extraction_error")
                continue
            if not extracted or not extracted.strip():
                self.stat_update("empty_extraction")
                continue
            doc.text = normalize(extracted)
            doc.metadata["extractor"] = "trafilatura"
            self.stat_update("extracted")
            yield doc


class PdfExtractor(PipelineStep):
    """Extract text from PDF file paths stored in doc.metadata['pdf_path'] via docling (optional)."""

    name = "📄 PDF extractor (docling)"
    type = "✂️ - EXTRACT"

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        try:
            from docling.document_converter import DocumentConverter
        except ImportError as e:
            raise ImportError("docling is required for PdfExtractor; install docling to extract PDFs") from e

        converter = DocumentConverter()
        for doc in data:
            self.stat_update("total")
            pdf_path = doc.metadata.get("pdf_path")
            if not pdf_path:
                self.stat_update("missing_pdf_path")
                continue
            try:
                res = converter.convert(str(pdf_path))
                text = res.document.export_to_markdown()
            except Exception:
                self.stat_update("extraction_error")
                continue
            if not text or not text.strip():
                self.stat_update("empty_extraction")
                continue
            doc.text = normalize(text)
            doc.metadata["extractor"] = "docling"
            self.stat_update("extracted")
            yield doc


@dataclass(frozen=True)
class DiacriticSurvivalReport:
    docs: int
    ref_diacritics: int
    ext_diacritics: int
    survival_rate: float
    passed: bool


def check_diacritic_survival(
    extracted_texts: list[str],
    reference_texts: list[str],
    min_survival_rate: float = 0.95,
) -> DiacriticSurvivalReport:
    """Verify Romanian diacritics survive HTML/PDF extraction without encoding corruption (ADR 0001)."""
    if len(extracted_texts) != len(reference_texts) or not extracted_texts:
        raise ValueError("extracted_texts and reference_texts must be non-empty and equal length")
    ref_total = 0
    ext_total = 0
    for ext, ref in zip(extracted_texts, reference_texts, strict=True):
        rc, _ = diacritic_letter_counts(normalize(ref))
        ec, _ = diacritic_letter_counts(normalize(ext))
        ref_total += sum(rc.values())
        ext_total += sum(min(ec[k], rc[k]) for k in rc)
    rate = (ext_total / ref_total) if ref_total else 1.0
    return DiacriticSurvivalReport(
        docs=len(extracted_texts),
        ref_diacritics=ref_total,
        ext_diacritics=ext_total,
        survival_rate=rate,
        passed=rate >= min_survival_rate,
    )
