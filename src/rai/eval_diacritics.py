"""Generation diacritic accuracy & plain-ASCII diagnostic (roadmap E8, ADR 0003).

Scores generated Romanian continuations for comma-below diacritic fidelity (DER, WDER, CER,
legacy cedilla rate) against a reference or D5 restorer, plus paired diacritics vs.
non-ambiguous plain-ASCII prompt robustness.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from rai.restore import aggregate_scores, score_restoration, strip_diacritics_ro
from rai.text import cedilla_count, normalize


@dataclass(frozen=True)
class DiacriticPrompt:
    id: str
    domain: str
    prompt_diacritics: str
    prompt_ascii: str
    reference_continuation: str | None = None


def load_diacritic_prompts(path: str | Path) -> list[DiacriticPrompt]:
    p = Path(path)
    out: list[DiacriticPrompt] = []
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        pid = row.get("id")
        prompt_d = row.get("prompt_diacritics")
        if not isinstance(pid, str) or not isinstance(prompt_d, str) or not prompt_d.strip():
            raise ValueError(f"{p}:{lineno}: invalid prompt record")
        prompt_a = row.get("prompt_ascii") or strip_diacritics_ro(prompt_d)
        if unicodedata.normalize("NFC", prompt_d) != prompt_d:
            raise ValueError(f"{p}:{lineno}: prompt_diacritics not NFC")
        if cedilla_count(prompt_d) > 0:
            raise ValueError(f"{p}:{lineno}: prompt_diacritics contains cedilla")
        out.append(
            DiacriticPrompt(
                id=pid,
                domain=str(row.get("domain", "general")),
                prompt_diacritics=prompt_d,
                prompt_ascii=prompt_a,
                reference_continuation=row.get("reference_continuation"),
            )
        )
    return out


def score_generations(
    predictions: list[str],
    references: list[str],
) -> dict:
    """Compute DER, WDER, CER, sentence accuracy, and legacy cedilla counts."""
    if len(predictions) != len(references) or not predictions:
        raise ValueError("predictions and references must be non-empty and of equal length")
    raw_cedillas = sum(cedilla_count(p) for p in predictions)
    norm_preds = [normalize(p) for p in predictions]
    norm_refs = [normalize(r) for r in references]
    doc_scores = [score_restoration(r, p) for r, p in zip(norm_refs, norm_preds, strict=True)]
    metrics = aggregate_scores(doc_scores)
    return {
        "n": len(predictions),
        "der": metrics["der"],
        "wder": metrics["wder"],
        "cer": metrics["cer"],
        "sentence_accuracy": metrics["sentence_accuracy"],
        "non_diacritic_edit_rate": metrics["non_diacritic_edit_rate"],
        "cedilla_chars": raw_cedillas,
    }


def score_paired_ascii_probe(
    diacritics_outputs: list[str],
    ascii_outputs: list[str],
    references: list[str],
    ascii_references: list[str] | None = None,
) -> dict:
    """Compare diacritic fidelity when prompted with diacritics vs. stripped plain-ASCII."""
    m_dia = score_generations(diacritics_outputs, references)
    m_asc = score_generations(ascii_outputs, references if ascii_references is None else ascii_references)
    return {
        "diacritics_prompt": m_dia,
        "ascii_prompt": m_asc,
        "der_delta_ascii_minus_diacritics": m_asc["der"] - m_dia["der"],
        "wder_delta_ascii_minus_diacritics": m_asc["wder"] - m_dia["wder"],
    }
