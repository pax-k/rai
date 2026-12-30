"""Romanian diacritic restoration: invariants, metrics, synthetic noise, and pluggable restorers (D5).

Designed for the pretraining data pipeline (before tokenization, never inside the tokenizer):
- Enforces strict safety invariants (`enforce_diacritic_invariants`): restoration NEVER alters a
  letter that already carries a Romanian diacritic (`ăâîșțĂÂÎȘȚ`) and NEVER alters non-diacriticizable
  characters (digits, code, URLs, punctuation, or other letters).
- Measures `DER` (Diacritic Error Rate), `WDER` (Word Diacritic Error Rate), `CER`, throughput
  (`chars/sec`), and raw non-diacritic edit rates so fast encoder/tagger models (UPB, UTCN, RoBERT)
  can be benchmarked fairly against seq2seq upper bounds (ByT5 / mT5).
- Provides MEID-style rule-based synthetic stripping (`strip_diacritics_ro`, `inject_diacritic_noise`)
  to build evaluation and training pairs from licence-clean Rai corpora.
"""

from __future__ import annotations

import difflib
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from rai.text import RO_DIACRITICS, normalize

# Romanian diacritic -> plain ASCII base letter (case-preserving).
RO_STRIP_MAP: dict[str, str] = {
    "ă": "a",
    "â": "a",
    "î": "i",
    "ș": "s",
    "ț": "t",
    "Ă": "A",
    "Â": "A",
    "Î": "I",
    "Ș": "S",
    "Ț": "T",
}
_RO_STRIP_TABLE = str.maketrans(RO_STRIP_MAP)

# Allowed target characters for each plain diacriticizable base letter (case-preserving).
DIACRITIC_FAMILIES: dict[str, frozenset[str]] = {
    "a": frozenset({"a", "ă", "â"}),
    "A": frozenset({"A", "Ă", "Â"}),
    "i": frozenset({"i", "î"}),
    "I": frozenset({"I", "Î"}),
    "s": frozenset({"s", "ș"}),
    "S": frozenset({"S", "Ș"}),
    "t": frozenset({"t", "ț"}),
    "T": frozenset({"T", "Ț"}),
}

DIACRITICIZABLE_CHARS: frozenset[str] = frozenset().union(*DIACRITIC_FAMILIES.values())
_WORD_RE = re.compile(r"[^\W\d_]+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+|\n+")


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT_RE.split(text.strip()) if s.strip()]


def strip_diacritics_ro(text: str) -> str:
    """Normalize text (NFC + comma-below) and strip ONLY Romanian diacritics (`ăâîșțĂÂÎȘȚ`).

    All other characters (digits, punctuation, code, non-Romanian letters) remain untouched.
    """
    return normalize(text).translate(_RO_STRIP_TABLE)


def inject_diacritic_noise(
    text: str,
    *,
    drop_prob: float = 1.0,
    seed: int = 42,
    mode: str = "all",
) -> str:
    """MEID-style rule-based synthetic Romanian diacritic stripping for benchmark & training pairs.

    Modes:
    - `all`: strip each Romanian diacritic independently with probability `drop_prob`.
    - `cedilla_only`: strip only `ș/ț/Ș/Ț` (simulates legacy keyboard / PDF extraction degradation).
    - `word`: strip all diacritics within a word with probability `drop_prob` (mixed-register web).
    """
    if not (0.0 <= drop_prob <= 1.0):
        raise ValueError(f"drop_prob must be in [0.0, 1.0], got {drop_prob}")
    norm = normalize(text)
    if drop_prob == 0.0:
        return norm
    if mode == "all" and drop_prob == 1.0:
        return norm.translate(_RO_STRIP_TABLE)

    rng = random.Random(seed)
    if mode == "all":
        return "".join(
            RO_STRIP_MAP[ch] if (ch in RO_STRIP_MAP and rng.random() < drop_prob) else ch
            for ch in norm
        )
    if mode == "cedilla_only":
        targets = frozenset("șțȘȚ")
        return "".join(
            RO_STRIP_MAP[ch] if (ch in targets and rng.random() < drop_prob) else ch
            for ch in norm
        )
    if mode == "word":
        def _maybe_strip(m: re.Match) -> str:
            w = m.group(0)
            return w.translate(_RO_STRIP_TABLE) if rng.random() < drop_prob else w

        return _WORD_RE.sub(_maybe_strip, norm)
    raise ValueError(f"unsupported noise mode {mode!r}; expected 'all', 'cedilla_only', or 'word'")


@dataclass(frozen=True)
class InvariantResult:
    """Safe restored text plus raw violation counters observed before enforcement."""

    text: str
    existing_diacritic_edits: int
    non_diacritic_edits: int
    total_chars: int

    @property
    def non_diacritic_edit_rate(self) -> float:
        return self.non_diacritic_edits / self.total_chars if self.total_chars else 0.0


def _merge_equal_len(orig: str, cand: str) -> tuple[str, int, int]:
    out: list[str] = []
    existing_edits = 0
    non_diac_edits = 0
    for o_ch, c_ch in zip(orig, cand, strict=True):
        if o_ch in RO_DIACRITICS:
            if c_ch != o_ch:
                existing_edits += 1
            out.append(o_ch)
        elif o_ch in DIACRITIC_FAMILIES:
            if c_ch in DIACRITIC_FAMILIES[o_ch]:
                out.append(c_ch)
            else:
                non_diac_edits += 1
                out.append(o_ch)
        else:
            if c_ch != o_ch:
                non_diac_edits += 1
            out.append(o_ch)
    return "".join(out), existing_edits, non_diac_edits


def enforce_diacritic_invariants(original: str, candidate: str) -> InvariantResult:
    """Enforce D5 safety invariants on a restorer output, reverting any forbidden edits.

    Guarantees on the returned `text`:
    1. Every character already in `RO_DIACRITICS` in `normalize(original)` is preserved verbatim.
    2. Every non-diacriticizable character is preserved verbatim.
    3. `strip_diacritics_ro(result.text) == strip_diacritics_ro(normalize(original))`.
    """
    orig = normalize(original)
    cand = normalize(candidate)
    if not orig:
        return InvariantResult(text="", existing_diacritic_edits=0, non_diacritic_edits=len(cand), total_chars=0)

    if len(orig) == len(cand):
        safe, ex_edits, nd_edits = _merge_equal_len(orig, cand)
        return InvariantResult(
            text=safe,
            existing_diacritic_edits=ex_edits,
            non_diacritic_edits=nd_edits,
            total_chars=len(orig),
        )

    # Seq2seq length mismatch path (e.g. ByT5 typo rewrite, insertion, or deletion):
    # align on diacritic-stripped skeletons so valid diacritic restorations survive while
    # insertions, deletions, and typo rewrites are reverted and counted honestly.
    orig_skel = orig.translate(_RO_STRIP_TABLE)
    cand_skel = cand.translate(_RO_STRIP_TABLE)
    matcher = difflib.SequenceMatcher(a=orig_skel, b=cand_skel, autojunk=False)

    out: list[str] = []
    existing_edits = 0
    non_diac_edits = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            safe_seg, ex_e, nd_e = _merge_equal_len(orig[i1:i2], cand[j1:j2])
            out.append(safe_seg)
            existing_edits += ex_e
            non_diac_edits += nd_e
        elif tag == "replace":
            # Rewritten span: count non-diacritic edit cost and revert to original span.
            non_diac_edits += max(i2 - i1, j2 - j1)
            out.append(orig[i1:i2])
        elif tag == "delete":
            non_diac_edits += i2 - i1
            out.append(orig[i1:i2])
        elif tag == "insert":
            non_diac_edits += j2 - j1

    return InvariantResult(
        text="".join(out),
        existing_diacritic_edits=existing_edits,
        non_diacritic_edits=non_diac_edits,
        total_chars=len(orig),
    )


@dataclass(frozen=True)
class DocRestorationScore:
    """Per-document restoration quality and safety metrics."""

    diac_errors: int
    diac_total: int
    word_errors: int
    word_total: int
    char_errors: int
    char_total: int
    existing_diacritic_edits: int
    non_diacritic_edits: int
    elapsed_s: float
    sentence_errors: int = 0
    sentence_total: int = 0

    @property
    def der(self) -> float:
        return self.diac_errors / self.diac_total if self.diac_total else 0.0

    @property
    def wder(self) -> float:
        return self.word_errors / self.word_total if self.word_total else 0.0

    @property
    def cer(self) -> float:
        return self.char_errors / self.char_total if self.char_total else 0.0

    @property
    def sder(self) -> float:
        return self.sentence_errors / self.sentence_total if self.sentence_total else 0.0

    @property
    def sentence_accuracy(self) -> float:
        return 1.0 - self.sder

    @property
    def non_diacritic_edit_rate(self) -> float:
        return self.non_diacritic_edits / self.char_total if self.char_total else 0.0


def _char_edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b, strict=True))
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    edits = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace":
            edits += max(i2 - i1, j2 - j1)
        elif tag == "delete":
            edits += i2 - i1
        elif tag == "insert":
            edits += j2 - j1
    return edits


def score_restoration(
    gold: str,
    restored: str,
    *,
    existing_diacritic_edits: int = 0,
    non_diacritic_edits: int = 0,
    elapsed_s: float = 0.0,
) -> DocRestorationScore:
    """Score a restored string against gold Romanian text (DER, WDER, CER)."""
    g = normalize(gold)
    r = normalize(restored)

    if len(g) == len(r):
        diac_total = 0
        diac_errors = 0
        for g_ch, r_ch in zip(g, r, strict=True):
            if g_ch in DIACRITICIZABLE_CHARS:
                diac_total += 1
                if g_ch != r_ch:
                    diac_errors += 1
    else:
        # Align via stripped skeletons when lengths differ (e.g. raw seq2seq output).
        matcher = difflib.SequenceMatcher(a=g.translate(_RO_STRIP_TABLE), b=r.translate(_RO_STRIP_TABLE), autojunk=False)
        diac_total = sum(ch in DIACRITICIZABLE_CHARS for ch in g)
        diac_correct = 0
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for g_ch, r_ch in zip(g[i1:i2], r[j1:j2], strict=True):
                    if g_ch in DIACRITICIZABLE_CHARS and g_ch == r_ch:
                        diac_correct += 1
        diac_errors = diac_total - diac_correct

    g_words = _WORD_RE.findall(g)
    r_words = _WORD_RE.findall(r)
    word_total = sum(any(ch in DIACRITICIZABLE_CHARS for ch in w) for w in g_words)
    if len(g_words) == len(r_words):
        word_errors = sum(
            1
            for gw, rw in zip(g_words, r_words, strict=True)
            if any(ch in DIACRITICIZABLE_CHARS for ch in gw) and gw != rw
        )
    else:
        matcher = difflib.SequenceMatcher(
            a=[w.translate(_RO_STRIP_TABLE) for w in g_words],
            b=[w.translate(_RO_STRIP_TABLE) for w in r_words],
            autojunk=False,
        )
        word_correct = 0
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for gw, rw in zip(g_words[i1:i2], r_words[j1:j2], strict=True):
                    if any(ch in DIACRITICIZABLE_CHARS for ch in gw) and gw == rw:
                        word_correct += 1
        word_errors = word_total - word_correct

    g_sents = _split_sentences(g)
    r_sents = _split_sentences(r)
    sentence_total = sum(any(ch in DIACRITICIZABLE_CHARS for ch in s) for s in g_sents)
    if len(g_sents) == len(r_sents):
        sentence_errors = sum(
            1
            for gs, rs in zip(g_sents, r_sents, strict=True)
            if any(ch in DIACRITICIZABLE_CHARS for ch in gs) and gs != rs
        )
    else:
        matcher = difflib.SequenceMatcher(
            a=[s.translate(_RO_STRIP_TABLE) for s in g_sents],
            b=[s.translate(_RO_STRIP_TABLE) for s in r_sents],
            autojunk=False,
        )
        sent_correct = 0
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for gs, rs in zip(g_sents[i1:i2], r_sents[j1:j2], strict=True):
                    if any(ch in DIACRITICIZABLE_CHARS for ch in gs) and gs == rs:
                        sent_correct += 1
        sentence_errors = sentence_total - sent_correct

    char_errors = _char_edit_distance(g, r)
    return DocRestorationScore(
        diac_errors=diac_errors,
        diac_total=diac_total,
        word_errors=word_errors,
        word_total=word_total,
        char_errors=char_errors,
        char_total=len(g),
        existing_diacritic_edits=existing_diacritic_edits,
        non_diacritic_edits=non_diacritic_edits,
        elapsed_s=elapsed_s,
        sentence_errors=sentence_errors,
        sentence_total=sentence_total,
    )


def aggregate_scores(scores: list[DocRestorationScore]) -> dict[str, Any]:
    """Pool document-level scores into corpus-level DER, WDER, CER, sentence accuracy, edit rates, and throughput."""
    diac_err = sum(s.diac_errors for s in scores)
    diac_tot = sum(s.diac_total for s in scores)
    word_err = sum(s.word_errors for s in scores)
    word_tot = sum(s.word_total for s in scores)
    sent_err = sum(s.sentence_errors for s in scores)
    sent_tot = sum(s.sentence_total for s in scores)
    char_err = sum(s.char_errors for s in scores)
    char_tot = sum(s.char_total for s in scores)
    ex_edits = sum(s.existing_diacritic_edits for s in scores)
    nd_edits = sum(s.non_diacritic_edits for s in scores)
    elapsed = sum(s.elapsed_s for s in scores)
    return {
        "docs": len(scores),
        "chars": char_tot,
        "diac_positions": diac_tot,
        "words_with_diac_positions": word_tot,
        "sentences_with_diac_positions": sent_tot,
        "der": round(diac_err / diac_tot, 6) if diac_tot else 0.0,
        "wder": round(word_err / word_tot, 6) if word_tot else 0.0,
        "cer": round(char_err / char_tot, 6) if char_tot else 0.0,
        "sder": round(sent_err / sent_tot, 6) if sent_tot else 0.0,
        "sentence_accuracy": round(1.0 - (sent_err / sent_tot), 6) if sent_tot else 1.0,
        "existing_diacritic_edits": ex_edits,
        "non_diacritic_edits": nd_edits,
        "non_diacritic_edit_rate": round(nd_edits / char_tot, 6) if char_tot else 0.0,
        "elapsed_s": round(elapsed, 4),
        "chars_per_sec": round(char_tot / elapsed, 1) if elapsed > 0 else None,
    }


def paired_bootstrap_der(
    scores_a: list[DocRestorationScore],
    scores_b: list[DocRestorationScore],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap over documents for `DER(a) - DER(b)` (negative means `a` is better)."""
    if len(scores_a) != len(scores_b):
        raise ValueError("paired bootstrap requires equal-length score lists")
    n = len(scores_a)
    if n == 0:
        return {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    def _pooled_der(items: list[DocRestorationScore]) -> float:
        tot = sum(s.diac_total for s in items)
        return sum(s.diac_errors for s in items) / tot if tot else 0.0

    point = _pooled_der(scores_a) - _pooled_der(scores_b)
    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        a_err = sum(scores_a[i].diac_errors for i in idxs)
        a_tot = sum(scores_a[i].diac_total for i in idxs)
        b_err = sum(scores_b[i].diac_errors for i in idxs)
        b_tot = sum(scores_b[i].diac_total for i in idxs)
        da = a_err / a_tot if a_tot else 0.0
        db = b_err / b_tot if b_tot else 0.0
        diffs.append(da - db)
    diffs.sort()
    lo = diffs[int(0.025 * n_resamples)]
    hi = diffs[min(n_resamples - 1, int(0.975 * n_resamples))]
    return {"diff": round(point, 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6)}


# --- Pluggable Restorer interface & implementations ------------------------


class Restorer(Protocol):
    name: str

    def restore_raw(self, text: str) -> str: ...


class IdentityRestorer:
    """No-op baseline (measures raw stripped text error rate)."""

    name = "identity"

    def restore_raw(self, text: str) -> str:
        return text


class DictRestorer:
    """Tiny case-preserving word-dictionary restorer (offline smoke / unambiguous lookup)."""

    def __init__(self, mapping: dict[str, str], name: str = "dict") -> None:
        self.name = name
        self._map = {k.casefold(): normalize(v) for k, v in mapping.items()}

    def restore_raw(self, text: str) -> str:
        def _sub(m: re.Match) -> str:
            w = m.group(0)
            target = self._map.get(w.casefold())
            if target is None or len(target) != len(w):
                return w
            if w.isupper():
                return target.upper()
            if w[0].isupper():
                return target[0].upper() + target[1:]
            return target

        return _WORD_RE.sub(_sub, text)


def _chunk_text(text: str, max_chars: int = 400) -> list[str]:
    """Split text into <=max_chars chunks preferring newline/sentence/space boundaries."""
    if not text or len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            for sep in ("\n", ". ", "! ", "? ", " "):
                pos = text.rfind(sep, start, end)
                if pos > start:
                    end = pos + len(sep)
                    break
        chunks.append(text[start:end])
        start = end
    return chunks


def _select_torch_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class RoDiacriticsRestorer:
    """UPB Romanian diacritic restorer adapter (`ro-diacritics` package, Ruseți/Coteț/Dascălu)."""

    name = "upb:ro-diacritics"

    def __init__(self) -> None:
        self._fn: Any = None

    def _load(self) -> None:
        if self._fn is not None:
            return
        try:
            from ro_diacritics import restore_diacritics
        except ImportError as e:
            raise RuntimeError(
                "UPB restorer requires `ro-diacritics` (`uv pip install ro-diacritics`)"
            ) from e
        self._fn = restore_diacritics

    def restore_raw(self, text: str) -> str:
        self._load()
        return str(self._fn(text))


_TAG_LABEL_TO_DIAC: dict[str, str] = {
    "a_breve": "ă",
    "ă": "ă",
    "a_circ": "â",
    "â": "â",
    "i_circ": "î",
    "î": "î",
    "s_comma": "ș",
    "ș": "ș",
    "ş": "ș",
    "t_comma": "ț",
    "ț": "ț",
    "ţ": "ț",
}


def apply_char_label(orig_ch: str, label: str) -> str:
    """Apply a predicted diacritic class label to a single character, preserving case."""
    mapped = _TAG_LABEL_TO_DIAC.get(label.strip().lower())
    if mapped is None:
        return orig_ch
    candidate = mapped.upper() if orig_ch.isupper() else mapped
    allowed = DIACRITIC_FAMILIES.get(orig_ch)
    return candidate if (allowed is not None and candidate in allowed) else orig_ch


class HFTokenTaggerRestorer:
    """Fast encoder-only token/char classification restorer (e.g. RoBERT / custom D5 tagger)."""

    def __init__(self, model_id: str, *, chunk_chars: int = 400) -> None:
        self.name = f"tagger:{model_id}"
        self.model_id = model_id
        self.chunk_chars = chunk_chars
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        except ValueError:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, use_fast=False)
        self._model = AutoModelForTokenClassification.from_pretrained(self.model_id)
        self._device = _select_torch_device()
        self._model.to(self._device)
        self._model.eval()

    def restore_raw(self, text: str) -> str:
        import torch

        self._load()
        id2label = getattr(self._model.config, "id2label", {})
        outs: list[str] = []
        with torch.no_grad():
            for chunk in _chunk_text(text, self.chunk_chars):
                enc = self._tokenizer(
                    chunk,
                    return_tensors="pt",
                    return_offsets_mapping=True,
                    truncation=True,
                )
                offsets = enc.pop("offset_mapping")[0].tolist()
                enc = {k: v.to(self._device) for k, v in enc.items()}
                preds = self._model(**enc).logits.argmax(dim=-1)[0].tolist()
                chars = list(chunk)
                for (start, end), pred_id in zip(offsets, preds, strict=True):
                    if end <= start or end - start != 1:
                        continue
                    label = str(id2label.get(pred_id, id2label.get(str(pred_id), "")))
                    chars[start] = apply_char_label(chars[start], label)
                outs.append("".join(chars))
        return "".join(outs)


class HFSeq2SeqRestorer:
    """Seq2seq restorer adapter (e.g. ByT5 / mT5) for accuracy upper-bound benchmarking."""

    def __init__(self, model_id: str, *, max_new_tokens: int = 512, chunk_chars: int = 400) -> None:
        self.name = f"seq2seq:{model_id}"
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.chunk_chars = chunk_chars
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        except ValueError:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, use_fast=False)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id)
        self._device = _select_torch_device()
        self._model.to(self._device)
        self._model.eval()

    def restore_raw(self, text: str) -> str:
        import torch

        self._load()
        outs: list[str] = []
        with torch.no_grad():
            for chunk in _chunk_text(text, self.chunk_chars):
                enc = self._tokenizer(chunk, return_tensors="pt", truncation=True).to(self._device)
                gen = self._model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False)
                outs.append(self._tokenizer.decode(gen[0], skip_special_tokens=True))
        return "".join(outs)


def restore_safe(restorer: Restorer, text: str) -> tuple[InvariantResult, float]:
    """Run a restorer, enforce D5 invariants, and return `(InvariantResult, elapsed_s)`."""
    t0 = time.perf_counter()
    raw = restorer.restore_raw(text)
    elapsed = time.perf_counter() - t0
    return enforce_diacritic_invariants(text, raw), elapsed


def build_restorer(spec: str) -> Restorer:
    """Resolve a CLI restorer spec (`identity`, `upb`, `char:<dir>`, `tagger:<id>`, `seq2seq:<id>`)."""
    if spec == "identity":
        return IdentityRestorer()
    if spec in {"upb", "ro-diacritics"}:
        return RoDiacriticsRestorer()
    if spec.startswith("char:"):
        return CharTaggerRestorer(spec.split(":", 1)[1])
    if spec.startswith("tagger:"):
        return HFTokenTaggerRestorer(spec.split(":", 1)[1])
    if spec.startswith("seq2seq:"):
        return HFSeq2SeqRestorer(spec.split(":", 1)[1])
    raise ValueError(
        f"unsupported restorer spec {spec!r}; expected 'identity', 'upb', 'char:<dir>', "
        "'tagger:<model_id>', or 'seq2seq:<model_id>'"
    )


# --- Native PyTorch CharCNN+BiGRU Diacritic Tagger (D5, Apache 2.0) --------
# Zero legacy dependencies (no torchtext, no nltk); 0.00% non-diacritic edits by construction.

CHAR_TAG_LABELS = ("KEEP", "A_BREVE", "A_CIRC", "I_CIRC", "S_COMMA", "T_COMMA")
_DIAC_TO_TAG_ID: dict[str, int] = {
    "ă": 1,
    "Ă": 1,
    "â": 2,
    "Â": 2,
    "î": 3,
    "Î": 3,
    "ș": 4,
    "Ș": 4,
    "ț": 5,
    "Ț": 5,
}
_TAG_ID_TO_LOWER: dict[int, str] = {1: "ă", 2: "â", 3: "î", 4: "ș", 5: "ț"}
_ALLOWED_TAG_IDS: dict[str, tuple[int, ...]] = {
    "a": (0, 1, 2),
    "A": (0, 1, 2),
    "i": (0, 3),
    "I": (0, 3),
    "s": (0, 4),
    "S": (0, 4),
    "t": (0, 5),
    "T": (0, 5),
}

# Fixed deterministic character vocabulary (ASCII printable + Romanian diacritics + common punctuation).
_CHAR_VOCAB_CHARS = (
    "".join(chr(c) for c in range(32, 127))
    + "\n\tăâîșțĂÂÎȘȚ„”«»–—…"
)
CHAR_TO_ID: dict[str, int] = {ch: idx + 2 for idx, ch in enumerate(_CHAR_VOCAB_CHARS)}
CHAR_PAD_ID = 0
CHAR_UNK_ID = 1
CHAR_VOCAB_SIZE = len(CHAR_TO_ID) + 2


def encode_char_ids(text: str) -> list[int]:
    """Encode normalized text into fixed char IDs (`0=pad`, `1=unk`)."""
    return [CHAR_TO_ID.get(ch, CHAR_UNK_ID) for ch in text]


def encode_char_targets(gold: str, noisy: str) -> list[int]:
    """Build per-character class targets (0..5 on plain diacriticizable positions, -100 elsewhere)."""
    g = normalize(gold)
    n = normalize(noisy)
    if len(g) != len(n):
        raise ValueError(f"gold and noisy must have equal length ({len(g)} vs {len(n)})")
    targets: list[int] = []
    for g_ch, n_ch in zip(g, n, strict=True):
        if n_ch in _ALLOWED_TAG_IDS:
            targets.append(_DIAC_TO_TAG_ID.get(g_ch, 0))
        else:
            targets.append(-100)
    return targets


def build_char_tagger_model(
    *,
    vocab_size: int = CHAR_VOCAB_SIZE,
    emb_dim: int = 64,
    cnn_channels: int = 128,
    hidden_size: int = 192,
    num_layers: int = 2,
    dropout: float = 0.1,
) -> Any:
    """Construct a lightweight PyTorch `CharCNNBiGRU` diacritic tagger (zero non-torch deps)."""
    import torch
    from torch import nn

    class CharCNNBiGRU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=CHAR_PAD_ID)
            c_each = cnn_channels // 2
            self.conv3 = nn.Conv1d(emb_dim, c_each, kernel_size=3, padding=1)
            self.conv5 = nn.Conv1d(emb_dim, cnn_channels - c_each, kernel_size=5, padding=2)
            self.act = nn.GELU()
            self.drop = nn.Dropout(dropout)
            self.gru = nn.GRU(
                input_size=cnn_channels,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.head = nn.Linear(hidden_size * 2, len(CHAR_TAG_LABELS))

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            x = self.emb(input_ids).transpose(1, 2)  # (B, E, T)
            h = torch.cat([self.conv3(x), self.conv5(x)], dim=1)
            h = self.drop(self.act(h)).transpose(1, 2)  # (B, T, C)
            h, _ = self.gru(h)
            return self.head(self.drop(h))  # (B, T, 6)

    return CharCNNBiGRU()


def decode_char_predictions(noisy: str, logits_rows: list[list[float]]) -> str:
    """Decode per-character logits with strict family masking (0.00% non-diacritic edits)."""
    chars = list(noisy)
    for idx, ch in enumerate(chars):
        allowed = _ALLOWED_TAG_IDS.get(ch)
        if allowed is None:
            continue
        row = logits_rows[idx]
        best_tag = max(allowed, key=lambda t: row[t])
        if best_tag != 0:
            diac = _TAG_ID_TO_LOWER[best_tag]
            chars[idx] = diac.upper() if ch.isupper() else diac
    return "".join(chars)


class CharTaggerRestorer:
    """Fast native PyTorch `CharCNNBiGRU` restorer loaded from a `tools/train_restore.py` dir."""

    def __init__(self, model_dir: str | Path, *, chunk_chars: int = 512, batch_size: int = 32) -> None:
        self.model_dir = Path(model_dir)
        self.name = f"char:{self.model_dir}"
        self.chunk_chars = chunk_chars
        self.batch_size = batch_size
        self._model: Any = None
        self._device: str = "cpu"

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch

        cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self._model = build_char_tagger_model(
            vocab_size=int(cfg.get("vocab_size", CHAR_VOCAB_SIZE)),
            emb_dim=int(cfg.get("emb_dim", 64)),
            cnn_channels=int(cfg.get("cnn_channels", 128)),
            hidden_size=int(cfg.get("hidden_size", 192)),
            num_layers=int(cfg.get("num_layers", 2)),
            dropout=float(cfg.get("dropout", 0.1)),
        )
        state = torch.load(self.model_dir / "model.pt", map_location="cpu", weights_only=True)
        self._model.load_state_dict(state)
        self._device = _select_torch_device()
        self._model.to(self._device)
        self._model.eval()

    def restore_raw(self, text: str) -> str:
        import torch

        self._load()
        norm = normalize(text)
        chunks = _chunk_text(norm, self.chunk_chars)
        outs: list[str] = []
        with torch.no_grad():
            for i in range(0, len(chunks), self.batch_size):
                batch = chunks[i : i + self.batch_size]
                encoded = [encode_char_ids(c) for c in batch]
                max_len = max((len(e) for e in encoded), default=0)
                if max_len == 0:
                    outs.extend(batch)
                    continue
                padded = [e + [CHAR_PAD_ID] * (max_len - len(e)) for e in encoded]
                inp = torch.tensor(padded, dtype=torch.long, device=self._device)
                logits = self._model(inp).cpu().tolist()
                for c, l_rows in zip(batch, logits, strict=True):
                    outs.append(decode_char_predictions(c, l_rows[: len(c)]))
        return "".join(outs)
