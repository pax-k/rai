"""Bits per byte (BPB) scoring and paired-document bootstrap comparison (ADR 0002, ADR 0003; E2).

- `doc_bits`: strided sliding-window negative log-likelihood in bits with NO `[EOS]` prefix. Every
  token in `ids[1:]` is scored exactly once, and windows `>= 1` keep `window - stride` tokens of
  left context so long documents suffer zero cold-start resets.
- `score_domains`: scores domains of `(doc_id, text)` pairs for either a raw `tokenizers.Tokenizer`
  (via `encode_raw`) or a HuggingFace tokenizer (raw special-token safe).
- `bpb_diff`: paired-document bootstrap (`10,000` resamples) with decoupled per-domain/pair seeding.
- `holm_bonferroni` / `holm_intervals`: step-down Holm-Bonferroni correction across decision domains.
"""

from __future__ import annotations

import hashlib
import inspect
import math
from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from rai.tokenization import encode_raw
from rai.tokenizer_gate import collapse_whitespace

DECISION_DOMAINS = ("web", "wiki", "legal")
REPORTED_DOMAINS = ("legal_ws_collapsed", "books", "en", "code", "maths")
REQUIRED_DOMAINS = ("web", "wiki", "legal", "books", "en", "code", "maths")

__all__ = [
    "DECISION_DOMAINS",
    "REPORTED_DOMAINS",
    "REQUIRED_DOMAINS",
    "bootstrap_bpb_diffs",
    "bpb_diff",
    "collapse_whitespace",
    "doc_bits",
    "holm_bonferroni",
    "holm_intervals",
    "kish_n_eff",
    "make_encode_fn",
    "pair_seed",
    "score_domains",
]


def _model_device(model) -> torch.device:
    dev = getattr(model, "device", None)
    if isinstance(dev, torch.device):
        return dev
    if isinstance(dev, str):
        return torch.device(dev)
    if hasattr(model, "parameters"):
        try:
            return next(model.parameters()).device
        except StopIteration:
            pass
    return torch.device("cpu")


def _accepts_use_cache(model) -> bool:
    fn = getattr(model, "forward", None) if callable(getattr(model, "forward", None)) else model
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "use_cache" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def doc_bits(model, ids: Sequence[int], window: int = 4096, stride: int = 2048) -> float:
    """Total negative log2-likelihood (bits) of `ids` under `model` using strided sliding windows.

    Feeds `ids` directly with no `[EOS]` prefix (matching document-masked pretraining where every
    document starts at position 0). Window 0 scores targets `1..min(n, window)-1`; each subsequent
    window advances `start` by `stride` and scores only newly covered target positions
    `prev_end..end-1`, guaranteeing every token in `ids[1:]` is scored once with `window - stride`
    tokens of left context on windows `>= 1`.
    """
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    if stride <= 0 or stride > window - 1:
        raise ValueError(f"stride must satisfy 0 < stride <= window - 1, got stride={stride}, window={window}")
    n = len(ids)
    if n < 2:
        return 0.0

    device = _model_device(model)
    pass_use_cache = _accepts_use_cache(model)
    total_nats = 0.0
    start = 0
    scored_end = 1

    with torch.inference_mode():
        while scored_end < n:
            end = min(start + window, n)
            chunk = torch.tensor([ids[start:end]], dtype=torch.long, device=device)
            out = model(chunk, use_cache=False) if pass_use_cache else model(chunk)
            logits = out.logits if hasattr(out, "logits") else out

            # Target sequence indices [scored_end, end) correspond to chunk indices [t_start, t_end).
            t_start = scored_end - start
            t_end = end - start
            pred = logits[0, t_start - 1 : t_end - 1, :].float()
            target = chunk[0, t_start:t_end]
            total_nats += float(F.cross_entropy(pred, target, reduction="sum").item())

            scored_end = end
            start += stride

    return total_nats / math.log(2.0)


def kish_n_eff(weights: Sequence[int | float]) -> float:
    """Kish effective sample size (sum w)^2 / sum(w^2) for byte-weighted document averages."""
    total = float(sum(weights))
    sq = float(sum(w * w for w in weights))
    return (total * total) / sq if sq > 0.0 else 0.0


def make_encode_fn(tok) -> Callable[[str], list[int]]:
    """Return a `text -> list[int]` encoder safe against literal special tokens in raw text.

    Supports raw `tokenizers.Tokenizer`, fast HuggingFace tokenizers (via `.backend_tokenizer`),
    and slow HuggingFace tokenizers (`split_special_tokens=True` when supported).
    """
    if isinstance(tok, Tokenizer):
        return lambda text: encode_raw(tok, text)
    backend = getattr(tok, "backend_tokenizer", None)
    if isinstance(backend, Tokenizer):
        return lambda text: encode_raw(backend, text)

    def _encode_slow(text: str) -> list[int]:
        if hasattr(tok, "split_special_tokens"):
            before = tok.split_special_tokens
            tok.split_special_tokens = True
            try:
                return list(tok.encode(text, add_special_tokens=False))
            finally:
                tok.split_special_tokens = before
        return list(tok.encode(text, add_special_tokens=False))

    return _encode_slow


def score_domains(
    model,
    tok,
    domains: dict[str, list[tuple[str, str]]],
    window: int = 4096,
    stride: int = 2048,
    encode_fn: Callable[[str], list[int]] | None = None,
) -> dict[str, dict]:
    """Score every `(doc_id, text)` in each domain and return per-doc bits/bytes, Kish N_eff and BPB."""
    enc = encode_fn if encode_fn is not None else make_encode_fn(tok)
    out: dict[str, dict] = {}
    for domain, items in domains.items():
        docs_out: list[dict] = []
        total_bits = 0.0
        total_bytes = 0
        for doc_id, text in items:
            ids = enc(text)
            bits = doc_bits(model, ids, window=window, stride=stride)
            nbytes = len(text.encode("utf-8"))
            docs_out.append({"id": doc_id, "bits": bits, "bytes": nbytes})
            total_bits += bits
            total_bytes += nbytes
        out[domain] = {
            "docs": docs_out,
            "num_docs": len(docs_out),
            "total_bits": total_bits,
            "total_bytes": total_bytes,
            "n_eff": kish_n_eff([d["bytes"] for d in docs_out]),
            "bpb": total_bits / total_bytes if total_bytes else 0.0,
        }
    return out


def pair_seed(base_seed: int, domain: str, arm_a: str, arm_b: str) -> int:
    """Decoupled deterministic 64-bit RNG seed for one `(base_seed, domain, arm_a, arm_b)` tuple."""
    payload = f"{base_seed}\0{domain}\0{arm_a}\0{arm_b}".encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def _unpack_paired(
    items: Sequence[dict | tuple],
) -> tuple[list[str] | None, np.ndarray, np.ndarray]:
    ids: list[str] | None = None
    bits: list[float] = []
    nbytes: list[float] = []
    for idx, item in enumerate(items):
        if isinstance(item, dict):
            has_id = "id" in item
            if idx == 0:
                ids = [] if has_id else None
            elif (ids is not None) != has_id:
                raise ValueError("inconsistent presence of 'id' across documents")
            if ids is not None:
                ids.append(str(item["id"]))
            bits.append(float(item["bits"]))
            nbytes.append(float(item["bytes"]))
        elif isinstance(item, tuple) and len(item) == 2:
            if idx == 0:
                ids = None
            elif ids is not None:
                raise ValueError("inconsistent document representation")
            bits.append(float(item[0]))
            nbytes.append(float(item[1]))
        elif isinstance(item, tuple) and len(item) == 3:
            if idx == 0:
                ids = []
            elif ids is None:
                raise ValueError("inconsistent document representation")
            ids.append(str(item[0]))
            bits.append(float(item[1]))
            nbytes.append(float(item[2]))
        else:
            raise ValueError(f"unsupported document item at index {idx}: {item!r}")
    return ids, np.asarray(bits, dtype=np.float64), np.asarray(nbytes, dtype=np.float64)


def bootstrap_bpb_diffs(
    a: Sequence[dict | tuple],
    b: Sequence[dict | tuple],
    resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, np.ndarray]:
    """Return `(point_diff, sorted_bootstrap_diffs)` for `bpb(a) - bpb(b)` over paired documents."""
    if not a or not b or len(a) != len(b):
        raise ValueError("paired document lists must be non-empty and of equal length")
    if resamples < 1:
        raise ValueError(f"resamples must be >= 1, got {resamples}")

    ids_a, bits_a, bytes_a = _unpack_paired(a)
    ids_b, bits_b, bytes_b = _unpack_paired(b)
    if (ids_a is None) != (ids_b is None):
        raise ValueError("one arm carries document IDs while the other does not")
    if ids_a is not None and ids_b is not None:
        for i, (ia, ib) in enumerate(zip(ids_a, ids_b, strict=True)):
            if ia != ib:
                raise ValueError(f"mismatched document ID at index {i}: {ia!r} != {ib!r}")

    tot_bytes_a = float(bytes_a.sum())
    tot_bytes_b = float(bytes_b.sum())
    if tot_bytes_a <= 0.0 or tot_bytes_b <= 0.0:
        raise ValueError("total bytes must be positive for both arms")

    point = float(bits_a.sum() / tot_bytes_a - bits_b.sum() / tot_bytes_b)
    n = len(bits_a)
    rng = np.random.Generator(np.random.PCG64(seed))
    boot = np.empty(resamples, dtype=np.float64)
    chunk_size = 1000
    for offset in range(0, resamples, chunk_size):
        k = min(chunk_size, resamples - offset)
        idx = rng.integers(0, n, size=(k, n))
        ba = bits_a[idx].sum(axis=1)
        ya = bytes_a[idx].sum(axis=1)
        bb = bits_b[idx].sum(axis=1)
        yb = bytes_b[idx].sum(axis=1)
        valid = (ya > 0.0) & (yb > 0.0)
        safe_ya = np.where(valid, ya, 1.0)
        safe_yb = np.where(valid, yb, 1.0)
        boot[offset : offset + k] = np.where(valid, (ba / safe_ya) - (bb / safe_yb), 0.0)
    boot.sort()
    return point, boot


def bpb_diff(
    a: Sequence[dict | tuple],
    b: Sequence[dict | tuple],
    resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired-document bootstrap for `bpb(a) - bpb(b)`: `{diff, lo, hi, p_value}`."""
    point, boot = bootstrap_bpb_diffs(a, b, resamples=resamples, seed=seed)
    lo = float(np.quantile(boot, 0.025))
    hi = float(np.quantile(boot, 0.975))
    n_le = int(np.count_nonzero(boot <= 0.0))
    n_ge = int(np.count_nonzero(boot >= 0.0))
    p_pos = (1 + n_le) / (resamples + 1)
    p_neg = (1 + n_ge) / (resamples + 1)
    p_value = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {"diff": point, "lo": lo, "hi": hi, "p_value": p_value}


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni adjusted p-values for a family of hypotheses."""
    m = len(p_values)
    if m == 0:
        return {}
    ordered = sorted(p_values, key=lambda k: (p_values[k], k))
    out: dict[str, float] = {}
    running_max = 0.0
    for rank, key in enumerate(ordered):
        adj = min(1.0, (m - rank) * float(p_values[key]))
        running_max = max(running_max, adj)
        out[key] = running_max
    return out


def holm_intervals(
    boot_samples: dict[str, np.ndarray],
    p_values: dict[str, float],
    alpha: float = 0.05,
) -> dict[str, tuple[float, float]]:
    """Holm step-down simultaneous confidence intervals aligned with `holm_bonferroni`."""
    m = len(p_values)
    if m == 0:
        return {}
    ordered = sorted(p_values, key=lambda k: (p_values[k], k))
    p_holm = holm_bonferroni(p_values)
    first_fail = next((r for r, k in enumerate(ordered) if p_holm[k] >= alpha), m)
    out: dict[str, tuple[float, float]] = {}
    for rank, key in enumerate(ordered):
        denom = m - rank if rank < first_fail else m - first_fail
        eff_alpha = alpha / denom
        boot = boot_samples[key]
        lo = float(np.quantile(boot, eff_alpha / 2.0))
        hi = float(np.quantile(boot, 1.0 - eff_alpha / 2.0))
        out[key] = (lo, hi)
    return out
