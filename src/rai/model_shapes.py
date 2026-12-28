"""Model shapes for the size ladder (ADR 0005): GQA, SwiGLU, QK-norm, tied embeddings, 4k context,
fixed head_dim=128 across all ladder rungs, and power-of-2 KV heads for clean tensor parallelism.

ADR 0005 lists Neurograf's `width = 128 * depth` as a starting point, but enforcing it literally forces
odd/prime KV head counts at 150M/500M (`KV=3` and prime `KV=7`, breaking TP=2/4) and drops `head_dim`
from 128 to 96 at 1B to hit 8 KV heads (breaking fixed-head_dim µP transfer and power-of-2 FlashAttention
kernels). Rounding widths to multiples of 512 (`1024 -> 1536 -> 2048`) keeps `head_dim=128`, power-of-2
KV heads (`4, 4, 8`, with 8 KV heads at 1B per ADR 0005), SwiGLU intermediate near `8/3 * width` (multiple
of 256), and non-embedding bodies close to 150M / 500M / 1B. `rope_theta = 500_000.0` avoids frequency
aliasing during later YaRN context extension with zero cost at 4k.

The non-embedding body is the same for every vocabulary, so arms of one shape differ only in the
embedding (and the tied output layer)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Shape:
    name: str
    depth: int
    width: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    intermediate: int
    context: int = 4096
    rope_theta: float = 500_000.0
    rms_norm_eps: float = 1e-6


SHAPES: dict[str, Shape] = {s.name: s for s in (
    Shape("tiny", depth=2, width=256, n_heads=4, n_kv_heads=2, head_dim=64, intermediate=768),  # smoke only
    Shape("150m", depth=12, width=1024, n_heads=8, n_kv_heads=4, head_dim=128, intermediate=2816),
    Shape("500m", depth=20, width=1536, n_heads=12, n_kv_heads=4, head_dim=128, intermediate=4096),
    Shape("1b", depth=22, width=2048, n_heads=16, n_kv_heads=8, head_dim=128, intermediate=5376),
)}


def non_embedding_params(s: Shape) -> int:
    """Parameters outside the (tied) embedding: attention, SwiGLU MLP, the two norms per layer, the per-head
    QK-norm weights and the final norm."""
    q = s.n_heads * s.head_dim
    kv = s.n_kv_heads * s.head_dim
    per_layer = s.width * q + 2 * s.width * kv + q * s.width + 3 * s.width * s.intermediate + 2 * s.width + 2 * s.head_dim
    return s.depth * per_layer + s.width
