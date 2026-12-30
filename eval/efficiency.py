"""CLI: Serving efficiency & KV-cache benchmark for Rai models and baselines (E10, ADR 0003).

Measures or computes analytically:
- Batch=1 and Batch=N latency/throughput: TTFT (ms), TPOT (ms/tok), decode tok/s, and
  tokenizer-adjusted Romanian words/s (`decode_tok_per_s / fertility`).
- KV-cache footprint (MB) and peak VRAM (MB) across context lengths (e.g. 512, 4k, 8k, 32k),
  including optional Hybrid SWA (e.g. 3:1 local/global) comparisons and tokenizer-co-design
  savings (KV bytes/Ro-word and O(N^2) prefill ratio vs. a baseline fertility).

Usage (offline analytic mode across Rai shapes, no GPU required):
    uv run python eval/efficiency.py --shape 150m 1b 3b-deep 8b --seq-lens 4096 8192 --batch-sizes 1 16 --out outputs/eval/efficiency_analytic

Usage (live HF checkpoint benchmark on GPU):
    uv run --extra eval python eval/efficiency.py --model artifacts/models/exp2/150m-bpe-96k-ro70-s0 --seq-lens 512 4096 --batch-sizes 1 16 --out outputs/eval/efficiency_150m
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rai.manifest import run_record, write_manifest
from rai.model_shapes import SCALE_CANDIDATES, SHAPES, Shape, non_embedding_params, total_params

ALL_SHAPES: dict[str, Shape] = {**SHAPES, **SCALE_CANDIDATES}
DEFAULT_VOCAB_SIZE = 96_000
DEFAULT_RO_FERTILITY = 1.34  # bpe-96k-ro70 / bpe-64k-ro70 Romanian tok/word
DEFAULT_BASELINE_FERTILITY = 2.25  # Llama-3 / Qwen multilingual tok/word on Romanian


@dataclass(frozen=True)
class ArchSpec:
    """Minimal architecture geometry needed for exact KV-cache and weight footprint math."""

    name: str
    num_hidden_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    non_emb_params: int
    total_params: int


def arch_spec_from_shape(shape: Shape, vocab_size: int = DEFAULT_VOCAB_SIZE) -> ArchSpec:
    return ArchSpec(
        name=shape.name,
        num_hidden_layers=shape.depth,
        hidden_size=shape.width,
        num_attention_heads=shape.n_heads,
        num_key_value_heads=shape.n_kv_heads,
        head_dim=shape.head_dim,
        vocab_size=vocab_size,
        non_emb_params=non_embedding_params(shape),
        total_params=total_params(shape, vocab_size),
    )


def kv_cache_bytes(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int = 1,
    kv_dtype_bytes: int = 2,
    swa_window: int | None = None,
    swa_local_layers: int = 0,
) -> int:
    """Exact KV-cache memory in bytes for GQA (and optional hybrid SWA local/global layers).

    Each layer stores 2 tensors (K and V) of shape `[batch, num_kv_heads, effective_seq, head_dim]`.
    When `swa_window` is set, `swa_local_layers` layers cap their cached length at `min(seq_len, swa_window)`
    and the remaining `num_layers - swa_local_layers` global layers cache the full `seq_len`.
    """
    if num_layers < 1 or num_kv_heads < 1 or head_dim < 1 or seq_len < 1 or batch_size < 1:
        raise ValueError("all KV-cache dimensions must be positive")
    if swa_local_layers < 0 or swa_local_layers > num_layers:
        raise ValueError(f"swa_local_layers ({swa_local_layers}) must be in [0, {num_layers}]")
    per_tok_per_layer = 2 * num_kv_heads * head_dim * kv_dtype_bytes
    if swa_window is not None and swa_local_layers > 0:
        if swa_window < 1:
            raise ValueError(f"swa_window must be >= 1, got {swa_window}")
        global_layers = num_layers - swa_local_layers
        local_len = min(seq_len, swa_window)
        total_layer_tokens = global_layers * seq_len + swa_local_layers * local_len
    else:
        total_layer_tokens = num_layers * seq_len
    return batch_size * total_layer_tokens * per_tok_per_layer


def parse_swa_local_layers(num_layers: int, swa_ratio: str | None) -> int:
    """Convert a ratio like `'3:1'` (3 local SWA layers per 1 global layer) into a local layer count."""
    if not swa_ratio:
        return 0
    parts = swa_ratio.split(":")
    if len(parts) != 2:
        raise ValueError(f"invalid --swa-ratio {swa_ratio!r}; expected '<local>:<global>' like '3:1'")
    local_n, global_n = int(parts[0]), int(parts[1])
    if local_n < 0 or global_n < 1:
        raise ValueError(f"invalid --swa-ratio {swa_ratio!r}; local >= 0 and global >= 1 required")
    period = local_n + global_n
    # Every `period`-th layer (1-indexed) is global; the rest are local SWA.
    global_count = sum(1 for i in range(1, num_layers + 1) if i % period == 0)
    return num_layers - global_count


def tokenizer_codesign_stats(
    *,
    ro_fertility: float = DEFAULT_RO_FERTILITY,
    baseline_fertility: float = DEFAULT_BASELINE_FERTILITY,
    swa_window: int | None = None,
) -> dict[str, Any]:
    """Compute exact token, KV-cache, O(N^2) prefill, and SWA-word-span gains from tokenizer fertility."""
    if ro_fertility <= 0 or baseline_fertility <= 0:
        raise ValueError("fertility values must be positive")
    tok_ratio = ro_fertility / baseline_fertility
    out: dict[str, Any] = {
        "ro_fertility_tok_per_word": round(ro_fertility, 4),
        "baseline_fertility_tok_per_word": round(baseline_fertility, 4),
        "token_and_kv_reduction_pct": round((1.0 - tok_ratio) * 100.0, 2),
        "prefill_quadratic_reduction_pct": round((1.0 - tok_ratio**2) * 100.0, 2),
        "words_per_token_gain_pct": round(((baseline_fertility / ro_fertility) - 1.0) * 100.0, 2),
    }
    if swa_window is not None:
        out["swa_window_tokens"] = swa_window
        out["swa_window_ro_words"] = round(swa_window / ro_fertility, 1)
        out["swa_window_baseline_words"] = round(swa_window / baseline_fertility, 1)
    return out


def analytic_efficiency_rows(
    specs: list[ArchSpec],
    *,
    seq_lens: list[int],
    batch_sizes: list[int],
    kv_dtype_bytes: int = 2,
    swa_ratio: str | None = None,
    swa_window: int | None = None,
    ro_fertility: float = DEFAULT_RO_FERTILITY,
) -> list[dict[str, Any]]:
    """Compute exact analytic weight + KV footprint rows for one or more model geometries."""
    rows: list[dict[str, Any]] = []
    for spec in specs:
        local_layers = parse_swa_local_layers(spec.num_hidden_layers, swa_ratio) if swa_window else 0
        bf16_weights_mb = (spec.total_params * 2) / (1024**2)
        q4_weights_mb = (spec.total_params * 0.5) / (1024**2)
        for batch_size in batch_sizes:
            for seq_len in seq_lens:
                kv_b = kv_cache_bytes(
                    num_layers=spec.num_hidden_layers,
                    num_kv_heads=spec.num_key_value_heads,
                    head_dim=spec.head_dim,
                    seq_len=seq_len,
                    batch_size=batch_size,
                    kv_dtype_bytes=kv_dtype_bytes,
                    swa_window=swa_window,
                    swa_local_layers=local_layers,
                )
                kv_mb = kv_b / (1024**2)
                ro_words = seq_len / ro_fertility
                rows.append(
                    {
                        "model": spec.name,
                        "mode": f"swa_{swa_ratio}_w{swa_window}" if (swa_ratio and swa_window) else "dense_gqa",
                        "batch_size": batch_size,
                        "seq_len": seq_len,
                        "ro_words_in_context": round(ro_words, 1),
                        "total_params": spec.total_params,
                        "weights_bf16_mb": round(bf16_weights_mb, 1),
                        "weights_q4_mb": round(q4_weights_mb, 1),
                        "kv_cache_mb": round(kv_mb, 2),
                        "kv_bytes_per_ro_word_b1": round((kv_b / batch_size) / ro_words, 1),
                        "total_bf16_plus_kv_mb": round(bf16_weights_mb + kv_mb, 1),
                        "total_q4_plus_kv_mb": round(q4_weights_mb + kv_mb, 1),
                        "ttft_ms": None,
                        "tpot_ms": None,
                        "decode_tok_per_s": None,
                        "decode_ro_words_per_s": None,
                        "peak_vram_mb": None,
                    }
                )
    return rows


def benchmark_hf_model(
    model_id: str,
    *,
    seq_lens: list[int],
    batch_sizes: list[int],
    gen_tokens: int = 32,
    repeats: int = 3,
    dtype: str = "bfloat16",
    ro_fertility: float = DEFAULT_RO_FERTILITY,
) -> tuple[ArchSpec, list[dict[str, Any]], dict[str, Any]]:
    """Run live prefill (TTFT) and decode (TPOT, tok/s, Ro words/s, VRAM) benchmarks on a HF model."""
    import torch
    from transformers import AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
    if device == "cpu" and torch_dtype == torch.float16:
        torch_dtype = torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch_dtype)
    model.to(device)
    model.eval()

    cfg = model.config
    n_layers = int(getattr(cfg, "num_hidden_layers"))
    hidden = int(getattr(cfg, "hidden_size"))
    n_heads = int(getattr(cfg, "num_attention_heads"))
    n_kv = int(getattr(cfg, "num_key_value_heads", n_heads))
    head_dim = int(getattr(cfg, "head_dim", hidden // n_heads))
    vocab_size = int(getattr(cfg, "vocab_size"))
    tot_params = sum(p.numel() for p in model.parameters())
    emb_params = vocab_size * hidden * (1 if getattr(cfg, "tie_word_embeddings", True) else 2)
    spec = ArchSpec(
        name=model_id,
        num_hidden_layers=n_layers,
        hidden_size=hidden,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv,
        head_dim=head_dim,
        vocab_size=vocab_size,
        non_emb_params=max(0, tot_params - emb_params),
        total_params=tot_params,
    )

    def _sync() -> None:
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()

    rows: list[dict[str, Any]] = []
    kv_dtype_bytes = 2 if torch_dtype in (torch.bfloat16, torch.float16) else 4
    bf16_weights_mb = (tot_params * 2) / (1024**2)
    q4_weights_mb = (tot_params * 0.5) / (1024**2)

    with torch.no_grad():
        for batch_size in batch_sizes:
            for seq_len in seq_lens:
                input_ids = torch.randint(10, min(vocab_size, 1000), (batch_size, seq_len), device=device)
                # Warmup
                out = model(input_ids=input_ids, use_cache=True)
                _ = out.past_key_values
                _sync()

                ttft_samples: list[float] = []
                tpot_samples: list[float] = []
                peak_vram_mb: float | None = None

                for _ in range(max(1, repeats)):
                    if device == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    _sync()
                    t0 = time.perf_counter()
                    out = model(input_ids=input_ids, use_cache=True)
                    _sync()
                    t1 = time.perf_counter()
                    ttft_samples.append((t1 - t0) * 1000.0)

                    past = out.past_key_values
                    next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                    _sync()
                    d0 = time.perf_counter()
                    for _step in range(gen_tokens):
                        step_out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
                        past = step_out.past_key_values
                        next_tok = step_out.logits[:, -1:, :].argmax(dim=-1)
                    _sync()
                    d1 = time.perf_counter()
                    tpot_samples.append(((d1 - d0) * 1000.0) / max(1, gen_tokens))

                    if device == "cuda":
                        peak_vram_mb = max(peak_vram_mb or 0.0, torch.cuda.max_memory_allocated() / (1024**2))

                med_ttft = statistics.median(ttft_samples)
                med_tpot = statistics.median(tpot_samples)
                decode_tps = (batch_size * 1000.0) / med_tpot if med_tpot > 0 else 0.0
                kv_b = kv_cache_bytes(
                    num_layers=n_layers,
                    num_kv_heads=n_kv,
                    head_dim=head_dim,
                    seq_len=seq_len + gen_tokens,
                    batch_size=batch_size,
                    kv_dtype_bytes=kv_dtype_bytes,
                )
                kv_mb = kv_b / (1024**2)
                ro_words = seq_len / ro_fertility
                rows.append(
                    {
                        "model": model_id,
                        "mode": f"live_{device}_{dtype}",
                        "batch_size": batch_size,
                        "seq_len": seq_len,
                        "ro_words_in_context": round(ro_words, 1),
                        "total_params": tot_params,
                        "weights_bf16_mb": round(bf16_weights_mb, 1),
                        "weights_q4_mb": round(q4_weights_mb, 1),
                        "kv_cache_mb": round(kv_mb, 2),
                        "kv_bytes_per_ro_word_b1": round((kv_b / batch_size) / ro_words, 1),
                        "total_bf16_plus_kv_mb": round(bf16_weights_mb + kv_mb, 1),
                        "total_q4_plus_kv_mb": round(q4_weights_mb + kv_mb, 1),
                        "ttft_ms": round(med_ttft, 2),
                        "tpot_ms": round(med_tpot, 3),
                        "decode_tok_per_s": round(decode_tps, 1),
                        "decode_ro_words_per_s": round(decode_tps / ro_fertility, 1),
                        "peak_vram_mb": round(peak_vram_mb, 1) if peak_vram_mb is not None else None,
                    }
                )

    hw = {"device": device, "dtype": dtype, "gen_tokens": gen_tokens, "repeats": repeats}
    if device == "cuda":
        hw["gpu_name"] = torch.cuda.get_device_name(0)
    return spec, rows, hw


def render_markdown(result: dict[str, Any]) -> str:
    co = result["tokenizer_codesign"]
    lines = [
        "# Serving Efficiency & KV-Cache Benchmark (E10)",
        "",
        f"- **Tokenizer fertility:** `{co['ro_fertility_tok_per_word']}` tok/word (vs baseline `{co['baseline_fertility_tok_per_word']}` → "
        f"`-{co['token_and_kv_reduction_pct']}%` tokens & KV, `-{co['prefill_quadratic_reduction_pct']}%` $O(N^2)$ prefill, "
        f"`+{co['words_per_token_gain_pct']}%` words/window)",
        "",
        "| Model | Mode | Batch | Seq len | Ro words | Weights (Q4 / bf16 MB) | KV (MB) | Total Q4+KV (MB) | TTFT (ms) | TPOT (ms) | tok/s | Ro words/s | Peak VRAM (MB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in result["rows"]:
        fmt = lambda v, s="": (f"{v:{s}}" if v is not None else "—")
        lines.append(
            f"| `{r['model']}` | `{r['mode']}` | {r['batch_size']} | {r['seq_len']:,} | {r['ro_words_in_context']:,.0f} | "
            f"{r['weights_q4_mb']:,.1f} / {r['weights_bf16_mb']:,.1f} | {r['kv_cache_mb']:,.2f} | {r['total_q4_plus_kv_mb']:,.1f} | "
            f"{fmt(r['ttft_ms'], ',.2f')} | {fmt(r['tpot_ms'], ',.3f')} | {fmt(r['decode_tok_per_s'], ',.1f')} | "
            f"{fmt(r['decode_ro_words_per_s'], ',.1f')} | {fmt(r['peak_vram_mb'], ',.1f')} |"
        )
    return "\n".join(lines) + "\n"


def run_efficiency(
    *,
    shapes: list[str] | None = None,
    model: str | None = None,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    seq_lens: list[int] = (512, 4096, 8192),
    batch_sizes: list[int] = (1, 16),
    swa_ratio: str | None = None,
    swa_window: int | None = None,
    ro_fertility: float = DEFAULT_RO_FERTILITY,
    baseline_fertility: float = DEFAULT_BASELINE_FERTILITY,
    gen_tokens: int = 32,
    repeats: int = 3,
    dtype: str = "bfloat16",
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    if bool(shapes) == bool(model):
        raise ValueError("specify exactly one of `shapes` (analytic mode) or `model` (live HF benchmark)")

    hw: dict[str, Any] = {"mode": "analytic"}
    specs_out: list[dict[str, Any]] = []
    if shapes:
        selected = [ALL_SHAPES[s] for s in shapes]
        arch_specs = [arch_spec_from_shape(s, vocab_size=vocab_size) for s in selected]
        specs_out = [asdict(a) for a in arch_specs]
        rows = analytic_efficiency_rows(
            arch_specs,
            seq_lens=list(seq_lens),
            batch_sizes=list(batch_sizes),
            swa_ratio=swa_ratio,
            swa_window=swa_window,
            ro_fertility=ro_fertility,
        )
    else:
        assert model is not None
        spec, rows, hw = benchmark_hf_model(
            model,
            seq_lens=list(seq_lens),
            batch_sizes=list(batch_sizes),
            gen_tokens=gen_tokens,
            repeats=repeats,
            dtype=dtype,
            ro_fertility=ro_fertility,
        )
        specs_out = [asdict(spec)]

    result: dict[str, Any] = {
        "stage": "serving_efficiency_benchmark",
        "hardware": hw,
        "architectures": specs_out,
        "tokenizer_codesign": tokenizer_codesign_stats(
            ro_fertility=ro_fertility,
            baseline_fertility=baseline_fertility,
            swa_window=swa_window,
        ),
        "rows": rows,
    }

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (out / "report.md").write_text(render_markdown(result), encoding="utf-8")
        write_manifest(out / "manifest.json", {**result, "run": run_record(config={"resolved": result})})
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Serving efficiency & KV-cache benchmark (E10).")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--shape", nargs="+", choices=sorted(ALL_SHAPES), help="Analytic mode over Rai shapes")
    src.add_argument("--model", help="Live Hugging Face model path or Hub ID to benchmark")
    ap.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    ap.add_argument("--seq-lens", type=int, nargs="+", default=[512, 4096, 8192])
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 16])
    ap.add_argument("--swa-ratio", default=None, help="Optional analytic SWA ratio, e.g. '3:1' (3 local : 1 global)")
    ap.add_argument("--swa-window", type=int, default=None, help="Optional analytic SWA window in tokens (e.g. 1024)")
    ap.add_argument("--ro-fertility", type=float, default=DEFAULT_RO_FERTILITY)
    ap.add_argument("--baseline-fertility", type=float, default=DEFAULT_BASELINE_FERTILITY)
    ap.add_argument("--gen-tokens", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    ap.add_argument("--out", default=None, help="Output directory for results.json, report.md, manifest.json")
    args = ap.parse_args(argv)

    res = run_efficiency(
        shapes=args.shape,
        model=args.model,
        vocab_size=args.vocab_size,
        seq_lens=args.seq_lens,
        batch_sizes=args.batch_sizes,
        swa_ratio=args.swa_ratio,
        swa_window=args.swa_window,
        ro_fertility=args.ro_fertility,
        baseline_fertility=args.baseline_fertility,
        gen_tokens=args.gen_tokens,
        repeats=args.repeats,
        dtype=args.dtype,
        out_dir=args.out,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
