"""Training cost estimates: writes docs/inventory/cost-estimates.csv.

H100-hours = 6 x parameters x tokens / (MFU x 989e12 FLOP/s) / 3600, that is the training FLOP at a given
share (MFU) of an H100's dense BF16 peak: 40% by default, 12% for the 150M runs, which are overhead-bound
(Neurograf measured 12.4% at 160M and 42-52% from 560M to 6B, Table 10). Add 20-50% for restarts and
evaluation. Costs use the rounded hours.

    uv run python tools/costs.py
"""

import argparse
import csv
import io
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rai.model_shapes import SCALE_CANDIDATES, SHAPES

H100_PEAK_FLOPS = 989e12  # dense BF16, FLOP/s
MFU = 0.40  # model FLOP utilisation assumed unless a run sets its own
MFU_SMALL = 0.12  # 150M: too small to keep an H100 busy (Neurograf, Table 10: 12.4% at 160M)

# Price per H100-hour in USD, checked on 23 December 2026:
# - cheap: marketplace and reserved; lowest listing $1.71
#   (Hackceleration, https://hackceleration.com/labs/pricing-index/gpu-cloud-pricing)
# - typical: median on-demand $3.83 (GetDeploying, https://getdeploying.com/gpus/nvidia-h100)
# - big cluster: CoreWeave 8-GPU node, $8.07 per GPU
#   (ValueAdd VC, https://valueaddvc.com/blog/best-gpu-cloud-providers-2026-coreweave-lambda-nebius-together)
RATE_CHEAP = 2.50
RATE_TYPICAL = 4.00
RATE_BIG_CLUSTER = 8.00

# (model, parameters, training tokens, notes[, MFU])
RUNS: list[tuple] = [
    ("150M", 150_000_000, 3_000_000_000, "Picks tokenizer and mix; 12% MFU", MFU_SMALL),
    ("500M", 500_000_000, 10_000_000_000, "Confirms settings"),
    ("1B", 1_000_000_000, 20_000_000_000, "April prototype"),
    ("3B, minimum", 3_000_000_000, 60_000_000_000, "Cash or sponsored credits possible"),
    ("3B, trained longer", 3_000_000_000, 300_000_000_000, "EuroHPC Benchmark or Development access"),
    ("8B, minimum", 8_000_000_000, 160_000_000_000, "Needs a multi-node cluster: use the big-cluster rate"),
    ("8B, mid-length", 8_000_000_000, 375_000_000_000, "About 8 days on 64 GPUs; EuroHPC allocation"),
    ("8B, modern practice", 8_000_000_000, 1_000_000_000_000, "About 11 days on 128 GPUs; EuroHPC allocation"),
]

# (model, H100-hours, notes): budgets for the whole prototype phase rather than single runs
FIXED: list[tuple[str, int, str]] = [
    ("Whole prototype phase, low", 500, "All runs, baselines and reruns"),
    ("Whole prototype phase, high", 1000, "All runs, baselines and reruns"),
]

# Hidden width per model for output-layer (LM-head) FLOPs: 6 * vocab_size * width * tokens
# (roadmap M6, ADR 0005). Output-projection FLOPs depend on (vocab_size, width) regardless of
# whether embeddings are tied (150M-3B) or untied (8B; untying adds V * width parameters to
# total_params without changing per-token output-projection FLOPs).
# Note: 3B rows use `3b-deep` (width=2048); `3b-balanced` (width=3072) has 1.5x larger LM-head FLOPs.
MODEL_SHAPE_NAMES: dict[str, str] = {
    "150M": "150m",
    "500M": "500m",
    "1B": "1b",
    "3B, minimum": "3b-deep",
    "3B, trained longer": "3b-deep",
    "8B, minimum": "8b",
    "8B, mid-length": "8b",
    "8B, modern practice": "8b",
}
MODEL_WIDTHS: dict[str, int] = {
    "150M": 1024,
    "500M": 1536,
    "1B": 2048,
    "3B, minimum": 2048,
    "3B, trained longer": 2048,
    "8B, minimum": 4096,
    "8B, mid-length": 4096,
    "8B, modern practice": 4096,
}
DEFAULT_VOCAB_SIZE = 96_000


def validate_model_widths() -> None:
    """Ensure `MODEL_WIDTHS` stays in sync with `src/rai/model_shapes.py` (`SHAPES | SCALE_CANDIDATES`)."""
    all_shapes = {**SHAPES, **SCALE_CANDIDATES}
    for model, width in MODEL_WIDTHS.items():
        shape_name = MODEL_SHAPE_NAMES.get(model)
        if shape_name not in all_shapes:
            raise ValueError(f"MODEL_WIDTHS[{model!r}] maps to unknown shape {shape_name!r}")
        expected = all_shapes[shape_name].width
        if width != expected:
            raise ValueError(
                f"MODEL_WIDTHS[{model!r}]={width} != {shape_name!r}.width ({expected}) in src/rai/model_shapes.py"
            )
    missing = [row[0] for row in RUNS if row[0] not in MODEL_WIDTHS]
    if missing:
        raise ValueError(f"RUNS models missing from MODEL_WIDTHS: {missing}")


validate_model_widths()

COLUMNS = [
    "model",
    "params",
    "training_tokens",
    "flop",
    "h100_hours",
    "h100_hours_rounded",
    "cost_cheap_usd",
    "cost_typical_usd",
    "cost_big_cluster_usd",
    "notes",
    "lm_head_flop_96k",
    "h100_hours_with_lm_head_96k",
]

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "docs" / "inventory" / "cost-estimates.csv"


def h100_hours(params: int, tokens: int, mfu: float = MFU) -> float:
    return 6 * params * tokens / (mfu * H100_PEAK_FLOPS) / 3600


def round_hours(hours: float) -> int:
    """Whole hours below 10; otherwise two significant figures, three when the leading digit is 1."""
    if hours < 10:
        return round(hours)
    digits = math.floor(math.log10(hours))
    sig = 3 if int(hours / 10**digits) == 1 else 2
    step = 10 ** (digits - sig + 1)
    return int(round(hours / step) * step)


def _num(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else str(x)


def _costs(hours: int) -> list[str]:
    return [_num(hours * rate) for rate in (RATE_CHEAP, RATE_TYPICAL, RATE_BIG_CLUSTER)]


def lm_head_flop(width: int, tokens: int, vocab_size: int = DEFAULT_VOCAB_SIZE) -> int:
    """Output-layer (LM head) FLOPs: 6 * vocab_size * hidden_size * tokens (roadmap M6)."""
    return 6 * vocab_size * width * tokens


def rows() -> list[list[str]]:
    out: list[list[str]] = []
    for model, params, tokens, notes, *mfu in RUNS:
        hours = h100_hours(params, tokens, *mfu)
        rounded = round_hours(hours)
        flop = 6 * params * tokens
        width = MODEL_WIDTHS.get(model, 0)
        head_f = lm_head_flop(width, tokens) if width else 0
        mfu_val = mfu[0] if mfu else MFU
        hours_with_head = (flop + head_f) / (mfu_val * H100_PEAK_FLOPS) / 3600
        out.append(
            [
                model,
                str(params),
                str(tokens),
                f"{flop:g}",
                f"{hours:.1f}",
                str(rounded),
                *_costs(rounded),
                notes,
                f"{head_f:g}" if head_f else "",
                f"{hours_with_head:.1f}" if head_f else "",
            ]
        )
    for model, hours, notes in FIXED:
        out.append([model, "", "", "", str(hours), str(hours), *_costs(hours), notes, "", ""])
    return out


def render() -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(rows())
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="CSV to write")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
