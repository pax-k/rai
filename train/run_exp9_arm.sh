#!/usr/bin/env bash
# Run a single Experiment 9 (150M WSD decay & embed-WD recipe ablation) arm end-to-end:
#   reuses existing tokenized shards (default: outputs/shards/exp2/bpe-96k-ro70).
#
# Usage:
#   export N_GPUS=1
#   bash train/run_exp9_arm.sh <arm: decay0_linear|decay0_1sqrt|decay005_1sqrt|no_embed_wd|combined> <seed> [--shards PATH] [--no-sync] [--force]

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: $0 <arm: decay0_linear|decay0_1sqrt|decay005_1sqrt|no_embed_wd|combined> <seed> [--shards PATH] [--no-sync] [--force]" >&2
    exit 2
fi

ARM="$1"
SEED="$2"
shift 2

SHARDS="outputs/shards/exp2/bpe-96k-ro70"
NO_SYNC=0
FORCE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --shards) SHARDS="$2"; shift 2 ;;
        --no-sync) NO_SYNC=1; shift ;;
        --force) FORCE=1; shift ;;
        *) echo "error: unknown flag: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "${N_GPUS:-}" ]]; then
    echo "error: N_GPUS must be set" >&2
    exit 2
fi

EXTRA_FLAGS=()
case "${ARM}" in
    decay0_linear)  EXTRA_FLAGS+=(--lr-decay-style linear --min-decay-lr-ratio 0.0) ;;
    decay0_1sqrt)   EXTRA_FLAGS+=(--lr-decay-style 1-sqrt --min-decay-lr-ratio 0.0) ;;
    decay005_1sqrt) EXTRA_FLAGS+=(--lr-decay-style 1-sqrt --min-decay-lr-ratio 0.05) ;;
    no_embed_wd)    EXTRA_FLAGS+=(--exclude-embed-wd) ;;
    combined)       EXTRA_FLAGS+=(--lr-decay-style 1-sqrt --min-decay-lr-ratio 0.0 --exclude-embed-wd) ;;
    *) echo "error: unknown arm: ${ARM}" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if [[ ! -f "${SHARDS}/manifest.json" ]]; then
    echo "error: shard manifest not found: ${SHARDS}/manifest.json" >&2
    exit 1
fi

RUN="150m-exp9-${ARM}-bpe-96k-ro70-s${SEED}"
LAUNCH_ARGS=(
    --shape 150m
    --shards "${SHARDS}"
    --seed "${SEED}"
    --gpus "${N_GPUS}"
    --out-root outputs/runs/exp9
    --run-name "${RUN}"
    "${EXTRA_FLAGS[@]}"
)
[[ "${FORCE}" -eq 1 ]] && LAUNCH_ARGS+=(--overwrite)

uv run python train/launch.py "${LAUNCH_ARGS[@]}"

STEP="$(tr -d '[:space:]' < "outputs/runs/exp9/${RUN}/checkpoints/latest.txt")"
train/.venv/bin/python tools/convert_nanotron_model.py \
    --checkpoint "outputs/runs/exp9/${RUN}/checkpoints/${STEP}" \
    --config "outputs/runs/exp9/${RUN}/config.yaml" \
    --out "artifacts/models/exp9/${RUN}" \
    --check-parity

train/.venv/bin/python eval/bpb.py \
    --model "artifacts/models/exp9/${RUN}" \
    --out "outputs/eval/exp9/${RUN}/ro_bpb" \
    --require-cuda

if [[ "${NO_SYNC}" -eq 0 && -n "${HF_TOKEN:-}" ]]; then
    uv run python tools/sync_hub.py push "outputs/eval/exp9/${RUN}" "exp9/eval/${RUN}"
    uv run python tools/sync_hub.py push "outputs/runs/exp9/${RUN}" "exp9/runs/${RUN}" --exclude "checkpoints/*"
fi
