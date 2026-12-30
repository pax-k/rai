#!/usr/bin/env bash
# Run a single Experiment 4 (diacritics ablation) 150M arm end-to-end with frozen bpe-96k-ro70:
#   train (launch.py) -> convert + logit parity -> CUDA BPB eval -> E8 diacritics eval -> HF backup.
#
# Usage:
#   export N_GPUS=1
#   bash train/run_exp4_arm.sh <arm: keep|drop|restore100|restore85> <seed> [--lr LR] [--no-sync] [--force]

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: $0 <arm: keep|drop|restore100|restore85> <seed> [--lr LR] [--no-sync] [--force]" >&2
    exit 2
fi

ARM="$1"
SEED="$2"
shift 2

LR=""
NO_SYNC=0
FORCE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --lr) LR="$2"; shift 2 ;;
        --no-sync) NO_SYNC=1; shift ;;
        --force) FORCE=1; shift ;;
        *) echo "error: unknown flag: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "${N_GPUS:-}" ]]; then
    echo "error: N_GPUS must be set" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

SHARDS="outputs/shards/exp4/${ARM}"
if [[ ! -f "${SHARDS}/manifest.json" ]]; then
    echo "error: shard manifest not found: ${SHARDS}/manifest.json" >&2
    exit 1
fi

RUN="150m-exp4-${ARM}-bpe-96k-ro70-s${SEED}"
LAUNCH_ARGS=(
    --shape 150m
    --shards "${SHARDS}"
    --seed "${SEED}"
    --gpus "${N_GPUS}"
    --out-root outputs/runs/exp4
    --run-name "${RUN}"
)
[[ -n "${LR}" ]] && LAUNCH_ARGS+=(--lr "${LR}")
[[ "${FORCE}" -eq 1 ]] && LAUNCH_ARGS+=(--overwrite)

uv run python train/launch.py "${LAUNCH_ARGS[@]}"

STEP="$(tr -d '[:space:]' < "outputs/runs/exp4/${RUN}/checkpoints/latest.txt")"
train/.venv/bin/python tools/convert_nanotron_model.py \
    --checkpoint "outputs/runs/exp4/${RUN}/checkpoints/${STEP}" \
    --config "outputs/runs/exp4/${RUN}/config.yaml" \
    --out "artifacts/models/exp4/${RUN}" \
    --check-parity

train/.venv/bin/python eval/bpb.py \
    --model "artifacts/models/exp4/${RUN}" \
    --out "outputs/eval/exp4/${RUN}/ro_bpb" \
    --require-cuda

train/.venv/bin/python eval/diacritics.py \
    --model "artifacts/models/exp4/${RUN}" \
    --out "outputs/eval/exp4/${RUN}/ro_diacritics"

if [[ "${NO_SYNC}" -eq 0 && -n "${HF_TOKEN:-}" ]]; then
    uv run python tools/sync_hub.py push "outputs/eval/exp4/${RUN}" "exp4/eval/${RUN}"
    uv run python tools/sync_hub.py push "outputs/runs/exp4/${RUN}" "exp4/runs/${RUN}" --exclude "checkpoints/*"
fi
