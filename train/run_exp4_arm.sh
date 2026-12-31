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

case "${ARM}" in
    keep|drop|restore100|restore85) ;;
    *)
        echo "error: unknown arm: ${ARM} (expected keep, drop, restore100, or restore85)" >&2
        exit 2
        ;;
esac

LR=""
NO_SYNC=0
FORCE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --lr)
            if [[ $# -lt 2 ]]; then
                echo "error: --lr requires a value" >&2
                exit 2
            fi
            LR="$2"
            shift 2
            ;;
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
)
if [[ -n "${LR}" ]]; then
    LR_TAG="$(uv run python -c "import sys; from train.launch import format_lr, DEFAULT_LR; lr=float(sys.argv[1]); print('' if lr == DEFAULT_LR else '-lr' + format_lr(lr))" "${LR}")"
    RUN="${RUN}${LR_TAG}"
    LAUNCH_ARGS+=(--lr "${LR}")
fi
LAUNCH_ARGS+=(--run-name "${RUN}")

EVAL_BPB_SCORES="outputs/eval/exp4/${RUN}/ro_bpb/scores.json"
EVAL_DIA_SCORES="outputs/eval/exp4/${RUN}/ro_diacritics/scores.json"
if [[ -f "${EVAL_BPB_SCORES}" && -f "${EVAL_DIA_SCORES}" && "${FORCE}" -eq 0 ]]; then
    echo "==> ${RUN} already scored at ${EVAL_BPB_SCORES} and ${EVAL_DIA_SCORES} (pass --force to re-run)"
    exit 0
fi
if [[ "${FORCE}" -eq 1 ]]; then
    LAUNCH_ARGS+=(--overwrite)
fi

uv run python train/launch.py "${LAUNCH_ARGS[@]}"

LATEST_FILE="outputs/runs/exp4/${RUN}/checkpoints/latest.txt"
if [[ ! -f "${LATEST_FILE}" ]]; then
    echo "error: expected checkpoint pointer not found: ${LATEST_FILE}" >&2
    exit 1
fi
STEP="$(tr -d '[:space:]' < "${LATEST_FILE}")"

train/.venv/bin/python tools/convert_nanotron_model.py \
    --checkpoint "outputs/runs/exp4/${RUN}/checkpoints/${STEP}" \
    --config "outputs/runs/exp4/${RUN}/config.yaml" \
    --out "artifacts/models/exp4/${RUN}" \
    --check-parity

train/.venv/bin/python eval/bpb.py \
    --model "artifacts/models/exp4/${RUN}" \
    --out "outputs/eval/exp4/${RUN}/ro_bpb" \
    --require-cuda

PYTHONPATH=src train/.venv/bin/python eval/diacritics.py \
    --model "artifacts/models/exp4/${RUN}" \
    --restorer "${RESTORER:-char:outputs/restore_models/char-d5}" \
    --out "outputs/eval/exp4/${RUN}/ro_diacritics"

if [[ "${NO_SYNC}" -eq 1 ]]; then
    echo "note: --no-sync passed; remember to rsync outputs/eval/exp4/${RUN} and outputs/runs/exp4/${RUN} back to your Mac"
elif [[ -n "${HF_TOKEN:-}" ]]; then
    uv run python tools/sync_hub.py push "outputs/eval/exp4/${RUN}" "exp4/eval/${RUN}"
    uv run python tools/sync_hub.py push "outputs/runs/exp4/${RUN}" "exp4/runs/${RUN}" --exclude "checkpoints/*"
    echo "ok: synced outputs/eval/exp4/${RUN} and outputs/runs/exp4/${RUN} (without checkpoints) to rai-llm/rai-runs"
else
    echo "warning: HF_TOKEN is unset — skipping automatic bucket backup!" >&2
    echo "         Run rsync from your Mac now to save outputs/eval/exp4/${RUN} and outputs/runs/exp4/${RUN}." >&2
fi
