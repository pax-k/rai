#!/usr/bin/env bash
# Run a single Experiment 3 (Romanian share) 150M arm end-to-end with frozen bpe-96k-ro70:
#   train (launch.py) -> convert + logit parity -> CUDA BPB eval -> private HF bucket backup.
#
# Usage:
#   export N_GPUS=1                 # 1, 2, 4, 8, 16, or 32
#   export HF_TOKEN="hf_..."        # enables automatic backup to rai-llm/rai-runs
#   bash train/run_exp3_arm.sh ro30 0 [--lr 6e-4] [--no-sync] [--force]
#   bash train/run_exp3_arm.sh ro50 0 [--lr 6e-4] [--no-sync] [--force]

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: $0 <arm: ro30|ro50> <seed> [--lr LR] [--no-sync] [--force]" >&2
    echo "example: N_GPUS=1 bash $0 ro30 0" >&2
    exit 2
fi

ARM="$1"
SEED="$2"
shift 2

case "${ARM}" in
    ro30|ro50) ;;
    *)
        echo "error: unknown arm: ${ARM} (expected ro30 or ro50)" >&2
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
        --no-sync)
            NO_SYNC=1
            shift
            ;;
        --force)
            FORCE=1
            shift
            ;;
        *)
            echo "error: unknown flag: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -z "${N_GPUS:-}" ]]; then
    echo "error: N_GPUS must be set (1, 2, 4, 8, 16, or 32)" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

SHARDS="outputs/shards/exp3/${ARM}"
if [[ ! -f "${SHARDS}/manifest.json" ]]; then
    echo "error: shard manifest not found: ${SHARDS}/manifest.json (tokenize outputs/streams/exp3_${ARM} first)" >&2
    exit 1
fi

RUN="150m-${ARM}-bpe-96k-ro70-s${SEED}"
LAUNCH_ARGS=(
    --shape 150m
    --shards "${SHARDS}"
    --seed "${SEED}"
    --gpus "${N_GPUS}"
    --out-root outputs/runs/exp3
)
if [[ -n "${LR}" ]]; then
    LR_TAG="$(uv run python -c "import sys; from train.launch import format_lr, DEFAULT_LR; lr=float(sys.argv[1]); print('' if lr == DEFAULT_LR else '-lr' + format_lr(lr))" "${LR}")"
    RUN="${RUN}${LR_TAG}"
    LAUNCH_ARGS+=(--lr "${LR}")
fi
LAUNCH_ARGS+=(--run-name "${RUN}")

EVAL_SCORES="outputs/eval/exp3/${RUN}/ro_bpb/scores.json"
if [[ -f "${EVAL_SCORES}" && "${FORCE}" -eq 0 ]]; then
    echo "==> ${RUN} already scored at ${EVAL_SCORES} (pass --force to re-run)"
    exit 0
fi
if [[ "${FORCE}" -eq 1 ]]; then
    LAUNCH_ARGS+=(--overwrite)
fi

START_TS="$(date +%s)"

echo "================================================================"
echo "==> [1/4] Training ${RUN} on ${N_GPUS} GPU(s)"
echo "================================================================"
uv run python train/launch.py "${LAUNCH_ARGS[@]}"

LATEST_FILE="outputs/runs/exp3/${RUN}/checkpoints/latest.txt"
if [[ ! -f "${LATEST_FILE}" ]]; then
    echo "error: expected checkpoint pointer not found: ${LATEST_FILE}" >&2
    exit 1
fi
STEP="$(tr -d '[:space:]' < "${LATEST_FILE}")"

echo "================================================================"
echo "==> [2/4] Converting ${RUN} (step ${STEP}) + parity check"
echo "================================================================"
train/.venv/bin/python tools/convert_nanotron_model.py \
    --checkpoint "outputs/runs/exp3/${RUN}/checkpoints/${STEP}" \
    --config "outputs/runs/exp3/${RUN}/config.yaml" \
    --out "artifacts/models/exp3/${RUN}" \
    --check-parity

echo "================================================================"
echo "==> [3/4] Scoring ${RUN} on held-out BPB (CUDA)"
echo "================================================================"
train/.venv/bin/python eval/bpb.py \
    --model "artifacts/models/exp3/${RUN}" \
    --out "outputs/eval/exp3/${RUN}/ro_bpb" \
    --require-cuda

echo "================================================================"
echo "==> [4/4] Backing up ${RUN} off-host"
echo "================================================================"
if [[ "${NO_SYNC}" -eq 1 ]]; then
    echo "note: --no-sync passed; remember to rsync outputs/eval/exp3/${RUN} and outputs/runs/exp3/${RUN} back to your Mac"
elif [[ -n "${HF_TOKEN:-}" ]]; then
    uv run python tools/sync_hub.py push "outputs/eval/exp3/${RUN}" "exp3/eval/${RUN}"
    uv run python tools/sync_hub.py push "outputs/runs/exp3/${RUN}" "exp3/runs/${RUN}" --exclude "checkpoints/*"
    echo "ok: synced outputs/eval/exp3/${RUN} and outputs/runs/exp3/${RUN} (without checkpoints) to rai-llm/rai-runs"
else
    echo "warning: HF_TOKEN is unset — skipping automatic bucket backup!" >&2
    echo "         Run rsync from your Mac now to save outputs/eval/exp3/${RUN} and outputs/runs/exp3/${RUN}." >&2
fi

END_TS="$(date +%s)"
ELAPSED=$((END_TS - START_TS))
printf "==> Done: %s finished in %dm%02ds (disk free: %s)\n" \
    "${RUN}" "$((ELAPSED / 60))" "$((ELAPSED % 60))" "$(df -h . | awk 'NR==2 {print $4}')"
