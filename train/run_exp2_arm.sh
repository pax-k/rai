#!/usr/bin/env bash
# Run a single Experiment 2 150M arm end-to-end:
#   train (launch.py) -> convert + logit parity -> CUDA BPB eval -> private HF bucket backup.
#
# Designed for staged/budgeted GPU sessions (e.g. Vast.ai two-stage $50 runs) so every
# completed arm is persisted off-host immediately before starting the next arm.
#
# Usage:
#   export N_GPUS=8
#   export HF_TOKEN="hf_..."        # enables automatic backup to rai-llm/rai-runs
#   bash train/run_exp2_arm.sh bpe-64k-ro70 0 [--lr 6e-4] [--no-sync] [--force]

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: $0 <candidate> <seed> [--lr LR] [--no-sync] [--force]" >&2
    echo "example: N_GPUS=8 bash $0 bpe-64k-ro70 0" >&2
    exit 2
fi

CANDIDATE="$1"
SEED="$2"
shift 2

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

SHARDS="outputs/shards/exp2/${CANDIDATE}"
if [[ ! -f "${SHARDS}/manifest.json" ]]; then
    echo "error: shard manifest not found: ${SHARDS}/manifest.json (run Step 2 tokenization first)" >&2
    exit 1
fi

RUN="150m-${CANDIDATE}-s${SEED}"
LAUNCH_ARGS=(--shape 150m --shards "${SHARDS}" --seed "${SEED}" --gpus "${N_GPUS}")
if [[ -n "${LR}" ]]; then
    RUN="$(uv run python -c "import sys; from train.launch import default_run_name; print(default_run_name('150m', sys.argv[1], int(sys.argv[2]), float(sys.argv[3])))" "${CANDIDATE}" "${SEED}" "${LR}")"
    LAUNCH_ARGS+=(--lr "${LR}")
fi

EVAL_SCORES="outputs/eval/${RUN}/ro_bpb/scores.json"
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

LATEST_FILE="outputs/runs/exp2/${RUN}/checkpoints/latest.txt"
if [[ ! -f "${LATEST_FILE}" ]]; then
    echo "error: expected checkpoint pointer not found: ${LATEST_FILE}" >&2
    exit 1
fi
STEP="$(tr -d '[:space:]' < "${LATEST_FILE}")"

echo "================================================================"
echo "==> [2/4] Converting ${RUN} (step ${STEP}) + parity check"
echo "================================================================"
train/.venv/bin/python tools/convert_nanotron_model.py \
    --checkpoint "outputs/runs/exp2/${RUN}/checkpoints/${STEP}" \
    --config "outputs/runs/exp2/${RUN}/config.yaml" \
    --out "artifacts/models/exp2/${RUN}" \
    --check-parity

echo "================================================================"
echo "==> [3/4] Scoring ${RUN} on held-out BPB (CUDA)"
echo "================================================================"
train/.venv/bin/python eval/bpb.py \
    --model "artifacts/models/exp2/${RUN}" \
    --out "outputs/eval/${RUN}/ro_bpb" \
    --require-cuda

echo "================================================================"
echo "==> [4/4] Backing up ${RUN} off-host"
echo "================================================================"
if [[ "${NO_SYNC}" -eq 1 ]]; then
    echo "note: --no-sync passed; remember to rsync outputs/eval/${RUN} and outputs/runs/exp2/${RUN} back to your Mac"
elif [[ -n "${HF_TOKEN:-}" ]]; then
    uv run python tools/sync_hub.py push "outputs/eval/${RUN}" "exp2/eval/${RUN}"
    uv run python tools/sync_hub.py push "outputs/runs/exp2/${RUN}" "exp2/runs/${RUN}" --exclude "checkpoints/*"
    echo "ok: synced outputs/eval/${RUN} and outputs/runs/exp2/${RUN} (without checkpoints) to rai-llm/rai-runs"
else
    echo "warning: HF_TOKEN is unset — skipping automatic bucket backup!" >&2
    echo "         Run rsync from your Mac now to save outputs/eval/${RUN} and outputs/runs/exp2/${RUN}." >&2
fi

END_TS="$(date +%s)"
ELAPSED=$((END_TS - START_TS))
printf "==> Done: %s finished in %dm%02ds (disk free: %s)\n" \
    "${RUN}" "$((ELAPSED / 60))" "$((ELAPSED % 60))" "$(df -h . | awk 'NR==2 {print $4}')"
