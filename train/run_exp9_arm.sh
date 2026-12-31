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
        --shards)
            if [[ $# -lt 2 ]]; then
                echo "error: --shards requires a value" >&2
                exit 2
            fi
            SHARDS="$2"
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

TOK_TAG="$(uv run python -c "import json, pathlib, sys; m = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8')); td = m.get('tokenizer_dir'); print(pathlib.Path(td).name if td else pathlib.Path(sys.argv[2]).name)" "${SHARDS}/manifest.json" "${SHARDS}")"
RUN="150m-exp9-${ARM}-${TOK_TAG}-s${SEED}"
LAUNCH_ARGS=(
    --shape 150m
    --shards "${SHARDS}"
    --seed "${SEED}"
    --gpus "${N_GPUS}"
    --out-root outputs/runs/exp9
    --run-name "${RUN}"
    "${EXTRA_FLAGS[@]}"
)

EVAL_SCORES="outputs/eval/exp9/${RUN}/ro_bpb/scores.json"
if [[ -f "${EVAL_SCORES}" && "${FORCE}" -eq 0 ]]; then
    echo "==> ${RUN} already scored at ${EVAL_SCORES} (pass --force to re-run)"
    exit 0
fi
if [[ "${FORCE}" -eq 1 ]]; then
    LAUNCH_ARGS+=(--overwrite)
fi

uv run python train/launch.py "${LAUNCH_ARGS[@]}"

LATEST_FILE="outputs/runs/exp9/${RUN}/checkpoints/latest.txt"
if [[ ! -f "${LATEST_FILE}" ]]; then
    echo "error: expected checkpoint pointer not found: ${LATEST_FILE}" >&2
    exit 1
fi
STEP="$(tr -d '[:space:]' < "${LATEST_FILE}")"

train/.venv/bin/python tools/convert_nanotron_model.py \
    --checkpoint "outputs/runs/exp9/${RUN}/checkpoints/${STEP}" \
    --config "outputs/runs/exp9/${RUN}/config.yaml" \
    --out "artifacts/models/exp9/${RUN}" \
    --check-parity

train/.venv/bin/python eval/bpb.py \
    --model "artifacts/models/exp9/${RUN}" \
    --out "outputs/eval/exp9/${RUN}/ro_bpb" \
    --require-cuda

if [[ "${NO_SYNC}" -eq 1 ]]; then
    echo "note: --no-sync passed; remember to rsync outputs/eval/exp9/${RUN} and outputs/runs/exp9/${RUN} back to your Mac"
elif [[ -n "${HF_TOKEN:-}" ]]; then
    uv run python tools/sync_hub.py push "outputs/eval/exp9/${RUN}" "exp9/eval/${RUN}"
    uv run python tools/sync_hub.py push "outputs/runs/exp9/${RUN}" "exp9/runs/${RUN}" --exclude "checkpoints/*"
    echo "ok: synced outputs/eval/exp9/${RUN} and outputs/runs/exp9/${RUN} (without checkpoints) to rai-llm/rai-runs"
else
    echo "warning: HF_TOKEN is unset — skipping automatic bucket backup!" >&2
    echo "         Run rsync from your Mac now to save outputs/eval/exp9/${RUN} and outputs/runs/exp9/${RUN}." >&2
fi
