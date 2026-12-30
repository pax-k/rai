#!/usr/bin/env bash
# Serving latency & throughput benchmark wrapper (vllm bench serve or GuideLLM).
# Usage:
#   BASE_URL=http://127.0.0.1:8000 MODEL_ID=rai-llm/rai-150m-base ./deploy/bench/run_vllm_bench.sh
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
MODEL_ID="${MODEL_ID:-rai-llm/rai-150m-base}"
NUM_PROMPTS="${NUM_PROMPTS:-100}"
REQUEST_RATE="${REQUEST_RATE:-4}"
INPUT_LEN="${INPUT_LEN:-256}"
OUTPUT_LEN="${OUTPUT_LEN:-128}"
OUT_DIR="${OUT_DIR:-outputs/bench}"

mkdir -p "${OUT_DIR}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_JSON="${OUT_DIR}/vllm_bench_${STAMP}.json"

if command -v guidellm >/dev/null 2>&1; then
  echo "Running GuideLLM benchmark against ${BASE_URL} (${MODEL_ID})..."
  guidellm benchmark \
    --target "${BASE_URL}" \
    --model "${MODEL_ID}" \
    --data "prompt_tokens=${INPUT_LEN},output_tokens=${OUTPUT_LEN}" \
    --max-requests "${NUM_PROMPTS}" \
    --output-path "${OUT_JSON}"
elif command -v vllm >/dev/null 2>&1; then
  echo "Running vllm bench serve against ${BASE_URL} (${MODEL_ID})..."
  vllm bench serve \
    --backend openai \
    --base-url "${BASE_URL}" \
    --model "${MODEL_ID}" \
    --dataset-name random \
    --random-input-len "${INPUT_LEN}" \
    --random-output-len "${OUTPUT_LEN}" \
    --num-prompts "${NUM_PROMPTS}" \
    --request-rate "${REQUEST_RATE}" \
    --save-result \
    --result-filename "${OUT_JSON}"
else
  echo "Neither 'guidellm' nor 'vllm' found on PATH. Install one of them to run serving benchmarks." >&2
  exit 1
fi

echo "Benchmark report written to ${OUT_JSON}"
