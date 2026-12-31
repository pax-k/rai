#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

NANOTRON_URL="https://github.com/huggingface/nanotron.git"
NANOTRON_COMMIT="a1d47c7ef0f2442a25871e9d5aa4105313d1c37a"
FLASH_ATTN_VERSION="2.8.3"

NANOTRON_DIR="${REPO_ROOT}/train/.nanotron"
VENV_DIR="${REPO_ROOT}/train/.venv"
PATCH_FILE="${REPO_ROOT}/train/nanotron-qk-norm.patch"
REQ_FILE="${REPO_ROOT}/train/requirements.txt"

for bin in uv make g++; do
    if ! command -v "${bin}" >/dev/null 2>&1; then
        echo "error: ${bin} is required on PATH" >&2
        exit 1
    fi
done

echo "==> Cloning / resetting nanotron at ${NANOTRON_COMMIT}"
if [[ ! -d "${NANOTRON_DIR}/.git" ]]; then
    git clone "${NANOTRON_URL}" "${NANOTRON_DIR}"
fi
if ! git -C "${NANOTRON_DIR}" cat-file -e "${NANOTRON_COMMIT}^{commit}" 2>/dev/null; then
    git -C "${NANOTRON_DIR}" fetch --all --tags
fi
git -C "${NANOTRON_DIR}" checkout --force "${NANOTRON_COMMIT}"
git -C "${NANOTRON_DIR}" reset --hard "${NANOTRON_COMMIT}"
git -C "${NANOTRON_DIR}" clean -fd

echo "==> Applying ${PATCH_FILE}"
git -C "${NANOTRON_DIR}" apply --check "${PATCH_FILE}"
git -C "${NANOTRON_DIR}" apply "${PATCH_FILE}"

echo "==> Creating Python 3.11 virtualenv at ${VENV_DIR}"
uv venv --allow-existing "${VENV_DIR}" --python 3.11
VENV_PY="${VENV_DIR}/bin/python"

echo "==> Stage 1: installing PyTorch (cu126), build tools, and pinned dependencies"
uv pip install \
    --python "${VENV_PY}" \
    --extra-index-url https://download.pytorch.org/whl/cu126 \
    --index-strategy unsafe-best-match \
    -r "${REQ_FILE}"

echo "==> Stage 2: installing flash-attn==${FLASH_ATTN_VERSION}"
ABI="$("${VENV_PY}" -c "import torch; print('TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE')")"
TORCH_MM="$("${VENV_PY}" -c "import torch; print('.'.join(torch.__version__.split('.')[:2]))")"
ARCH="$(uname -m)"
FLASH_WHEEL_URL="https://github.com/Dao-AILab/flash-attention/releases/download/v${FLASH_ATTN_VERSION}/flash_attn-${FLASH_ATTN_VERSION}+cu12torch${TORCH_MM}cxx11abi${ABI}-cp311-cp311-linux_${ARCH}.whl"

if ! uv pip install --python "${VENV_PY}" --no-deps "${FLASH_WHEEL_URL}"; then
    echo "warning: prebuilt flash-attn wheel failed (${FLASH_WHEEL_URL}); building from source" >&2
    MAX_JOBS="${MAX_JOBS:-16}" uv pip install \
        --python "${VENV_PY}" \
        --no-build-isolation \
        "flash-attn==${FLASH_ATTN_VERSION}"
fi

echo "==> Stage 3: installing patched nanotron (--no-deps) and compiling nemo_dataset helpers"
uv pip install \
    --python "${VENV_PY}" \
    --no-build-isolation \
    --no-deps \
    -e "${NANOTRON_DIR}"

make -C "${NANOTRON_DIR}/src/nanotron/data/nemo_dataset" "PYTHON=${VENV_PY}"

echo "==> Verifying training environment imports and patch"
"${VENV_PY}" - <<'PY'
import datatrove
import datasets
import einops
import flash_attn
import nanotron
import numba
import numpy
import torch
import transformers
import wandb
from nanotron.config.models_config import Qwen2Config
from nanotron.data.nemo_dataset import helpers
from nanotron.data.tokenized_bytes import TokenizedBytesFolderDataset
from nanotron.models.qwen import Qwen2Attention
from transformers import Qwen3Config, Qwen3ForCausalLM

cfg = Qwen2Config(qk_norm=True, log_attn_probs=False)
assert cfg.qk_norm is True
assert cfg.log_attn_probs is False
assert hasattr(helpers, "build_blending_indices")
assert Qwen3Config is not None and Qwen3ForCausalLM is not None
print(
    f"ok: torch={torch.__version__} cuda={torch.cuda.is_available()} "
    f"flash_attn={flash_attn.__version__} transformers={transformers.__version__} "
    f"numpy={numpy.__version__} numba={numba.__version__}"
)
PY
